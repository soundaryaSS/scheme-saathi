"""Evaluate retrieval and (optionally) generated answers.

Questions file: evals/questions.jsonl, one JSON per line:
    {"question": "...", "expected_doc": "sample_scheme", "expected_page": 1,
     "answerable": true, "category": "eligibility"}

Usage:
    python -m src.eval                 # retrieval only (no API key needed)
    python -m src.eval --gen           # + generation metrics (needs LLM_API_KEY)
    python -m src.eval --limit 20      # quick run
"""
import argparse
import json
import time
from pathlib import Path

from src import config
from src.generate import (
    REFUSAL_TEXT,
    Answer,
    answer_question,
    call_llm,
    estimate_cost_usd,
    is_refusal,
)
from src.retrieve import search

DEFAULT_QUESTIONS = config.ROOT / "evals" / "questions.jsonl"

JUDGE_PROMPT = """You are grading an answer produced from document excerpts.

Question: {question}

Excerpts:
{context}

Answer:
{answer}

Return ONLY a JSON object with two booleans:
{{"faithful": true/false, "citations_support": true/false}}
- faithful: every factual claim in the answer is supported by the excerpts.
- citations_support: the cited excerpt numbers actually support the adjacent claims.
If the answer is a refusal, return both false.
"""


def load_questions(path: Path) -> list[dict]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return questions


def hit_matches(hit: dict, question: dict) -> bool:
    expected_doc = (question.get("expected_doc") or "").strip().lower()
    if not expected_doc:
        return False
    haystack = " ".join(
        str(hit.get(k) or "") for k in ("doc_id", "title", "source")
    ).lower()
    if expected_doc not in haystack:
        return False
    expected_page = question.get("expected_page")
    if expected_page and hit.get("page") is not None:
        return int(hit["page"]) == int(expected_page)
    return True


def evaluate_retrieval(questions: list[dict], mode: str, k: int) -> dict:
    rows, hits_found = [], 0
    answerable = [q for q in questions if q.get("answerable", True)]
    for q in answerable:
        hits = search(q["question"], top_k=k, mode=mode)
        matched = any(hit_matches(h, q) for h in hits)
        hits_found += int(matched)
        rows.append(
            {
                "question": q["question"],
                "matched": matched,
                "retrieved": [
                    {"title": h.get("title"), "page": h.get("page"), "source": h.get("source")}
                    for h in hits
                ],
            }
        )
    recall = hits_found / len(answerable) if answerable else 0.0
    return {
        "mode": mode,
        "k": k,
        "answerable": len(answerable),
        "hits_found": hits_found,
        "recall_at_k": round(recall, 4),
        "rows": rows,
    }


def _parse_judge_json(text: str) -> dict:
    import re

    match = re.search(r"\{.*?\}", text or "", flags=re.DOTALL)
    if not match:
        return {"faithful": False, "citations_support": False, "parse_error": True}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"faithful": False, "citations_support": False, "parse_error": True}
    return {
        "faithful": bool(data.get("faithful", False)),
        "citations_support": bool(data.get("citations_support", False)),
    }


def judge_answer(question: str, answer: Answer, hits: list[dict]) -> dict:
    from src.generate import build_context

    prompt = JUDGE_PROMPT.format(
        question=question,
        context=build_context(hits),
        answer=answer.answer,
    )
    content, _, _ = call_llm("You output strict JSON only.", prompt)
    return _parse_judge_json(content)


def select_generation_subset(questions: list[dict], limit: int) -> list[dict]:
    """Pick an even mix of answerable and unanswerable questions for --gen-subset."""
    if not limit or limit >= len(questions):
        return questions
    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    n_un = min(len(unanswerable), max(1, round(limit * 0.3)))
    n_ans = min(len(answerable), limit - n_un)
    picked_ans = answerable[:: max(1, len(answerable) // n_ans)][:n_ans] if n_ans else []
    picked_un = unanswerable[:: max(1, len(unanswerable) // n_un)][:n_un] if n_un else []
    return picked_ans + picked_un


def evaluate_generation(questions: list[dict], top_k: int) -> dict:
    rows = []
    answerable_total = answerable_refused = faithful_count = citation_ok_count = 0
    unanswerable_total = unanswerable_refused = 0
    open_ended_flagged = 0
    total_prompt_tokens = total_completion_tokens = 0
    latencies: list[float] = []
    errors = 0

    for q in questions:
        try:
            started = time.perf_counter()
            hits = search(q["question"], top_k=top_k, mode="hybrid_rerank")
            ans = answer_question(q["question"], hits)
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            total_prompt_tokens += ans.prompt_tokens
            total_completion_tokens += ans.completion_tokens

            answerable = q.get("answerable", True)
            judged = {"faithful": None, "citations_support": None}
            if not ans.refused:
                judged = judge_answer(q["question"], ans, hits)

            if answerable:
                answerable_total += 1
                answerable_refused += int(ans.refused)
                if not ans.refused:
                    faithful_count += int(bool(judged.get("faithful")))
                    citations_ok = bool(judged.get("citations_support")) and not ans.invalid_citations
                    citation_ok_count += int(citations_ok)
                    open_ended_flagged += int(ans.uncited)
            else:
                unanswerable_total += 1
                unanswerable_refused += int(ans.refused)

            rows.append(
                {
                    "question": q["question"],
                    "answerable": answerable,
                    "answer": ans.answer,
                    "refused": ans.refused,
                    "invalid_citations": ans.invalid_citations,
                    "uncited": ans.uncited,
                    **judged,
                    "latency_ms": round(latency_ms, 1),
                }
            )
        except Exception as exc:
            # Keep going if the provider rate-limits or errors on one item.
            errors += 1
            rows.append({"question": q["question"], "error": str(exc)[:300]})

    def rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    latencies_sorted = sorted(latencies)
    p95 = latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))] if latencies_sorted else 0.0
    return {
        "answerable": answerable_total,
        "answered": answerable_total - answerable_refused,
        "answerable_refusal_rate": rate(answerable_refused, answerable_total),
        "unanswerable": unanswerable_total,
        "unanswerable_refusal_rate": rate(unanswerable_refused, unanswerable_total),
        "faithfulness": rate(faithful_count, answerable_total - answerable_refused),
        "citation_accuracy": rate(citation_ok_count, answerable_total - answerable_refused),
        "uncited_answers": open_ended_flagged,
        "p95_latency_ms": round(p95, 1),
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "estimated_cost_usd": round(estimate_cost_usd(total_prompt_tokens, total_completion_tokens), 6),
        "model": config.LLM_MODEL,
        "errors": errors,
        "rows": rows,
    }


def _print_retrieval_table(results: list[dict]) -> None:
    print("\nRetrieval")
    print(f"{'mode':<18}{'recall@k':>10}{'hits':>12}")
    for r in results:
        print(f"{r['mode']:<18}{r['recall_at_k'] * 100:>9.1f}%{r['hits_found']:>7}/{r['answerable']}")


def _print_generation_summary(gen: dict) -> None:
    print("\nGeneration")

    def pct(value):
        return "n/a" if value is None else f"{value * 100:.1f}%"

    print(f"model                           {gen.get('model')}")
    print(f"errors                          {gen.get('errors', 0)}")
    print(f"answerable questions            {gen['answerable']}")
    print(f"answered                        {gen['answered']}")
    print(f"refusal rate on answerable      {pct(gen['answerable_refusal_rate'])}")
    print(f"refusal rate on unanswerable    {pct(gen['unanswerable_refusal_rate'])}")
    print(f"faithfulness                    {pct(gen['faithfulness'])}")
    print(f"citation accuracy               {pct(gen['citation_accuracy'])}")
    print(f"uncited answers                 {gen['uncited_answers']}")
    print(f"p95 latency (ms, incl. judge)   {gen['p95_latency_ms']}")
    print(f"estimated cost (USD, w/o judge) {gen['estimated_cost_usd']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and generation.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--modes",
        default="dense,hybrid,hybrid_rerank",
        help="comma-separated retrieval modes to compare",
    )
    parser.add_argument("--gen", action="store_true", help="also evaluate generated answers")
    parser.add_argument("--no-gen", action="store_true", help="retrieval only (default)")
    parser.add_argument(
        "--gen-subset",
        type=int,
        default=0,
        help="only generate answers for N questions (even mix, saves LLM tokens; 0 = all)",
    )
    parser.add_argument(
        "--gen-only",
        action="store_true",
        help="skip retrieval eval and reuse retrieval results from --out (implies --gen)",
    )
    parser.add_argument("--limit", type=int, default=0, help="use first N questions")
    parser.add_argument("--out", default=str(config.ROOT / "evals" / "results.json"))
    args = parser.parse_args()

    questions = load_questions(Path(args.questions))
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        print("No questions found.")
        return

    out_path = Path(args.out)
    retrieval_results: list[dict] = []
    if not args.gen_only:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        retrieval_results = [evaluate_retrieval(questions, m, args.k) for m in modes]
        _print_retrieval_table(retrieval_results)
    elif out_path.exists():
        retrieval_results = json.loads(out_path.read_text(encoding="utf-8")).get("retrieval", [])
        if retrieval_results:
            _print_retrieval_table(retrieval_results)

    generation = None
    if (args.gen or args.gen_only) and not args.no_gen:
        gen_questions = select_generation_subset(questions, args.gen_subset)
        generation = evaluate_generation(gen_questions, args.k)
        _print_generation_summary(generation)

    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "questions_file": str(args.questions),
        "top_k": args.k,
        "retrieval": retrieval_results,
        "generation": generation,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {out_path}")
    if generation is not None:
        print(f"Generation model: {generation.get('model')} | questions: {len(generation.get('rows', []))}")
    from src.vector_store import get_qdrant

    get_qdrant().close()


if __name__ == "__main__":
    main()
