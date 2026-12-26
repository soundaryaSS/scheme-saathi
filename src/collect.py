"""Collect scheme documents from MyScheme (myscheme.gov.in) into data/raw.

Uses the same public JSON endpoints the MyScheme website calls from the browser.
Be polite: requests are rate-limited and retried on transient errors.

Examples:
    python -m src.collect --slugs pm-kisan,kcc
    python -m src.collect --keyword "scholarship" --level Central --limit 10
    python -m src.collect --all-central --limit 60 --categories "Education,Health"

Outputs:
    data/raw/myscheme/<slug>_<name>.md     one structured document per scheme
    data/raw/myscheme_pdfs/<slug>__<title>.pdf   linked guideline PDFs (optional)
    data/processed/collection_manifest.csv
"""
import argparse
import csv
import html
import re
import time
import urllib.parse
from pathlib import Path

import httpx

from src import config

SEARCH_URL = "https://api.myscheme.gov.in/search/v6/schemes"
DETAIL_URL = "https://api.myscheme.gov.in/schemes/v6/public/schemes"
DOCS_URL = "https://api.myscheme.gov.in/schemes/v6/public/schemes/{scheme_id}/documents"
FAQS_URL = "https://api.myscheme.gov.in/schemes/v6/public/schemes/{scheme_id}/faqs"
PUBLIC_SITE = "https://www.myscheme.gov.in/schemes/{slug}"

MAX_PDF_BYTES = 12 * 1024 * 1024
REQUEST_DELAY = 0.6


def _headers() -> dict:
    if not config.MYSCHEME_API_KEY:
        raise RuntimeError(
            "MYSCHEME_API_KEY is not set. Open myscheme.gov.in > DevTools > Network, "
            "copy the x-api-key header value into .env as MYSCHEME_API_KEY."
        )
    return {
        "x-api-key": config.MYSCHEME_API_KEY,
        "Origin": "https://www.myscheme.gov.in",
        "Referer": "https://www.myscheme.gov.in/",
        "User-Agent": "Mozilla/5.0 (scheme-saathi corpus builder; polite, rate-limited)",
        "Accept": "application/json, text/plain, */*",
    }


def _get_json(client: httpx.Client, url: str, params: dict | None = None, retries: int = 3):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.get(url, params=params, headers=_headers(), timeout=30.0)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") != "Success":
                raise RuntimeError(
                    f"API error for {url}: {payload.get('errorDescription') or payload.get('error')}"
                )
            return payload
        except (httpx.HTTPError, RuntimeError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Request failed for {url}: {last_error}")


def clean_md(value) -> str:
    if not isinstance(value, str):
        return ""
    text = html.unescape(html.unescape(value))
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def label_of(value) -> str:
    if isinstance(value, dict):
        return str(value.get("label") or value.get("name") or "").strip()
    if isinstance(value, list):
        return ", ".join(filter(None, (label_of(v) for v in value)))
    return str(value or "").strip()


def safe_filename(text: str, max_len: int = 70) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text or "").strip("_").lower()
    return text[:max_len].rstrip("_") or "document"


def fetch_summaries(
    keyword: str = "",
    level: str | None = None,
    categories: list[str] | None = None,
    limit: int = 50,
    page_size: int = 100,
    max_pages: int = 60,
) -> list[dict]:
    """Enumerate scheme summaries via the public search endpoint."""
    results: list[dict] = []
    seen: set[str] = set()
    from_ = 0
    total: int | None = None
    cat_filters = [c.strip().lower() for c in (categories or []) if c.strip()]

    with httpx.Client(follow_redirects=True) as client:
        pages = 0
        while (total is None or from_ < total) and pages < max_pages:
            payload = _get_json(
                client,
                SEARCH_URL,
                params={
                    "lang": "en",
                    "q": "[]",
                    "keyword": keyword,
                    "sort": "",
                    "from": from_,
                    "size": page_size,
                },
            )
            data = payload.get("data") or {}
            total = int((data.get("summary") or {}).get("total") or 0)
            items = (data.get("hits") or {}).get("items") or []
            if not items:
                break

            for item in items:
                fields = item.get("fields") or {}
                slug = fields.get("slug")
                if not slug or slug in seen:
                    continue
                item_level = str(fields.get("level") or "")
                if level and item_level.lower() != level.lower():
                    continue
                cat_text = label_of(fields.get("schemeCategory")).lower() + " " + label_of(
                    fields.get("schemeCategory")
                ).lower()
                if cat_filters and not any(c in cat_text for c in cat_filters):
                    continue
                seen.add(slug)
                results.append(
                    {
                        "id": item.get("id"),
                        "slug": slug,
                        "schemeName": fields.get("schemeName") or slug,
                        "level": item_level,
                        "schemeCategory": label_of(fields.get("schemeCategory")),
                        "nodalMinistryName": label_of(fields.get("nodalMinistryName")),
                        "briefDescription": fields.get("briefDescription") or "",
                    }
                )
                if len(results) >= limit:
                    return results

            from_ += page_size
            pages += 1
            time.sleep(REQUEST_DELAY)
            if len(items) < page_size:
                break
    return results


def to_markdown(detail: dict, docs: dict | None, faqs: dict | None, slug: str) -> str:
    en = (detail or {}).get("en") or {}
    basic = en.get("basicDetails") or {}
    content = en.get("schemeContent") or {}
    elig = en.get("eligibilityCriteria") or {}
    scheme_id = (detail or {}).get("_id") or ""

    scheme_name = label_of(basic.get("schemeName")) or slug
    lines: list[str] = [f"# {scheme_name}", ""]

    ministry = label_of(basic.get("nodalMinistryName"))
    department = label_of(basic.get("nodalDepartmentName"))
    if ministry or department:
        lines.append(f"**Ministry/Department:** {' / '.join(filter(None, [ministry, department]))}")
    lines.append(f"**Level:** {label_of(basic.get('level')) or 'Not specified'}")
    for field, label in [
        ("schemeType", "Scheme type"),
        ("schemeFor", "Scheme for"),
        ("schemeCategory", "Category"),
    ]:
        value = label_of(basic.get(field))
        if value:
            lines.append(f"**{label}:** {value}")
    if basic.get("tags"):
        lines.append(f"**Tags:** {', '.join(map(str, basic.get('tags') or []))}")
    dates = []
    if basic.get("schemeOpenDate"):
        dates.append(f"Open: {label_of(basic.get('schemeOpenDate'))}")
    if basic.get("schemeCloseDate"):
        dates.append(f"Close: {label_of(basic.get('schemeCloseDate'))}")
    if dates:
        lines.append(f"**Dates:** {' | '.join(dates)}")
    lines.append(f"**Source page:** {PUBLIC_SITE.format(slug=slug)}")
    if scheme_id:
        lines.append(f"**MyScheme scheme id:** {scheme_id}")

    description = clean_md(content.get("detailedDescription_md")) or clean_md(
        content.get("briefDescription")
    )
    eligibility = clean_md(elig.get("eligibilityDescription_md")) or clean_md(
        elig.get("eligibilityDescription")
    )
    benefits = clean_md(content.get("benefits_md")) or clean_md(content.get("benefits"))
    exclusions = clean_md(content.get("exclusions_md")) or clean_md(content.get("exclusions"))

    app_sections = []
    for channel in en.get("applicationProcess") or []:
        body = clean_md(channel.get("process_md"))
        if not body:
            continue
        mode = label_of(channel.get("mode")) or "Application"
        url = channel.get("url") or ""
        header = f"### {mode}" + (f" ({url})" if url else "")
        app_sections.append(f"{header}\n{body}")

    docs_en = ((docs or {}).get("en") or {}) if isinstance(docs, dict) else {}
    documents = clean_md(docs_en.get("documentsRequired_md"))

    faq_items = []
    faqs_en = ((faqs or {}).get("en") or {}) if isinstance(faqs, dict) else {}
    for faq in faqs_en.get("faqs") or []:
        question = clean_md(faq.get("question"))
        answer = clean_md(faq.get("answer_md")) or clean_md(faq.get("answer"))
        if question and answer:
            faq_items.append(f"**Q: {question}**\nA: {answer}")

    references = content.get("references") or []
    ref_lines = []
    for ref in references:
        if isinstance(ref, dict) and ref.get("url"):
            title = clean_md(ref.get("title")) or "Reference"
            ref_lines.append(f"- {title}: {str(ref.get('url')).strip()}")

    sections = [
        ("Description", description),
        ("Eligibility", eligibility),
        ("Benefits", benefits),
        ("Exclusions", exclusions),
        ("Application Process", "\n\n".join(app_sections)),
        ("Documents Required", documents),
        ("FAQs", "\n\n".join(faq_items)),
        ("References", "\n".join(ref_lines)),
    ]
    for header, body in sections:
        if body:
            lines.extend(["", f"## {header}", "", body])

    return "\n".join(lines).strip() + "\n"


def _pdf_links(detail: dict) -> list[tuple[str, str]]:
    content = ((detail or {}).get("en") or {}).get("schemeContent") or {}
    links: list[tuple[str, str]] = []
    seen: set[str] = set()
    for ref in content.get("references") or []:
        if not isinstance(ref, dict):
            continue
        url = str(ref.get("url") or "").strip()
        parsed = urllib.parse.urlparse(url)
        if not url or url in seen:
            continue
        if not parsed.path.lower().endswith(".pdf"):
            continue
        seen.add(url)
        links.append((clean_md(ref.get("title")) or "guideline", url))
    return links


def _download_pdf_bytes(client: httpx.Client, url: str, verify: bool) -> bytes:
    with httpx.Client(verify=verify, follow_redirects=True, timeout=60.0) as http:
        with http.stream("GET", url, headers={"User-Agent": "Mozilla/5.0"}) as resp:
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            if "pdf" not in content_type and not url.lower().split("?")[0].endswith(".pdf"):
                raise ValueError(f"not a pdf: {content_type}")
            chunks, size = [], 0
            for chunk in resp.iter_bytes():
                size += len(chunk)
                if size > MAX_PDF_BYTES:
                    raise ValueError("file exceeds size cap")
                chunks.append(chunk)
            return b"".join(chunks)


def download_pdfs(
    client: httpx.Client,
    slug: str,
    links: list[tuple[str, str]],
    out_dir: Path,
    max_per_scheme: int = 3,
) -> tuple[list[str], list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved, failed = [], []
    for i, (title, url) in enumerate(links[:max_per_scheme], start=1):
        fname = f"{slug}__{i}_{safe_filename(title)}.pdf"
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            saved.append(fname)
            continue
        try:
            time.sleep(REQUEST_DELAY)
            data = None
            # Some government sites have incomplete certificate chains; retry
            # without verification, then accept only real PDF bytes.
            try:
                data = _download_pdf_bytes(client, url, verify=True)
            except Exception as inner:
                if "CERTIFICATE" not in str(inner).upper() and "SSL" not in str(inner).upper():
                    raise
                data = _download_pdf_bytes(client, url, verify=False)
            if not data.startswith(b"%PDF"):
                failed.append(f"{url} (response is not a valid PDF, likely a login/error page)")
                continue
            dest.write_bytes(data)
            saved.append(fname)
        except Exception as exc:
            failed.append(f"{url} ({exc})")
    return saved, failed


def collect(
    slugs: list[str] | None = None,
    keyword: str = "",
    level: str | None = None,
    categories: list[str] | None = None,
    limit: int = 50,
    pdfs: bool = True,
    out_dir: Path | None = None,
) -> dict:
    out_dir = Path(out_dir or (config.RAW_DIR / "myscheme"))
    pdf_dir = out_dir.parent / "myscheme_pdfs"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: list[dict] = []
    if slugs:
        targets = [{"slug": s.strip(), "schemeName": s.strip()} for s in slugs if s.strip()]
    else:
        targets = fetch_summaries(keyword=keyword, level=level, categories=categories, limit=limit)

    manifest_path = config.PROCESSED_DIR / "collection_manifest.csv"
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8", newline="") as f:
            manifest_rows = list(csv.DictReader(f))
    done_slugs = {row.get("slug") for row in manifest_rows}

    summary = {"targets": len(targets), "fetched": 0, "skipped": 0, "failed": 0, "pdfs_saved": 0, "pdf_failed": 0}
    with httpx.Client(follow_redirects=True) as client:
        for idx, target in enumerate(targets, start=1):
            slug = target["slug"]
            md_path = out_dir / f"{slug}.md" if not target.get("schemeName") else out_dir / f"{slug}.md"
            if slug in done_slugs and md_path.exists() and md_path.stat().st_size > 0:
                summary["skipped"] += 1
                continue
            try:
                detail_payload = _get_json(client, DETAIL_URL, params={"slug": slug, "lang": "en"})
                detail = detail_payload.get("data")
                if not detail:
                    raise RuntimeError("empty detail response")
                scheme_id = detail.get("_id", "")
                docs = None
                faqs = None
                if scheme_id:
                    time.sleep(REQUEST_DELAY)
                    try:
                        docs = _get_json(client, DOCS_URL.format(scheme_id=scheme_id), params={"lang": "en"}).get("data")
                    except Exception:
                        docs = None
                    time.sleep(REQUEST_DELAY)
                    try:
                        faqs = _get_json(client, FAQS_URL.format(scheme_id=scheme_id), params={"lang": "en"}).get("data")
                    except Exception:
                        faqs = None

                md = to_markdown(detail, docs, faqs, slug)
                md_path.write_text(md, encoding="utf-8")

                saved_pdfs: list[str] = []
                failed_pdfs: list[str] = []
                if pdfs:
                    saved_pdfs, failed_pdfs = download_pdfs(client, slug, _pdf_links(detail), pdf_dir)

                basic = ((detail.get("en") or {}).get("basicDetails") or {})
                manifest_rows.append(
                    {
                        "slug": slug,
                        "scheme_name": label_of(basic.get("schemeName")),
                        "level": label_of(basic.get("level")),
                        "category": label_of(basic.get("schemeCategory")),
                        "ministry": label_of(basic.get("nodalMinistryName")),
                        "md_file": f"myscheme/{slug}.md",
                        "pdfs_saved": ";".join(saved_pdfs),
                        "pdfs_failed": ";".join(failed_pdfs),
                        "source": PUBLIC_SITE.format(slug=slug),
                        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
                summary["fetched"] += 1
                summary["pdfs_saved"] += len(saved_pdfs)
                summary["pdf_failed"] += len(failed_pdfs)
                print(f"[{idx}/{len(targets)}] {slug}: md {len(md)} chars, {len(saved_pdfs)} pdfs")
            except Exception as exc:
                summary["failed"] += 1
                print(f"[{idx}/{len(targets)}] FAILED {slug}: {exc}")
            time.sleep(REQUEST_DELAY)

    if manifest_rows:
        fields = [
            "slug",
            "scheme_name",
            "level",
            "category",
            "ministry",
            "md_file",
            "pdfs_saved",
            "pdfs_failed",
            "source",
            "fetched_at",
        ]
        with open(manifest_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(manifest_rows)

    summary["manifest"] = str(manifest_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect scheme documents from MyScheme.")
    parser.add_argument("--slugs", default="", help="comma-separated MyScheme slugs")
    parser.add_argument("--keyword", default="", help="search keyword, e.g. scholarship")
    parser.add_argument("--level", default=None, help="Central or State")
    parser.add_argument("--categories", default="", help="comma-separated category substrings")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--no-pdfs", action="store_true", help="skip downloading guideline PDFs")
    parser.add_argument("--out", default=str(config.RAW_DIR / "myscheme"))
    args = parser.parse_args()

    slugs = [s.strip() for s in args.slugs.split(",") if s.strip()]
    if not slugs and not args.keyword and not args.level:
        parser.error("provide --slugs, or --keyword/--level/--categories to search")

    summary = collect(
        slugs=slugs or None,
        keyword=args.keyword,
        level=args.level,
        categories=[c for c in args.categories.split(",") if c.strip()] or None,
        limit=args.limit,
        pdfs=not args.no_pdfs,
        out_dir=Path(args.out),
    )
    print(summary)


if __name__ == "__main__":
    main()
