"""Small, dependency-free text chunker."""
import re


def _split_long(piece: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(piece) <= target_chars:
        return [piece]
    out, start, step = [], 0, max(1, target_chars - overlap_chars)
    while start < len(piece):
        out.append(piece[start : start + target_chars])
        if start + target_chars >= len(piece):
            break
        start += step
    return out


def chunk_text(
    text: str,
    target_chars: int = 2400,
    overlap_chars: int = 360,
) -> list[str]:
    """Split text on paragraph boundaries, keeping ~target_chars with overlap."""
    text = re.sub(r"\r\n?", "\n", text or "").strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if not text:
        return []

    overlap_chars = min(overlap_chars, max(0, target_chars - 1))

    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if para:
            pieces.extend(_split_long(para, target_chars, overlap_chars))

    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        candidate = f"{buf}\n\n{piece}" if buf else piece
        if len(candidate) <= target_chars:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
            tail = buf[-overlap_chars:] if overlap_chars else ""
            buf = f"{tail}\n\n{piece}".strip() if tail else piece
        else:
            buf = piece
        # A single piece can still exceed the limit after overlap was prepended.
        if len(buf) > int(target_chars * 1.4):
            overflow = _split_long(buf, target_chars, overlap_chars)
            chunks.extend(overflow[:-1])
            buf = overflow[-1]
    if buf:
        chunks.append(buf)
    return [c.strip() for c in chunks if c.strip()]


def extract_year(*candidates: str) -> int | None:
    years: list[int] = []
    for text in candidates:
        if not text:
            continue
        years.extend(int(m) for m in re.findall(r"(?<!\d)(20\d{2})(?!\d)", text))
    return max(years) if years else None
