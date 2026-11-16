from __future__ import annotations

from pathlib import Path
from typing import Final, TypedDict

SRC: Final[Path] = Path(__file__).resolve().parents[1] / "data" / "reuters" / "source"

REUTERS_OPEN: Final = "<REUTERS"
REUTERS_CLOSE: Final = "</REUTERS>"
TEXT_OPEN: Final = "<TEXT>"
TEXT_CLOSE: Final = "</TEXT>"
BODY_OPEN: Final = "<BODY>"
BODY_CLOSE: Final = "</BODY>"


class Corpus(TypedDict):
    documents: dict[str, str]
    files: int
    duplicates: int
    empty_text: int


def _between(s: str, start: str, end: str) -> str | None:
    """Text between the first `start` and the following `end`, or None."""
    i = s.find(start)
    if i == -1:
        return None
    j = s.find(end, i + len(start))
    return None if j == -1 else s[i + len(start):j]


def _newid(header: str) -> str | None:
    """Digits of the NEWID attribute, or None (same rule as the original regex)."""
    i = header.find('NEWID="')
    if i == -1:
        return None
    start = i + 7
    end = header.find('"', start)
    if end == -1:
        return None
    value = header[start:end]
    return value if value.isdigit() else None


def _records(raw: str):
    """Yield (header, body) for each complete <REUTERS ...>...</REUTERS>."""
    pos = 0
    while (start := raw.find(REUTERS_OPEN, pos)) != -1:
        if (gt := raw.find(">", start)) == -1:
            return
        if (close := raw.find(REUTERS_CLOSE, gt)) == -1:
            return
        yield raw[start:gt], raw[gt + 1:close]
        pos = close + len(REUTERS_CLOSE)


def _text(body: str) -> str:
    """TEXT content if present, else BODY content, else empty."""
    t = _between(body, TEXT_OPEN, TEXT_CLOSE)
    if t is None:
        t = _between(body, BODY_OPEN, BODY_CLOSE)
    return t or ""


def load_documents(src: Path = SRC) -> Corpus:
    documents: dict[str, str] = {}
    duplicates = 0
    files = sorted(src.iterdir())
    for path in files:
        for header, body in _records(path.read_text(encoding="latin-1")):
            newid = _newid(header)
            if newid is None:
                continue
            if newid in documents:
                duplicates += 1
                continue
            documents[newid] = _text(body)
    return {
        "documents": documents,
        "files": len(files),
        "duplicates": duplicates,
        "empty_text": sum(1 for t in documents.values() if not t.strip()),
    }
