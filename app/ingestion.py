from __future__ import annotations

import re
from pathlib import Path
from typing import Final, TypedDict

SRC: Final[Path] = Path(__file__).resolve().parents[1] / "data" / "reuters" / "source"

REUTERS_OPEN: Final = "<REUTERS"
REUTERS_CLOSE: Final = "</REUTERS>"
TEXT_OPEN: Final = "<TEXT>"
TEXT_CLOSE: Final = "</TEXT>"
BODY_OPEN: Final = "<BODY>"
BODY_CLOSE: Final = "</BODY>"
TITLE_OPEN: Final = "<TITLE>"
TITLE_CLOSE: Final = "</TITLE>"
TOPICS_OPEN: Final = "<TOPICS>"
TOPICS_CLOSE: Final = "</TOPICS>"
TOPIC_RE: Final = re.compile(r"<D>([^<]+)</D>")
NEWID_RE: Final = re.compile(r'NEWID="([0-9]+)"')
SPLIT_RE: Final = re.compile(r'LEWISSPLIT="([^"]*)"')


class Corpus(TypedDict):
    documents: dict[str, str]
    titles: dict[str, str]
    classes: dict[str, list[str]]
    splits: dict[str, str]
    files: int
    duplicates: int
    empty_text: int
    topic_documents: int
    class_counts: dict[str, int]


def _between(s: str, start: str, end: str) -> str | None:
    """Text between the first ``start`` and the following ``end``, or None."""
    i = s.find(start)
    if i == -1:
        return None
    j = s.find(end, i + len(start))
    return None if j == -1 else s[i + len(start):j]


def _newid(header: str) -> str | None:
    match = NEWID_RE.search(header)
    return match.group(1) if match else None


def _split(header: str) -> str:
    match = SPLIT_RE.search(header)
    return match.group(1) if match else ""


def _records(raw: str):
    """Yield ``(header, body)`` for each complete ``<REUTERS ...>`` record."""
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
    text = _between(body, TEXT_OPEN, TEXT_CLOSE)
    if text is None:
        text = _between(body, BODY_OPEN, BODY_CLOSE)
    return text or ""


def _title(body: str) -> str:
    title = _between(body, TITLE_OPEN, TITLE_CLOSE)
    return " ".join((title or "").split())


def _classes(body: str) -> list[str]:
    topics = _between(body, TOPICS_OPEN, TOPICS_CLOSE) or ""
    seen: set[str] = set()
    result = []
    for value in TOPIC_RE.findall(topics):
        value = value.strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def load_documents(src: Path = SRC) -> Corpus:
    """Parse the complete Reuters SGM collection, preserving class metadata."""
    documents: dict[str, str] = {}
    titles: dict[str, str] = {}
    classes: dict[str, list[str]] = {}
    splits: dict[str, str] = {}
    duplicates = 0
    topic_documents = 0
    class_counts: dict[str, int] = {}
    files = sorted(path for path in src.iterdir() if path.suffix.lower() == ".sgm")
    for path in files:
        for header, body in _records(path.read_text(encoding="latin-1")):
            newid = _newid(header)
            if newid is None:
                continue
            if newid in documents:
                duplicates += 1
                continue
            document = _text(body)
            labels = _classes(body)
            documents[newid] = document
            titles[newid] = _title(body)
            classes[newid] = labels
            splits[newid] = _split(header)
            if labels:
                topic_documents += 1
                for label in labels:
                    class_counts[label] = class_counts.get(label, 0) + 1
    return {
        "documents": documents,
        "titles": titles,
        "classes": classes,
        "splits": splits,
        "files": len(files),
        "duplicates": duplicates,
        "empty_text": sum(1 for text in documents.values() if not text.strip()),
        "topic_documents": topic_documents,
        "class_counts": class_counts,
    }


def _numeric_key(doc_id: str) -> tuple[int, int | str]:
    try:
        return (0, int(doc_id))
    except ValueError:
        return (1, doc_id)
