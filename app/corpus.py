"""Working-corpus selection and frozen query metadata.

The collection is sampled deterministically: take the first 110 NEWIDs (in
ascending numeric order) for each of ten classes, then keep the union.  This
keeps every class at roughly 100 documents and yields 1,023 unique documents,
comfortably above the 1,000-document requirement.  Multi-label documents keep
all their TOPICS labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from app import nlp
from app.ingestion import Corpus

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
CLASSES_PATH: Final[Path] = ROOT / "data" / "corpus" / "classes.json"
QRELS_PATH: Final[Path] = ROOT / "data" / "queries" / "qrels.txt"
QUERIES_PATH: Final[Path] = ROOT / "data" / "queries" / "queries.json"

WORKING_CLASSES: Final[tuple[str, ...]] = (
    "earn",
    "acq",
    "money-fx",
    "crude",
    "grain",
    "trade",
    "interest",
    "ship",
    "coffee",
    "gold",
)
TARGET_PER_CLASS: Final = 110


def _numeric_key(doc_id: str) -> tuple[int, int | str]:
    try:
        return (0, int(doc_id))
    except ValueError:
        return (1, doc_id)


def select_working_corpus(corpus: Corpus, target_per_class: int = TARGET_PER_CLASS) -> Corpus:
    by_class: dict[str, list[str]] = {name: [] for name in WORKING_CLASSES}
    for doc_id, labels in corpus["classes"].items():
        for label in labels:
            if label in by_class:
                by_class[label].append(doc_id)

    selected: set[str] = set()
    for name in WORKING_CLASSES:
        candidates = sorted(by_class[name], key=_numeric_key)
        selected.update(candidates[:target_per_class])

    doc_ids = sorted(selected, key=_numeric_key)
    documents = {doc_id: corpus["documents"][doc_id] for doc_id in doc_ids}
    titles = {doc_id: corpus["titles"].get(doc_id, "") for doc_id in doc_ids}
    classes = {doc_id: list(corpus["classes"].get(doc_id, [])) for doc_id in doc_ids}
    splits = {doc_id: corpus["splits"].get(doc_id, "") for doc_id in doc_ids}
    class_counts = {
        name: sum(1 for labels in classes.values() if name in labels)
        for name in WORKING_CLASSES
    }
    return {
        "documents": documents,
        "titles": titles,
        "classes": classes,
        "splits": splits,
        "files": corpus["files"],
        "duplicates": corpus["duplicates"],
        "empty_text": sum(1 for text in documents.values() if not text.strip()),
        "topic_documents": len(doc_ids),
        "class_counts": class_counts,
    }


def select_topics_classes(corpus: Corpus) -> Corpus:
    """Filter by classes only (no sampling), retained for diagnostics."""
    keep = {
        doc_id for doc_id, labels in corpus["classes"].items()
        if any(name in WORKING_CLASSES for name in labels)
    }
    doc_ids = sorted(keep, key=_numeric_key)
    return {
        "documents": {doc_id: corpus["documents"][doc_id] for doc_id in doc_ids},
        "titles": {doc_id: corpus["titles"].get(doc_id, "") for doc_id in doc_ids},
        "classes": {doc_id: corpus["classes"].get(doc_id, []) for doc_id in doc_ids},
        "splits": {doc_id: corpus["splits"].get(doc_id, "") for doc_id in doc_ids},
        "files": corpus["files"],
        "duplicates": corpus["duplicates"],
        "empty_text": 0,
        "topic_documents": len(doc_ids),
        "class_counts": {},
    }


def document_metadata(corpus: Corpus) -> dict[str, dict]:
    """Compact per-document data persisted with the index."""
    result = {}
    for doc_id, text in corpus["documents"].items():
        cleaned = nlp.tag_clean(text)
        title = " ".join(nlp.tag_clean(corpus["titles"].get(doc_id, "")).split())
        result[doc_id] = {
            "title": title,
            "snippet": " ".join(cleaned.split())[:1200],
            "classes": list(corpus["classes"].get(doc_id, [])),
            "lewissplit": corpus["splits"].get(doc_id, ""),
        }
    return result


def write_classes(corpus: Corpus, path: Path = CLASSES_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    document_data = {
        doc_id: {
            "classes": list(corpus["classes"].get(doc_id, [])),
            "lewissplit": corpus["splits"].get(doc_id, ""),
        }
        for doc_id in corpus["documents"]
    }
    payload = {
        "classes": list(WORKING_CLASSES),
        "class_counts": dict(corpus["class_counts"]),
        "documents": document_data,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def read_classes(path: Path = CLASSES_PATH) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("documents", {})


def write_qrels(corpus: Corpus, path: Path = QRELS_PATH) -> Path:
    """Write binary TREC qrels: one line per (class, relevant NEWID)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for name in WORKING_CLASSES:
        for doc_id in sorted(corpus["documents"], key=_numeric_key):
            if name in corpus["classes"].get(doc_id, []):
                lines.append(f"{name} 0 {doc_id} 1")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_queries(path: Path = QUERIES_PATH) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    classes = [item["class"] for item in payload["classes"]]
    if tuple(classes) != WORKING_CLASSES:
        raise ValueError("queries.json does not contain the frozen class order")
    return list(payload["classes"])
