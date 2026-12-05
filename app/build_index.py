"""Build the working-corpus index from the raw SGM files.

Usage::

    REUTERS_IR_SECRET=... .venv/bin/python -m app.build_index

The command is intentionally independent of Uvicorn so the checked-in index can
be regenerated in one step.  It writes a versioned named index under
``data/indexes/<name>``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app import corpus, indexing, ingestion, nlp, storage


def build(name: str = storage.DEFAULT_INDEX_NAME, target_per_class: int = corpus.TARGET_PER_CLASS) -> dict:
    full = ingestion.load_documents()
    working = corpus.select_working_corpus(full, target_per_class)
    if len(working["documents"]) < 1000:
        raise RuntimeError(
            f"Working corpus has only {len(working['documents'])} documents; at least 1000 are required."
        )

    corpus.write_classes(working)
    corpus.write_qrels(working)

    doc_ids = sorted(working["documents"], key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    token_lists = {
        doc_id: nlp.run_pipeline(working["documents"][doc_id], nlp.PIPELINE_STEPS)
        for doc_id in doc_ids
    }
    _, vocab, idf, tables = indexing.build_index(token_lists, doc_ids)
    metadata = corpus.document_metadata(working)
    storage.save_index(
        tables,
        doc_ids,
        vocab,
        idf,
        metadata,
        nlp.PIPELINE_STEPS,
        index_name=name,
    )
    return {
        "name": name,
        "full_documents": len(full["documents"]),
        "documents": len(doc_ids),
        "vocabulary": len(vocab),
        "class_counts": working["class_counts"],
        "files": full["files"],
        "duplicates": full["duplicates"],
        "empty_text": working["empty_text"],
        "path": str(storage.resolve_index(name)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Reuters IR working-corpus index.")
    parser.add_argument("--name", default=storage.DEFAULT_INDEX_NAME)
    parser.add_argument("--per-class", type=int, default=corpus.TARGET_PER_CLASS)
    args = parser.parse_args()
    result = build(args.name, args.per_class)
    print(
        f"Index {result['name']}: {result['documents']} documents, "
        f"{result['vocabulary']} terms, saved to {result['path']}"
    )
    for name, count in result["class_counts"].items():
        print(f"  {name:10s} {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
