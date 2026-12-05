"""Version-3 JSON persistence for the pure-Python index.

Layout of one named index::

    data/indexes/<name>/
      manifest.json
      doc_ids.json
      vocab.json
      idf.json
      docs.json
      BoW/{docs_terms,terms_docs,inverted}.json
      F/{...}.json
      TF/{...}.json
      TF-IDF/{...}.json

The save is staged in a temporary sibling directory and swapped into place, so
an interrupted write never destroys a readable index.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, Mapping, NamedTuple, Sequence

from app.indexing import MODELS, REPRESENTATIONS, Tables

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
INDEX_ROOT: Final[Path] = ROOT / "data" / "indexes"
DEFAULT_INDEX_NAME: Final = "default"
FORMAT: Final = "reuters-ir-index"
VERSION: Final = 3
NAME_RE: Final = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


class IndexFormatError(ValueError):
    """The files on disk do not form a valid index of the expected format."""


class LoadedIndex(NamedTuple):
    manifest: dict
    doc_ids: tuple[str, ...]
    vocab: tuple[str, ...]
    idf: tuple[float, ...]
    tables: Tables
    docs: Mapping[str, dict]


def resolve_index(name: str = DEFAULT_INDEX_NAME) -> Path:
    if not isinstance(name, str) or NAME_RE.fullmatch(name) is None:
        raise ValueError("Invalid index name.")
    return INDEX_ROOT / name


def list_indexes() -> list[dict]:
    indexes = []
    if INDEX_ROOT.exists():
        for path in sorted(INDEX_ROOT.iterdir()):
            if not path.is_dir() or NAME_RE.fullmatch(path.name) is None:
                continue
            manifest_path = path / "manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                manifest = _read_json(manifest_path)
            except (OSError, ValueError):
                continue
            if manifest.get("format") == FORMAT and manifest.get("version") == VERSION:
                indexes.append({
                    "name": path.name,
                    "document_count": manifest.get("document_count", 0),
                    "vocabulary_size": manifest.get("vocabulary_size", 0),
                    "created_utc": manifest.get("created_utc"),
                    "classes": manifest.get("classes", []),
                })
    return indexes


def save_index(
    tables: Mapping[str, Mapping[str, object]],
    doc_ids: Sequence[str],
    vocab: Sequence[str],
    idf: Sequence[float],
    docs: Mapping[str, dict],
    steps: Sequence[str],
    index_name: str = DEFAULT_INDEX_NAME,
    index_dir: Path | None = None,
) -> Path:
    """Atomically write a complete named index and return its directory."""
    target = Path(index_dir) if index_dir is not None else resolve_index(index_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f"{target.name}.staging-{uuid.uuid4().hex}")
    staging.mkdir()
    doc_ids = tuple(doc_ids)
    vocab = tuple(vocab)
    idf = tuple(float(value) for value in idf)

    classes = sorted({cls for entry in docs.values() for cls in entry.get("classes", [])})
    class_counts = {cls: 0 for cls in classes}
    for entry in docs.values():
        for cls in entry.get("classes", []):
            class_counts[cls] = class_counts.get(cls, 0) + 1

    try:
        for model in MODELS:
            folder = staging / model
            folder.mkdir()
            reps = tables[model]
            for representation in REPRESENTATIONS:
                _write_json(folder / f"{representation}.json", reps[representation])

        _write_json(staging / "idf.json", list(idf))
        _write_json(staging / "vocab.json", list(vocab))
        _write_json(staging / "doc_ids.json", list(doc_ids))
        _write_json(staging / "docs.json", docs)
        _write_json(staging / "manifest.json", {
            "format": FORMAT,
            "version": VERSION,
            "name": target.name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "document_count": len(doc_ids),
            "vocabulary_size": len(vocab),
            "preprocessing": {"steps": list(steps)},
            "models": list(MODELS),
            "representations": list(REPRESENTATIONS),
            "classes": classes,
            "class_counts": class_counts,
        })
        _swap_in(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def load_index(index_dir: Path | None = None, index_name: str = DEFAULT_INDEX_NAME) -> LoadedIndex:
    path = Path(index_dir) if index_dir is not None else resolve_index(index_name)
    manifest = _read_json(path / "manifest.json")
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        raise IndexFormatError(f"{path}: not a {FORMAT} v{VERSION} index")

    vocab = tuple(_read_json(path / "vocab.json"))
    doc_ids = tuple(_read_json(path / "doc_ids.json"))
    idf = tuple(float(value) for value in _read_json(path / "idf.json"))
    docs = _read_json(path / "docs.json")

    tables: Tables = {}
    for model in MODELS:
        folder = path / model
        tables[model] = {
            representation: _read_json(folder / f"{representation}.json")
            for representation in REPRESENTATIONS
        }

    _check_shapes(manifest, doc_ids, vocab, idf, tables, docs)
    return LoadedIndex(manifest, doc_ids, vocab, idf, tables, docs)


# -- helpers -----------------------------------------------------------------
def _check_shapes(manifest, doc_ids, vocab, idf, tables, docs) -> None:
    n_docs = len(doc_ids)
    n_terms = len(vocab)
    if len(set(doc_ids)) != n_docs:
        raise IndexFormatError("doc_ids contains duplicates")
    if set(docs) != set(doc_ids):
        raise IndexFormatError("docs.json and doc_ids.json disagree")
    if len(idf) != n_terms:
        raise IndexFormatError("idf.json does not match the vocabulary")
    for doc_id in doc_ids:
        entry = docs[doc_id]
        if not isinstance(entry, dict) or not isinstance(entry.get("classes"), list):
            raise IndexFormatError(f"missing metadata for document {doc_id}")
    for model in MODELS:
        if model not in tables:
            raise IndexFormatError(f"missing model {model}")
        reps = tables[model]
        if len(reps["docs_terms"]) != n_docs:
            raise IndexFormatError(f"{model}/docs_terms has the wrong row count")
        if len(reps["terms_docs"]) != n_terms:
            raise IndexFormatError(f"{model}/terms_docs has the wrong row count")
        if len(reps["inverted"]) != n_terms:
            raise IndexFormatError(f"{model}/inverted has the wrong row count")
        _check_postings(reps["docs_terms"], n_terms, n_docs, "docs_terms", model)
        _check_postings(reps["terms_docs"], n_docs, n_terms, "terms_docs", model)
        _check_postings(reps["inverted"], n_docs, n_terms, "inverted", model)


def _check_postings(
    rows, id_limit: int, row_limit: int, representation: str, model: str
) -> None:
    for row_index, row in enumerate(rows):
        previous = -1
        for entry in row:
            if not isinstance(entry, list) or len(entry) != 2:
                raise IndexFormatError(f"{model}/{representation} has a malformed posting")
            entry_id, weight = entry
            if not isinstance(entry_id, int) or not 0 <= entry_id < id_limit:
                raise IndexFormatError(f"{model}/{representation} has an invalid id")
            if not isinstance(weight, (int, float)):
                raise IndexFormatError(f"{model}/{representation} has a non-numeric weight")
            if entry_id <= previous:
                raise IndexFormatError(f"{model}/{representation} postings are not sorted")
            previous = entry_id
        if row_index >= row_limit:
            raise IndexFormatError(f"{model}/{representation} has too many rows")


def _swap_in(staging: Path, target: Path) -> None:
    old = target.with_name(f"{target.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        os.replace(target, old)
    os.replace(staging, target)
    if old.exists():
        shutil.rmtree(old)


def _write_json(path: Path, obj) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
