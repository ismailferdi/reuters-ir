from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, Mapping, NamedTuple, Sequence

import numpy as np
from scipy import sparse

from app.indexing import Postings

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
INDEX_DIR: Final[Path] = ROOT / "data" / "indexes"

FORMAT: Final = "reuters-ir-index"
VERSION: Final = 2
MODELS: Final = ("F", "TF", "IDF", "TFIDF")
REPRESENTATIONS: Final = ("docs_terms", "terms_docs", "inverted")


class IndexFormatError(ValueError):
    """The files on disk do not form a valid index of the expected format."""


class LoadedIndex(NamedTuple):
    manifest: dict
    doc_ids: tuple[str, ...]
    vocab: tuple[str, ...]
    idf: np.ndarray
    tables: Mapping[str, Mapping[str, object]]


def save_index(
    tables: Mapping[str, Mapping[str, object]],
    doc_ids: Sequence[str],
    vocab: Sequence[str],
    idf: np.ndarray,
    steps: Sequence[str],
    index_dir: Path = INDEX_DIR,
    compressed: bool = False,
) -> Path:
    """Write the whole index, then swap it into place. A failed save leaves the old index intact."""
    index_dir = Path(index_dir)
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = index_dir.with_name(f"{index_dir.name}.staging-{uuid.uuid4().hex}")
    staging.mkdir()
    try:
        for model in MODELS:
            folder = staging / model
            folder.mkdir()
            reps = tables[model]
            _save_sparse(folder / "docs_terms.npz", reps["docs_terms"], compressed)
            _save_sparse(folder / "terms_docs.npz", reps["terms_docs"], compressed)
            _save_postings(folder / "inverted.npz", reps["inverted"], compressed)

        np.save(staging / "idf.npy", np.asarray(idf, dtype=np.float64))
        _write_json(staging / "vocab.json", list(vocab))
        _write_json(staging / "doc_ids.json", list(doc_ids))
        _write_json(staging / "manifest.json", {
            "format": FORMAT,
            "version": VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "document_count": len(doc_ids),
            "vocabulary_size": len(vocab),
            "preprocessing": {"steps": list(steps)},
            "models": list(MODELS),
            "representations": list(REPRESENTATIONS),
            "compressed": compressed,
        })
        _swap_in(staging, index_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return index_dir


def load_index(index_dir: Path = INDEX_DIR) -> LoadedIndex:
    index_dir = Path(index_dir)
    manifest = _read_json(index_dir / "manifest.json")
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        raise IndexFormatError(f"{index_dir}: not a {FORMAT} v{VERSION} index")

    vocab = tuple(_read_json(index_dir / "vocab.json"))
    doc_ids = tuple(_read_json(index_dir / "doc_ids.json"))
    idf = np.load(index_dir / "idf.npy")

    tables: dict[str, dict[str, object]] = {}
    for model in MODELS:
        folder = index_dir / model
        tables[model] = {
            "docs_terms": sparse.load_npz(folder / "docs_terms.npz").tocsr(),
            "terms_docs": sparse.load_npz(folder / "terms_docs.npz").tocsr(),
            "inverted": _load_postings(folder / "inverted.npz"),
        }

    _check_shapes(len(doc_ids), len(vocab), idf, tables)
    return LoadedIndex(manifest, doc_ids, vocab, idf, tables)


# --- helpers ----------------------------------------------------------------

def _save_sparse(path: Path, m: sparse.csr_matrix, compressed: bool) -> None:
    sparse.save_npz(path, m, compressed=compressed)


def _save_postings(path: Path, p: Postings, compressed: bool) -> None:
    saver = np.savez_compressed if compressed else np.savez
    saver(path, indptr=p.indptr, doc_index=p.doc_index, weights=p.weights)


def _load_postings(path: Path) -> Postings:
    with np.load(path) as z:
        return Postings(z["indptr"], z["doc_index"], z["weights"])


def _check_shapes(n_docs, n_terms, idf, tables) -> None:
    if idf.shape != (n_terms,):
        raise IndexFormatError(f"idf has shape {idf.shape}, expected ({n_terms},)")
    for model, reps in tables.items():
        if reps["docs_terms"].shape != (n_docs, n_terms):
            raise IndexFormatError(f"{model}/docs_terms shape {reps['docs_terms'].shape}")
        if reps["terms_docs"].shape != (n_terms, n_docs):
            raise IndexFormatError(f"{model}/terms_docs shape {reps['terms_docs'].shape}")
        if len(reps["inverted"].indptr) != n_terms + 1:
            raise IndexFormatError(f"{model}/inverted has {len(reps['inverted'].indptr) - 1} terms")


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
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
