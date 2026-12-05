"""Pure-Python construction of the four weighting models.

No NumPy or SciPy is used anywhere in the indexing path.  Each model has the
three required representations:

* ``docs_terms`` -- one posting list per document: ``(term_id, weight)``;
* ``terms_docs`` -- one posting list per vocabulary term: ``(doc_id, weight)``;
* ``inverted``   -- the term -> document postings used by search.

The last two contain the same values by definition; both are materialised so
the admin can inspect and export either representation independently.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence

MODELS: tuple[str, ...] = ("BoW", "F", "TF", "TF-IDF")
REPRESENTATIONS: tuple[str, ...] = ("docs_terms", "terms_docs", "inverted")

Posting = list[list[int | float]]
Table = dict[str, list[Posting]]
Tables = dict[str, Table]


def vocabulary(token_lists: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    return tuple(sorted({term for tokens in token_lists.values() for term in tokens}))


def idf_values(document_frequencies: Sequence[int], n_docs: int) -> tuple[float, ...]:
    """Unsmoothed base-2 IDF: ``log2(N / df)``."""
    if n_docs <= 0:
        return tuple(0.0 for _ in document_frequencies)
    return tuple(
        math.log2(n_docs / df) if df > 0 else 0.0
        for df in document_frequencies
    )


def _posting_rows(
    doc_ids: Sequence[str],
    vocab: tuple[str, ...],
    token_lists: Mapping[str, Sequence[str]],
) -> tuple[list[Counter[str]], tuple[float, ...]]:
    term_ids = {term: index for index, term in enumerate(vocab)}
    counters = [Counter(token_lists[doc_id]) for doc_id in doc_ids]
    df = [0] * len(vocab)
    for counts in counters:
        for term in counts:
            df[term_ids[term]] += 1
    return counters, tuple(df)


def _model_rows(
    doc_ids: Sequence[str],
    vocab: tuple[str, ...],
    counters: Sequence[Counter[str]],
    idf: tuple[float, ...],
    model: str,
) -> tuple[list[Posting], list[Posting]]:
    term_ids = {term: index for index, term in enumerate(vocab)}
    docs_terms: list[Posting] = []
    terms_docs: list[Posting] = [[] for _ in vocab]

    for doc_index, counts in enumerate(counters):
        maximum = max(counts.values(), default=0)
        row: Posting = []
        for term in sorted(counts, key=term_ids.__getitem__):
            term_id = term_ids[term]
            frequency = counts[term]
            if model == "BoW":
                weight: float = 1.0
            elif model == "F":
                weight = float(frequency)
            elif model == "TF":
                weight = frequency / maximum if maximum else 0.0
            elif model == "TF-IDF":
                weight = (frequency / maximum if maximum else 0.0) * idf[term_id]
            else:  # pragma: no cover - guarded by callers
                raise ValueError(f"Unknown model: {model}")
            if weight <= 0.0:
                continue
            row.append([term_id, weight])
            terms_docs[term_id].append([doc_index, weight])
        docs_terms.append(row)

    # Posting lists are already in ascending document order because documents
    # are processed in index order.
    return docs_terms, terms_docs


def build_index(
    token_lists: Mapping[str, Sequence[str]],
    doc_ids: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[float, ...], Tables]:
    """Build every model/representation.

    Returns ``(doc_ids, vocab, idf, tables)``.  When ``doc_ids`` is omitted the
    mapping's insertion order is used; callers normally pass NEWIDs sorted
    numerically so ties and serialised output are deterministic.
    """
    if doc_ids is None:
        doc_ids = tuple(token_lists)
    else:
        doc_ids = tuple(doc_ids)
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("doc_ids must be unique")
    if set(doc_ids) != set(token_lists):
        raise ValueError("doc_ids and token_lists must describe the same documents")

    vocab = vocabulary(token_lists)
    counters, df = _posting_rows(doc_ids, vocab, token_lists)
    idf = idf_values(df, len(doc_ids))

    tables: Tables = {}
    for model in MODELS:
        docs_terms, terms_docs = _model_rows(doc_ids, vocab, counters, idf, model)
        # inverted is an explicitly independent copy of the term postings.
        inverted = [[] for _ in vocab]
        for term_id, postings in enumerate(terms_docs):
            inverted[term_id] = [[doc_index, weight] for doc_index, weight in postings]
        tables[model] = {
            "docs_terms": docs_terms,
            "terms_docs": terms_docs,
            "inverted": inverted,
        }
    return doc_ids, vocab, idf, tables


def build_tables(
    token_lists: Mapping[str, Sequence[str]],
    doc_ids: Sequence[str] | None = None,
):
    """Backward-compatible name for :func:`build_index`."""
    return build_index(token_lists, doc_ids)


def doc_squared_norms(rows: Sequence[Posting]) -> tuple[float, ...]:
    return tuple(sum(float(weight) ** 2 for _, weight in row) for row in rows)


def representation_size(rows: Sequence[Posting]) -> tuple[int, int]:
    """Return ``(nnz, approximate JSON bytes)`` for an admin summary."""
    nnz = sum(len(row) for row in rows)
    # Two numbers per posting plus brackets/commas. This is an estimate used
    # only for the admin overview; storage reports its real byte count.
    return nnz, nnz * 18
