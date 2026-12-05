"""Scoring formulae shared by search and the validation tests.

The postings loop in :mod:`app.search` supplies the dot product, the
precomputed document squared norm, and the query squared norm.  Keeping the
formulae here makes them directly testable without an index.
"""

from __future__ import annotations

import math
from typing import Final, Mapping

FUNCTIONS: Final[tuple[str, ...]] = (
    "and",
    "or",
    "dot",
    "cosine",
    "dice",
    "jaccard",
    "euclidean",
)
RANKED_FUNCTIONS: Final = frozenset({"dot", "cosine", "dice", "jaccard", "euclidean"})


def squared_norm(weights: Mapping[int, float] | list[float] | tuple[float, ...]) -> float:
    values = weights.values() if isinstance(weights, Mapping) else weights
    return sum(float(weight) ** 2 for weight in values)


def dot_score(dot: float) -> float:
    return dot


def cosine_score(dot: float, doc_sq: float, query_sq: float) -> float:
    denominator = math.sqrt(doc_sq * query_sq)
    return dot / denominator if denominator > 0.0 else 0.0


def dice_score(dot: float, doc_sq: float, query_sq: float) -> float:
    denominator = doc_sq + query_sq
    return (2.0 * dot / denominator) if denominator > 0.0 else 0.0


def jaccard_score(dot: float, doc_sq: float, query_sq: float) -> float:
    denominator = doc_sq + query_sq - dot
    return dot / denominator if denominator > 0.0 else 0.0


def euclidean_distance(dot: float, doc_sq: float, query_sq: float) -> float:
    # The expanded form avoids materialising a dense document vector.
    return math.sqrt(max(0.0, doc_sq + query_sq - 2.0 * dot))


def score(function: str, dot: float, doc_sq: float, query_sq: float) -> float:
    if function == "dot":
        return dot_score(dot)
    if function == "cosine":
        return cosine_score(dot, doc_sq, query_sq)
    if function == "dice":
        return dice_score(dot, doc_sq, query_sq)
    if function == "jaccard":
        return jaccard_score(dot, doc_sq, query_sq)
    if function == "euclidean":
        return euclidean_distance(dot, doc_sq, query_sq)
    raise ValueError(f"Unknown ranked matching function: {function}")


def query_weight(
    frequency: int,
    maximum: int,
    model: str,
    idf: float = 0.0,
) -> float:
    if model == "BoW":
        return 1.0
    if model == "F":
        return float(frequency)
    tf = frequency / maximum if maximum else 0.0
    if model == "TF":
        return tf
    if model == "TF-IDF":
        return tf * idf
    raise ValueError(f"Unknown model: {model}")
