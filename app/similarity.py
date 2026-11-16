from __future__ import annotations

import numpy as np
from scipy import sparse


def doc_norms(D: sparse.csr_matrix) -> np.ndarray:
    """L2 norm of each row of D."""
    squared = D.multiply(D).sum(axis=1)
    return np.sqrt(np.asarray(squared).ravel())


def presence(D: sparse.csr_matrix) -> sparse.csr_matrix:
    """Copy of D with every stored value replaced by 1."""
    P = D.copy()
    P.data = np.ones_like(P.data)
    return P


def dot_scores(D: sparse.csr_matrix, q: np.ndarray) -> np.ndarray:
    """Scores for D @ q, where q is a dense vector of length V."""
    return np.asarray(D @ q).ravel()


def cosine_scores(D: sparse.csr_matrix, q: np.ndarray, norms: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of D and q, with 0 for zero denominators."""
    dots = dot_scores(D, q)
    qnorm = np.linalg.norm(q)
    den = norms * qnorm
    out = np.zeros_like(dots, dtype=np.float64)
    np.divide(dots, den, out=out, where=den != 0.0)
    np.clip(out, 0.0, 1.0, out=out)
    return out


def boolean_scores(P: sparse.csr_matrix, q_ids: np.ndarray, mode: str) -> np.ndarray:
    """OR/AND scores from a presence matrix and distinct query term ids."""
    q_ids = np.asarray(q_ids, dtype=np.int64)
    out = np.zeros(P.shape[0], dtype=np.float64)
    if q_ids.size == 0:
        return out

    q = np.zeros(P.shape[1], dtype=np.float64)
    q[q_ids] = 1.0
    matched = np.rint(np.asarray(P @ q).ravel()).astype(np.int64)

    if mode == "or":
        has_match = matched > 0
        out[has_match] = matched[has_match] / float(q_ids.size)
        return out
    if mode == "and":
        return (matched == q_ids.size).astype(np.float64)
    raise ValueError("Mode booléen invalide.")
