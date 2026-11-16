from __future__ import annotations

from typing import Mapping, NamedTuple, Sequence

import numpy as np
from scipy import sparse

Matrix = sparse.csr_matrix


class Postings(NamedTuple):
    """Inverted list as NumPy arrays: for term t, doc_index[indptr[t]:indptr[t+1]]
    are its documents and weights[...] their weights."""
    indptr: np.ndarray
    doc_index: np.ndarray
    weights: np.ndarray


# --- preparation ---------------------------------------------------------

def vocabulary(token_lists: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    return tuple(sorted({t for toks in token_lists.values() for t in toks}))


def counts(token_lists: Mapping[str, Sequence[str]], vocab: tuple[str, ...]) -> Matrix:
    """Documents x terms matrix of raw occurrence counts (rows follow token_lists order)."""
    term_id = {t: i for i, t in enumerate(vocab)}
    n_docs = len(token_lists)
    lengths = np.fromiter((len(toks) for toks in token_lists.values()), dtype=np.int64, count=n_docs)
    total = int(lengths.sum())
    cols = np.fromiter((term_id[t] for toks in token_lists.values() for t in toks),
                       dtype=np.int32, count=total)
    rows = np.repeat(np.arange(n_docs, dtype=np.int32), lengths)
    return sparse.csr_matrix((np.ones(total, dtype=np.float64), (rows, cols)),
                             shape=(n_docs, len(vocab)))


# --- the four models ------------------------------------------------------

def F(c: Matrix) -> Matrix:
    """Raw frequency: the count of each term in each document."""
    return c.copy()


def TF(c: Matrix) -> Matrix:
    """Term frequency normalised by the most frequent term of each document."""
    row_max = np.asarray(c.max(axis=1).todense()).ravel()
    row_max[row_max == 0] = 1.0                       # empty documents have no entries
    out = c.copy()
    out.data = c.data / np.repeat(row_max, np.diff(c.indptr))
    return out


def IDF(c: Matrix) -> np.ndarray:
    """Inverse document frequency per term, natural log, unsmoothed: ln(N / df).
    Returns a 1-D array with one value per vocabulary term."""
    n_docs = c.shape[0]
    df = np.bincount(c.indices, minlength=c.shape[1])
    idf = np.zeros(c.shape[1], dtype=np.float64)
    present = df > 0
    idf[present] = np.log(n_docs / df[present])
    return idf


def IDF_matrix(c: Matrix, idf: np.ndarray) -> Matrix:
    """Documents x terms matrix holding IDF(t) at each position where term t occurs.
    This is the 2-D form of the IDF model, so it can be stored like the others."""
    out = c.copy()
    out.data = idf[c.indices]
    out.eliminate_zeros()
    return out


def TFIDF(tf: Matrix, idf: np.ndarray) -> Matrix:
    """TF multiplied by IDF. Terms with IDF 0 are removed."""
    out = tf.copy()
    out.data = tf.data * idf[tf.indices]
    out.eliminate_zeros()
    return out


# --- the three representations -------------------------------------------

def docs_terms(m: Matrix) -> Matrix:
    """Documents x terms."""
    return m.tocsr()


def terms_docs(m: Matrix) -> Matrix:
    """Terms x documents (transpose, stored row-major by term)."""
    return m.T.tocsr()


def inverted(m: Matrix) -> Postings:
    """Inverted list (posting lists). Shares its arrays with terms_docs(m)."""
    td = terms_docs(m)
    return Postings(td.indptr, td.indices, td.data)


# --- memory --------------------------------------------------------------

def csr_bytes(m: Matrix) -> int:
    return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes


def postings_bytes(p: Postings) -> int:
    return p.indptr.nbytes + p.doc_index.nbytes + p.weights.nbytes



def build_tables(token_lists: Mapping[str, Sequence[str]]):
    """Return (doc_ids, vocab, idf, tables). tables maps model -> representation -> object."""
    doc_ids = tuple(token_lists)
    vocab = vocabulary(token_lists)
    c = counts(token_lists, vocab)
    idf = IDF(c)
    tf = TF(c)
    tables = {
        "F": _three(F(c)),
        "TF": _three(tf),
        "IDF": _three(IDF_matrix(c, idf)),
        "TFIDF": _three(TFIDF(tf, idf)),
    }
    return doc_ids, vocab, idf, tables


def _three(m: Matrix) -> dict[str, object]:
    return {"docs_terms": docs_terms(m), "terms_docs": terms_docs(m), "inverted": inverted(m)}
