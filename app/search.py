from __future__ import annotations

from typing import Final

import numpy as np

from app import nlp
from app.similarity import (
    boolean_scores,
    cosine_scores,
    doc_norms,
    dot_scores,
    presence,
)
from app.storage import LoadedIndex

MODELS: Final = ("F", "TF", "IDF", "TFIDF")
FUNCTIONS: Final = ("cosine", "dot", "boolean")
BOOLEAN_MODES: Final = ("or", "and")
DEFAULT_TOP_K: Final = 10
MAX_TOP_K: Final = 100

NO_VOCAB_MESSAGE: Final = (
    "Aucun terme de la requête n'appartient au vocabulaire."
)
NO_MATCH_MESSAGE: Final = "Aucun document ne correspond à la requête."


class Searcher:
    def __init__(self, index: LoadedIndex):
        self.index = index
        self.doc_ids = index.doc_ids
        self.vocab = index.vocab
        self.idf = index.idf
        self.tables = index.tables
        self.steps = index.manifest.get("preprocessing", {}).get("steps", [])
        self.term_ids = {term: i for i, term in enumerate(self.vocab)}
        self.norms = {
            model: doc_norms(index.tables[model]["docs_terms"])
            for model in MODELS
        }
        self.presence = presence(index.tables["F"]["docs_terms"])

    def search(
        self,
        query: str,
        model: str,
        function: str,
        top_k: int = DEFAULT_TOP_K,
        boolean_mode: str = "or",
    ) -> dict:
        if model not in MODELS:
            raise ValueError("Modèle invalide.")
        if function not in FUNCTIONS:
            raise ValueError("Fonction de similarité invalide.")
        if boolean_mode not in BOOLEAN_MODES:
            raise ValueError("Mode booléen invalide.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(
                f"Le nombre de résultats doit être compris entre 1 et {MAX_TOP_K}."
            )

        tokens = nlp.run_pipeline(query, self.steps)
        counts: dict[str, int] = {}
        unknown: list[str] = []
        unknown_seen: set[str] = set()

        for token in tokens:
            term_id = self.term_ids.get(token)
            if term_id is None:
                if token not in unknown_seen:
                    unknown_seen.add(token)
                    if len(unknown) < 20:
                        unknown.append(token)
                continue
            counts[token] = counts.get(token, 0) + 1

        query_terms = list(counts)
        common = {
            "model": model,
            "function": function,
            "boolean_mode": boolean_mode if function == "boolean" else None,
            "query_tokens": tokens,
            "query_terms": query_terms,
            "unknown_tokens": unknown,
        }

        if not counts:
            common.update(
                total_matches=0,
                results=[],
                message=NO_VOCAB_MESSAGE,
            )
            return common

        cmax = max(counts.values())
        q_ids = np.fromiter(
            (self.term_ids[term] for term in query_terms),
            dtype=np.int64,
            count=len(query_terms),
        )

        if function == "boolean":
            scores = boolean_scores(self.presence, q_ids, boolean_mode)
        else:
            q = np.zeros(len(self.vocab), dtype=np.float64)
            for term, count in counts.items():
                term_id = self.term_ids[term]
                if model == "F":
                    weight = float(count)
                elif model == "TF":
                    weight = count / cmax
                elif model == "IDF":
                    weight = float(self.idf[term_id])
                else:
                    weight = (count / cmax) * float(self.idf[term_id])
                q[term_id] = weight

            D = self.tables[model]["docs_terms"]
            if function == "cosine":
                scores = cosine_scores(D, q, self.norms[model])
            else:
                scores = dot_scores(D, q)

        q_presence = np.zeros(len(self.vocab), dtype=np.float64)
        q_presence[q_ids] = 1.0
        matched = np.rint(
            np.asarray(self.presence @ q_presence).ravel()
        ).astype(np.int64)

        candidates = np.flatnonzero(scores > 0.0)
        total_matches = int(candidates.size)

        if total_matches == 0:
            common.update(
                total_matches=0,
                results=[],
                message=NO_MATCH_MESSAGE,
            )
            return common

        if total_matches > top_k:
            kth = total_matches - top_k
            cut = np.argpartition(scores[candidates], kth)[kth]
            threshold = scores[candidates[cut]]
            candidates = candidates[scores[candidates] >= threshold]

        order = np.lexsort((
            candidates,
            -matched[candidates],
            -scores[candidates],
        ))
        selected = candidates[order[:top_k]]

        results = [
            {
                "rank": rank,
                "doc_id": self.doc_ids[int(doc_id)],
                "score": round(float(scores[int(doc_id)]), 6),
                "matched": int(matched[int(doc_id)]),
            }
            for rank, doc_id in enumerate(selected.tolist(), 1)
        ]

        common.update(
            total_matches=total_matches,
            results=results,
            message=None,
        )
        return common
