"""Postings-based query execution and ranking."""

from __future__ import annotations

import html
import re
import time
from typing import Final, Sequence

from app import nlp
from app.indexing import MODELS, doc_squared_norms
from app.similarity import FUNCTIONS, query_weight, score, squared_norm
from app.storage import LoadedIndex

DEFAULT_TOP_K: Final = 10
MAX_TOP_K: Final = 5000
NO_VOCAB_MESSAGE: Final = "No query term belongs to the vocabulary."
NO_MATCH_MESSAGE: Final = "No documents match the query."
_TOKEN_RE: Final = re.compile(r"[A-Za-z0-9]+")


class QueryTooLarge(ValueError):
    """Raised when the configured refuse policy rejects a long query."""


def _numeric_newid(doc_id: str) -> tuple[int, int | str]:
    try:
        return (0, int(doc_id))
    except (TypeError, ValueError):
        return (1, str(doc_id))


def _distinct(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def snippet_for(text: str, query_terms: Sequence[str], limit: int = 280) -> dict[str, str]:
    """Return a plain snippet and an HTML snippet with query stems highlighted."""
    cleaned = nlp.tag_clean(text or "")
    matches = list(_TOKEN_RE.finditer(cleaned))
    wanted = set(query_terms)

    def processed(token: str) -> str:
        normalized = nlp.normalize(token)
        if not normalized:
            return ""
        tokens = nlp.remove_stopwords(normalized).split()
        return nlp.stem(" ".join(tokens)).strip() if tokens else ""

    chosen = None
    for index, match in enumerate(matches):
        if processed(match.group(0)) in wanted:
            chosen = index
            break

    if chosen is None:
        start = 0
    else:
        start = max(0, matches[chosen].start() - 80)
    end = min(len(cleaned), start + limit)
    window = cleaned[start:end]

    plain = " ".join(window.split())
    pieces: list[str] = []
    cursor = 0
    for match in _TOKEN_RE.finditer(window):
        pieces.append(html.escape(window[cursor:match.start()]))
        token = match.group(0)
        escaped = html.escape(token)
        if processed(token) in wanted:
            pieces.append(f"<mark>{escaped}</mark>")
        else:
            pieces.append(escaped)
        cursor = match.end()
    pieces.append(html.escape(window[cursor:]))
    return {"plain": plain, "html": "".join(pieces)}


class Searcher:
    def __init__(self, index: LoadedIndex):
        self.index = index
        self.doc_ids = tuple(index.doc_ids)
        self.vocab = tuple(index.vocab)
        self.idf = tuple(index.idf)
        self.tables = index.tables
        self.docs = index.docs
        self.steps = tuple(
            index.manifest.get("preprocessing", {}).get("steps", nlp.PIPELINE_STEPS)
        )
        if self.steps != nlp.PIPELINE_STEPS:
            raise ValueError("The index was built with an incompatible preprocessing pipeline")
        self.term_ids = {term: number for number, term in enumerate(self.vocab)}
        self.doc_positions = {doc_id: number for number, doc_id in enumerate(self.doc_ids)}
        self.norms = {
            model: doc_squared_norms(index.tables[model]["docs_terms"])
            for model in MODELS
        }
        self.newid_order = {
            doc_id: _numeric_newid(doc_id) for doc_id in self.doc_ids
        }

    def preprocess_query(
        self,
        query: str,
        max_query_terms: int | None = None,
        on_exceed: str = "truncate",
    ) -> dict:
        tokens = nlp.run_pipeline(query, self.steps)
        all_terms = _distinct(tokens)
        truncated = False
        dropped: list[str] = []
        selected = all_terms
        if max_query_terms is not None and len(all_terms) > max_query_terms:
            if on_exceed == "refuse":
                raise QueryTooLarge(
                    f"Query has {len(all_terms)} distinct terms; the maximum is "
                    f"{max_query_terms}. Shorten the query or change the search setting."
                )
            selected = all_terms[:max_query_terms]
            dropped = all_terms[max_query_terms:]
            truncated = True

        counts: dict[str, int] = {}
        unknown: list[str] = []
        for term in selected:
            if term in self.term_ids:
                counts[term] = counts.get(term, 0) + 1
            else:
                unknown.append(term)
        return {
            "tokens": tokens,
            "all_terms": all_terms,
            "selected_terms": selected,
            "query_terms": list(counts),
            "counts": counts,
            "unknown_tokens": unknown,
            "truncated": truncated,
            "dropped_terms": dropped,
        }

    def _boolean_candidates(self, query_terms: Sequence[str], mode: str) -> list[int]:
        postings = self.tables["BoW"]["inverted"]
        sets = []
        for term in query_terms:
            term_id = self.term_ids[term]
            sets.append({doc_index for doc_index, _ in postings[term_id]})
        if not sets:
            return []
        selected = set.intersection(*sets) if mode == "and" else set.union(*sets)
        return sorted(selected, key=lambda index: self.newid_order[self.doc_ids[index]])

    def search(
        self,
        query: str,
        model: str,
        function: str,
        top_k: int = DEFAULT_TOP_K,
        max_query_terms: int | None = None,
        on_exceed: str = "truncate",
        relevant_class: str | None = None,
        include_snippets: bool = True,
    ) -> dict:
        started = time.perf_counter()
        if model not in MODELS:
            raise ValueError("Invalid model.")
        if function not in FUNCTIONS:
            raise ValueError("Invalid matching function.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"Number of results must be between 1 and {MAX_TOP_K}.")
        if on_exceed not in ("refuse", "truncate"):
            raise ValueError("Query-size policy must be 'refuse' or 'truncate'.")

        processed = self.preprocess_query(query, max_query_terms, on_exceed)
        common = {
            "model": "BoW" if function in ("and", "or") else model,
            "function": function,
            "query_tokens": processed["tokens"],
            "query_terms": processed["query_terms"],
            "processed_terms": processed["selected_terms"],
            "unknown_tokens": processed["unknown_tokens"],
            "truncated": processed["truncated"],
            "dropped_terms": processed["dropped_terms"],
            "top_k": top_k,
            "ranked": function not in ("and", "or"),
        }

        query_terms = processed["query_terms"]
        counts: dict[str, int] = processed["counts"]
        if not counts:
            common.update(
                total_matches=0,
                results=[],
                message=NO_VOCAB_MESSAGE,
                response_time_ms=round((time.perf_counter() - started) * 1000, 3),
            )
            return common

        if function in ("and", "or"):
            candidates = self._boolean_candidates(query_terms, function)
            ranked = [(doc_index, 1.0) for doc_index in candidates]
            common["message"] = None if ranked else NO_MATCH_MESSAGE
        else:
            maximum = max(counts.values())
            query_weights = {
                term: query_weight(
                    counts[term],
                    maximum,
                    model,
                    self.idf[self.term_ids[term]],
                )
                for term in query_terms
            }
            query_sq = squared_norm(query_weights)
            dots: dict[int, float] = {}
            postings = self.tables[model]["inverted"]
            for term, query_weight_value in query_weights.items():
                term_id = self.term_ids[term]
                if query_weight_value <= 0.0:
                    continue
                for doc_index, doc_weight in postings[term_id]:
                    dots[doc_index] = dots.get(doc_index, 0.0) + doc_weight * query_weight_value

            scored: list[tuple[int, float]] = []
            norms = self.norms[model]
            for doc_index, dot in dots.items():
                value = score(function, dot, norms[doc_index], query_sq)
                # A Euclidean distance of zero is a perfect match, not a
                # missing match. Similarities equal to zero are not returned.
                if value > 0.0 or (function == "euclidean" and dot > 0.0):
                    scored.append((doc_index, value))
            ranked = scored
            common["message"] = None if ranked else NO_MATCH_MESSAGE

        if not ranked:
            common.update(
                total_matches=0,
                results=[],
                response_time_ms=round((time.perf_counter() - started) * 1000, 3),
            )
            return common

        if function in ("and", "or"):
            ranked.sort(key=lambda item: self.newid_order[self.doc_ids[item[0]]])
        elif function == "euclidean":
            ranked.sort(key=lambda item: (item[1], self.newid_order[self.doc_ids[item[0]]]))
        else:
            ranked.sort(key=lambda item: (-item[1], self.newid_order[self.doc_ids[item[0]]]))

        total_matches = len(ranked)
        selected = ranked[:top_k]
        results = []
        for rank, (doc_index, value) in enumerate(selected, 1):
            doc_id = self.doc_ids[doc_index]
            metadata = self.docs.get(doc_id, {})
            classes = list(metadata.get("classes", []))
            relevant = bool(relevant_class and relevant_class in classes)
            item = {
                "rank": rank,
                "doc_id": doc_id,
                "newid": doc_id,
                "title": metadata.get("title", ""),
                "score": round(float(value), 6),
                "classes": classes,
                "relevant": relevant,
                "ranked": function not in ("and", "or"),
            }
            if include_snippets:
                snippet = snippet_for(metadata.get("snippet") or metadata.get("text", ""), query_terms)
                item["snippet"] = snippet["plain"]
                item["snippet_html"] = snippet["html"]
            results.append(item)

        if relevant_class:
            relevant_in_top = sum(1 for item in results if item["relevant"])
            common["test_class"] = relevant_class
            common["p_at_k"] = round(relevant_in_top / top_k, 4)
            common["relevant_in_top_k"] = relevant_in_top

        common.update(
            total_matches=total_matches,
            results=results,
            message=None,
            response_time_ms=round((time.perf_counter() - started) * 1000, 3),
        )
        return common
