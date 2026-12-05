from __future__ import annotations

import math

import pytest

from app import indexing, nlp, storage
from app.search import QueryTooLarge, Searcher
from tests.conftest import MINI_TEXT


def test_pipeline_stages_and_required_stopwords():
    cleaned = nlp.tag_clean("A &amp; B &#12; <BODY>text</BODY>")
    assert "<" not in cleaned and "&amp;" not in cleaned and "&#12;" not in cleaned
    assert nlp.normalize("Oil PRICES 123 #") == "oil prices"
    assert nlp.remove_stopwords("as its is oil") == "oil"
    assert all(word in nlp.STOPWORDS for word in ("as", "its", "is"))
    assert nlp.stem_word("prices") == "price"
    assert nlp.stem_word("rose") == "rose"
    assert nlp.stem_word("steady") == "steadi"
    assert nlp.run_pipeline("OPEC oil prices") == ["opec", "oil", "price"]


def test_mini_corpus_pipeline_matches_spec():
    assert nlp.run_pipeline(MINI_TEXT["1"]) == [
        "oil", "price", "rise", "oil", "price", "rose", "opec", "cut", "output",
    ]
    assert nlp.run_pipeline(MINI_TEXT["2"]) == ["opec", "meet", "oil", "output", "steadi"]
    assert nlp.run_pipeline(MINI_TEXT["3"]) == ["wheat", "price", "fall"]


def test_idf_is_unsmoothed_log2(mini_index):
    values = dict(zip(mini_index.vocab, mini_index.idf, strict=True))
    assert values["oil"] == pytest.approx(math.log2(3 / 2), abs=1e-4)
    assert values["wheat"] == pytest.approx(math.log2(3 / 1), abs=1e-4)


def _scores(searcher: Searcher, model: str, function: str) -> dict[str, float]:
    result = searcher.search("OPEC oil prices", model, function, top_k=10)
    return {item["doc_id"]: item["score"] for item in result["results"]}


@pytest.mark.parametrize(
    "model, function, expected",
    [
        ("BoW", "cosine", {"1": 0.6547, "2": 0.5164, "3": 0.3333}),
        ("F", "cosine", {"1": 0.8006, "2": 0.5164, "3": 0.3333}),
        ("TF", "cosine", {"1": 0.8006, "2": 0.5164, "3": 0.3333}),
        ("TF-IDF", "cosine", {"1": 0.5101, "2": 0.2746, "3": 0.1458}),
        ("BoW", "dot", {"1": 3.0, "2": 2.0, "3": 1.0}),
        ("F", "dot", {"1": 5.0, "2": 2.0, "3": 1.0}),
        ("TF", "dot", {"1": 2.5, "2": 2.0, "3": 1.0}),
        ("TF-IDF", "dot", {"1": 0.8555, "2": 0.6844, "3": 0.3422}),
        ("TF-IDF", "dice", {"1": 0.4543, "2": 0.1934, "3": 0.1070}),
        ("TF-IDF", "jaccard", {"1": 0.2939, "2": 0.1070, "3": 0.0566}),
        ("TF-IDF", "euclidean", {"1": 1.4336, "2": 2.3893, "3": 2.3893}),
    ],
)
def test_validation_scores(searcher, model, function, expected):
    actual = _scores(searcher, model, function)
    for doc_id, value in expected.items():
        assert actual[doc_id] == pytest.approx(value, abs=1e-4)


def test_postings_scores_equal_brute_force(searcher, mini_index):
    from app.similarity import query_weight

    query = {"opec": 1, "oil": 1, "price": 1}
    idf = dict(zip(mini_index.vocab, mini_index.idf, strict=True))
    for model in indexing.MODELS:
        result = searcher.search("OPEC oil prices", model, "dot", top_k=10)
        actual = {item["doc_id"]: item["score"] for item in result["results"]}
        qweights = {
            term: query_weight(count, 1, model, idf[term])
            for term, count in query.items()
        }
        for doc_index, doc_id in enumerate(mini_index.doc_ids):
            row = {mini_index.vocab[t]: w for t, w in mini_index.tables[model]["docs_terms"][doc_index]}
            brute = sum(weight * qweights[term] for term, weight in row.items() if term in qweights)
            assert actual.get(doc_id, 0.0) == pytest.approx(brute, abs=1e-6)


def test_tie_break_is_ascending_newid(searcher):
    result = searcher.search("oil wheat", "F", "dot", top_k=10)
    # d1=2, d2=1 and d3=1: the tie is broken by NEWID, so 2 precedes 3.
    assert [item["doc_id"] for item in result["results"]] == ["1", "2", "3"]


def test_boolean_functions_are_unranked_and_newid_sorted(searcher):
    and_result = searcher.search("OPEC oil prices", "BoW", "and", top_k=10)
    assert and_result["ranked"] is False
    assert [item["doc_id"] for item in and_result["results"]] == ["1"]
    or_result = searcher.search("OPEC oil prices", "BoW", "or", top_k=10)
    assert or_result["ranked"] is False
    assert [item["doc_id"] for item in or_result["results"]] == ["1", "2", "3"]
    assert [item["rank"] for item in or_result["results"]] == [1, 2, 3]


def test_query_size_refusal_and_truncation(searcher):
    with pytest.raises(QueryTooLarge, match="maximum is 2"):
        searcher.search("OPEC oil prices wheat", "BoW", "or", max_query_terms=2, on_exceed="refuse")
    result = searcher.search("OPEC oil prices wheat", "BoW", "or", max_query_terms=2, on_exceed="truncate")
    assert result["truncated"] is True
    assert result["processed_terms"] == ["opec", "oil"]
    assert result["dropped_terms"] == ["price", "wheat"]


def test_unknown_terms_are_ignored_and_reported(searcher):
    result = searcher.search("OPEC zzzz", "BoW", "or", top_k=10)
    assert "zzzz" in result["unknown_tokens"]
    assert result["query_terms"] == ["opec"]
    assert [item["doc_id"] for item in result["results"]] == ["1", "2"]


def test_storage_roundtrip_and_version(tmp_path, mini_index):
    target = tmp_path / "index"
    storage.save_index(
        mini_index.tables,
        mini_index.doc_ids,
        mini_index.vocab,
        mini_index.idf,
        mini_index.docs,
        nlp.PIPELINE_STEPS,
        index_dir=target,
    )
    assert (target / "manifest.json").read_text(encoding="utf-8").find('"version":3') >= 0
    loaded = storage.load_index(index_dir=target)
    assert loaded.vocab == mini_index.vocab
    assert loaded.doc_ids == mini_index.doc_ids
    assert loaded.docs == mini_index.docs
    for model in indexing.MODELS:
        for representation in indexing.REPRESENTATIONS:
            assert loaded.tables[model][representation] == mini_index.tables[model][representation]
