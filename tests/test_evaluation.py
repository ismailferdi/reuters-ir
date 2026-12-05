from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from app.evaluation import (
    average_precision,
    evaluate_ranking,
    evaluate_run,
    interpolated_precision,
    ndcg_at,
    precision_at,
    r_precision,
    reciprocal_rank,
    recall_at,
)


def _ranked(pattern: str) -> tuple[list[str], set[str]]:
    symbols = pattern.split()
    ranked = [f"doc{index}" for index in range(len(symbols))]
    relevant = {
        f"doc{index}" for index, symbol in enumerate(symbols) if symbol == "R"
    }
    return ranked, relevant


def test_td3_system_1():
    ranked, relevant = _ranked("R N N R N N N N R R")
    assert average_precision(ranked, relevant) == pytest.approx(0.5583, abs=1e-4)
    assert r_precision(ranked, relevant) == pytest.approx(0.50, abs=1e-4)


def test_td3_system_2():
    ranked, relevant = _ranked("N R N N R R R N N N")
    assert average_precision(ranked, relevant) == pytest.approx(0.4929, abs=1e-4)
    assert r_precision(ranked, relevant) == pytest.approx(0.25, abs=1e-4)


def test_cutoff_and_rank_measures():
    ranked = ["a", "b", "c", "d", "e"]
    relevant = {"b", "e"}
    assert precision_at(ranked, relevant, 1) == 0.0
    assert precision_at(ranked, relevant, 2) == 0.5
    assert recall_at(ranked, relevant, 2) == 0.5
    assert reciprocal_rank(ranked, relevant) == 0.5
    expected_ndcg = (
        1 / math.log2(3) + 1 / math.log2(6)
    ) / (1 + 1 / math.log2(3))
    assert ndcg_at(ranked, relevant, 10) == pytest.approx(expected_ndcg, abs=1e-6)


def test_interpolation_is_monotone():
    ranked, relevant = _ranked("R N N R N N N N R R")
    curve = interpolated_precision(ranked, relevant)
    assert len(curve) == 11
    assert all(curve[index] >= curve[index + 1] - 1e-12 for index in range(10))
    assert curve[0] == pytest.approx(1.0)


def test_aggregate_run_means():
    rankings = {"q1": ["a", "b"], "q2": ["c", "d"]}
    qrels = {"q1": {"a": 1}, "q2": {"c": 1, "d": 1}}
    result = evaluate_run(rankings, qrels)
    assert result["mean"]["MAP"] == pytest.approx(1.0)
    assert result["mean"]["MRR"] == pytest.approx(1.0)


def _find_trec_eval() -> str | None:
    candidate = os.environ.get("TREC_EVAL") or shutil.which("trec_eval")
    if candidate and Path(candidate).is_file():
        return candidate
    for fallback in ("/tmp/trec_eval", "/usr/local/bin/trec_eval"):
        if Path(fallback).is_file():
            return fallback
    return None


def test_against_external_trec_eval(tmp_path):
    binary = _find_trec_eval()
    if binary is None:
        pytest.skip("trec_eval is not installed; install it to run the agreement check")
    qrels_path = tmp_path / "qrels.txt"
    run_path = tmp_path / "run.trec"
    qrels_path.write_text(
        "q1 0 doc1 1\nq1 0 doc3 1\nq1 0 doc5 1\nq1 0 doc8 1\n", encoding="utf-8"
    )
    ranked = [f"doc{index}" for index in range(1, 11)]
    relevant = {"doc1", "doc3", "doc5", "doc8"}
    run_path.write_text(
        "\n".join(
            f"q1 Q0 {doc_id} {rank} {100 - rank} ours" for rank, doc_id in enumerate(ranked, 1)
        ) + "\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [binary, "-m", "map", "-m", "P.10", "-m", "Rprec", "-m", "recip_rank", "-m", "ndcg_cut.10",
         str(qrels_path), str(run_path)],
        capture_output=True, text=True, check=True,
    )
    reference = {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            reference[parts[0]] = float(parts[2])

    ours = evaluate_ranking(ranked, relevant)
    assert ours["AP"] == pytest.approx(reference["map"], abs=1e-4)
    assert ours["P@10"] == pytest.approx(reference["P_10"], abs=1e-4)
    assert ours["R-precision"] == pytest.approx(reference["Rprec"], abs=1e-4)
    assert ours["reciprocal_rank"] == pytest.approx(reference["recip_rank"], abs=1e-4)
    assert ours["nDCG@10"] == pytest.approx(reference["ndcg_cut_10"], abs=1e-4)
