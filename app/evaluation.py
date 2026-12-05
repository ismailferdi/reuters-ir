"""Evaluation measures and the reproducible Phase-2 experiment runner.

Every measure below is implemented from scratch.  ``pytrec_eval`` is imported
only by the optional agreement check; it is never used to produce results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Final, Sequence

from app import corpus, storage
from app.indexing import MODELS
from app.search import Searcher

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
REPORTS: Final[Path] = ROOT / "reports"
RUNS: Final[Path] = REPORTS / "runs"
QRELS: Final[Path] = ROOT / "data" / "queries" / "qrels.txt"

CONFIGURATIONS: Final[tuple[dict, ...]] = tuple(
    [
        {"id": f"{model}-{function}", "model": model, "function": function}
        for model in MODELS
        for function in ("cosine", "dot")
    ]
    + [
        {"id": f"TF-IDF-{function}", "model": "TF-IDF", "function": function}
        for function in ("and", "or", "dice", "jaccard", "euclidean")
    ]
)
FORMS: Final = ("nom", "desc")


def relevant_set(qrels: dict[str, dict[str, int]], qid: str) -> set[str]:
    return {doc_id for doc_id, grade in qrels.get(qid, {}).items() if grade > 0}


def precision_at(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / k


def recall_at(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / len(relevant)


def f1(precision: float, recall: float) -> float:
    return (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0


def precision_recall_points(ranked: Sequence[str], relevant: set[str]) -> list[dict]:
    if not relevant:
        return []
    points = []
    hits = 0
    for position, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            hits += 1
            points.append({
                "rank": position,
                "doc_id": doc_id,
                "precision": hits / position,
                "recall": hits / len(relevant),
            })
    return points


def interpolated_precision(
    ranked: Sequence[str], relevant: set[str], levels: int = 11
) -> list[float]:
    points = precision_recall_points(ranked, relevant)
    result = []
    for step in range(levels):
        level = step / (levels - 1)
        candidates = [point["precision"] for point in points if point["recall"] + 1e-12 >= level]
        result.append(max(candidates) if candidates else 0.0)
    return result


def average_precision(ranked: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for position, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            hits += 1
            total += hits / position
    return total / len(relevant)


def r_precision(ranked: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    return precision_at(ranked, relevant, len(relevant))


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for position, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = 0.0
    for position, doc_id in enumerate(ranked[:k], 1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(position + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def evaluate_ranking(ranked: Sequence[str], relevant: set[str]) -> dict:
    p10 = precision_at(ranked, relevant, 10)
    r10 = recall_at(ranked, relevant, 10)
    p20 = precision_at(ranked, relevant, 20)
    r20 = recall_at(ranked, relevant, 20)
    return {
        "P@10": p10,
        "R@10": r10,
        "F@10": f1(p10, r10),
        "P@20": p20,
        "R@20": r20,
        "F@20": f1(p20, r20),
        "P@5": precision_at(ranked, relevant, 5),
        "R-precision": r_precision(ranked, relevant),
        "AP": average_precision(ranked, relevant),
        "reciprocal_rank": reciprocal_rank(ranked, relevant),
        "nDCG@10": ndcg_at(ranked, relevant, 10),
        "interpolated_precision": interpolated_precision(ranked, relevant),
        "precision_recall_points": precision_recall_points(ranked, relevant),
    }


def evaluate_run(
    rankings: dict[str, Sequence[str]],
    qrels: dict[str, dict[str, int]],
) -> dict:
    """Return per-query metrics plus the mean metrics over the query set."""
    per_query = {}
    for qid in qrels:
        ranked = list(rankings.get(qid, []))
        metrics = evaluate_ranking(ranked, relevant_set(qrels, qid))
        per_query[qid] = metrics

    mean_keys = ("P@10", "R@10", "F@10", "P@20", "R@20", "F@20", "P@5", "R-precision", "AP", "reciprocal_rank", "nDCG@10")
    means = {
        key: (sum(metrics[key] for metrics in per_query.values()) / len(per_query))
        if per_query else 0.0
        for key in mean_keys
    }
    means["MAP"] = means["AP"]
    means["MRR"] = means["reciprocal_rank"]
    means["mean_interpolated_precision"] = [
        sum(metrics["interpolated_precision"][index] for metrics in per_query.values()) / len(per_query)
        if per_query else 0.0
        for index in range(11)
    ]
    return {"queries": per_query, "mean": means}


def write_qrels_from_docs(docs: dict[str, dict], path: Path = QRELS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for qid in corpus.WORKING_CLASSES:
        for doc_id in sorted(docs, key=_numeric):
            if qid in docs[doc_id].get("classes", []):
                lines.append(f"{qid} 0 {doc_id} 1")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_qrels(path: Path = QRELS) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        qid, _, doc_id, grade = line.split()
        qrels.setdefault(qid, {})[doc_id] = int(grade)
    return qrels


def _numeric(doc_id: str) -> tuple[int, int | str]:
    try:
        return (0, int(doc_id))
    except ValueError:
        return (1, doc_id)


def _config_filename(config: dict, form: str) -> str:
    return f"{config['id']}_{form}.trec"


def _write_run(path: Path, rankings: dict[str, list[tuple[str, float]]], runtag: str) -> None:
    lines = []
    for qid in corpus.WORKING_CLASSES:
        for rank, (doc_id, score_value) in enumerate(rankings.get(qid, []), 1):
            lines.append(f"{qid} Q0 {doc_id} {rank} {score_value:.10g} {runtag}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _run_configuration(searcher: Searcher, config: dict, queries: list[dict]) -> dict:
    rankings: dict[str, list[tuple[str, float]]] = {}
    for item in queries:
        result = searcher.search(
            item["description"] if config["_form"] == "desc" else item["class"],
            config["model"],
            config["function"],
            top_k=len(searcher.doc_ids),
            max_query_terms=100,
            on_exceed="truncate",
            include_snippets=False,
        )
        rankings[item["class"]] = [
            (entry["doc_id"], float(entry["score"])) for entry in result["results"]
        ]
    return rankings


def _write_csv(path: Path, rows: list[dict], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _write_markdown(path: Path, rows: list[dict], columns: Sequence[str]) -> None:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_figures(
    reports: Path,
    result_payload: dict,
    qrels: dict[str, dict[str, int]],
    queries: list[dict],
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("matplotlib is required to draw evaluation figures") from exc

    # The report charts use the application's Soft Lavender palette only. Two
    # high-contrast tones plus line styles and hatches distinguish four or five
    # series without introducing colours outside the interface palette.
    paper = "#F2E9E4"
    ink = "#22223B"
    accent = "#4A4E69"
    mid = "#9A8C98"
    model_styles = {
        "BoW": (ink, "-", "o"),
        "F": (ink, "--", "s"),
        "TF": (accent, "-", "^"),
        "TF-IDF": (accent, "--", "D"),
    }

    def style_axis(axis) -> None:
        axis.set_facecolor(paper)
        axis.set_axisbelow(True)
        axis.grid(color=mid, alpha=0.35, linewidth=0.6)
        axis.tick_params(colors=ink, labelsize=8)
        axis.xaxis.label.set_color(ink)
        axis.yaxis.label.set_color(ink)
        axis.title.set_color(ink)
        for spine in axis.spines.values():
            spine.set_color(mid)

    def save(fig, path: Path) -> None:
        fig.patch.set_facecolor(paper)
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=paper)
        plt.close(fig)

    qids = [item["class"] for item in queries]
    labels = [f"{index + 1}. {qid}" for index, qid in enumerate(qids)]
    recall_levels = [index / 10 for index in range(11)]

    # 1. 11-point curves, cosine, four models, Q-desc.
    fig, axis = plt.subplots(figsize=(7.2, 4.6), facecolor=paper)
    for model, (color, line, marker) in model_styles.items():
        key = f"{model}-cosine|desc"
        curve = result_payload["configurations"][key]["mean"]["mean_interpolated_precision"]
        axis.plot(recall_levels, curve, color=color, linestyle=line, marker=marker,
                  markersize=3, linewidth=1.7, label=model)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Interpolated precision")
    axis.set_title("11-point precision/recall — cosine by model (Q-desc)", fontsize=11)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    style_axis(axis)
    legend = axis.legend(frameon=True, fontsize=8, facecolor=paper, edgecolor=mid)
    for text in legend.get_texts():
        text.set_color(ink)
    save(fig, reports / "fig_models_pr.png")

    # 2. Function curves on TF-IDF, Q-desc. Boolean AND/OR are set models and
    # are reported with P/R/F only, not with interpolated precision curves.
    fig, axis = plt.subplots(figsize=(7.2, 4.6), facecolor=paper)
    function_styles = {
        "dot": (ink, "-", "o"),
        "cosine": (accent, "-", "s"),
        "dice": (ink, "--", "^"),
        "jaccard": (accent, "--", "D"),
        "euclidean": (ink, ":", "v"),
    }
    for function, (color, line, marker) in function_styles.items():
        key = f"TF-IDF-{function}|desc"
        curve = result_payload["configurations"][key]["mean"]["mean_interpolated_precision"]
        axis.plot(recall_levels, curve, color=color, linestyle=line, marker=marker,
                  markersize=3, linewidth=1.6, label=function)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Interpolated precision")
    axis.set_title("11-point precision/recall — matching functions on TF-IDF (Q-desc)", fontsize=11)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    style_axis(axis)
    legend = axis.legend(ncol=2, frameon=True, fontsize=8, facecolor=paper, edgecolor=mid)
    for text in legend.get_texts():
        text.set_color(ink)
    save(fig, reports / "fig_functions_pr.png")

    # 3. AP per query for the four models (cosine, Q-desc). Hatches keep the
    # bars distinguishable while staying inside the palette.
    fig, axis = plt.subplots(figsize=(10.0, 4.8), facecolor=paper)
    width = 0.19
    positions = list(range(len(qids)))
    bar_styles = [
        ("BoW", ink, None),
        ("F", ink, "//"),
        ("TF", accent, None),
        ("TF-IDF", accent, "\\\\"),
    ]
    for offset, (model, color, hatch) in enumerate(bar_styles):
        key = f"{model}-cosine|desc"
        values = [result_payload["configurations"][key]["queries"][qid]["AP"] for qid in qids]
        axis.bar([p + (offset - 1.5) * width for p in positions], values, width,
                 color=color, hatch=hatch, edgecolor=paper, linewidth=0.6, label=model)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Average precision")
    axis.set_title("Average precision per query — cosine (Q-desc)", fontsize=11)
    axis.set_ylim(0, 1.02)
    style_axis(axis)
    legend = axis.legend(frameon=True, fontsize=8, facecolor=paper, edgecolor=mid)
    for text in legend.get_texts():
        text.set_color(ink)
    save(fig, reports / "fig_ap_histogram.png")

    # 4. P@k for k=1..50, four models, cosine, Q-desc.
    fig, axis = plt.subplots(figsize=(7.2, 4.6), facecolor=paper)
    for model, (color, line, marker) in model_styles.items():
        key = f"{model}-cosine|desc"
        curve = result_payload["configurations"][key]["mean"]["P_at_k_1_50"]
        axis.plot(range(1, 51), curve, color=color, linestyle=line,
                  linewidth=1.7, label=model)
    axis.set_xlabel("k")
    axis.set_ylabel("Mean P@k")
    axis.set_title("Precision at k — cosine by model (Q-desc)", fontsize=11)
    axis.set_ylim(0, 1.02)
    style_axis(axis)
    legend = axis.legend(frameon=True, fontsize=8, facecolor=paper, edgecolor=mid)
    for text in legend.get_texts():
        text.set_color(ink)
    save(fig, reports / "fig_precision_at_k.png")

def _agreement(reports: Path, result_payload: dict, qrels: dict) -> list[dict]:
    """Compare our metrics with an independent trec_eval/pytrec_eval run."""
    key = "TF-IDF-cosine|desc"
    run_path = reports / "runs" / "TF-IDF-cosine_desc.trec"
    mapping = {
        "MAP": "map",
        "P@10": "P_10",
        "R-precision": "Rprec",
        "MRR": "recip_rank",
        "nDCG@10": "ndcg_cut_10",
    }

    reference: dict[str, float] | None = None
    reference_name = ""
    binary = os.environ.get("TREC_EVAL") or shutil.which("trec_eval")
    if binary:
        command = [
            binary,
            "-m", "map", "-m", "P.10", "-m", "Rprec",
            "-m", "recip_rank", "-m", "ndcg_cut.10",
            str(QRELS), str(run_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode == 0:
            reference = {}
            for line in completed.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0] in mapping.values():
                    reference[parts[0]] = float(parts[2])
            reference_name = "trec_eval"

    if reference is None:
        try:
            import pytrec_eval
        except ImportError:
            pytrec_eval = None
        if pytrec_eval is not None:
            run = _read_trec_run(run_path)
            evaluator = pytrec_eval.RelevanceEvaluator(
                qrels, {"map", "P_10", "Rprec", "recip_rank", "ndcg_cut_10"}
            )
            scored = evaluator.evaluate(run)
            reference = {
                metric: sum(item[metric] for item in scored.values()) / len(scored)
                for metric in mapping.values()
            }
            reference_name = "pytrec_eval"

    if reference is None:
        rows = [{
            "metric": "all", "ours": "", "reference": "",
            "absolute_difference": "trec_eval/pytrec_eval not installed",
        }]
        _write_csv(
            reports / "trec_eval_agreement.csv", rows,
            ["metric", "ours", "reference", "absolute_difference"],
        )
        return rows

    rows = []
    per_query_key = {
        "MAP": "AP",
        "P@10": "P@10",
        "R-precision": "R-precision",
        "MRR": "reciprocal_rank",
        "nDCG@10": "nDCG@10",
    }
    for ours_key, reference_key in mapping.items():
        ours = sum(
            item[per_query_key[ours_key]]
            for item in result_payload["configurations"][key]["queries"].values()
        ) / 10
        theirs = reference[reference_key]
        rows.append({
            "metric": ours_key,
            "ours": ours,
            "reference": theirs,
            "reference_tool": reference_name,
            "absolute_difference": abs(ours - theirs),
        })
    _write_csv(
        reports / "trec_eval_agreement.csv", rows,
        ["metric", "ours", "reference", "reference_tool", "absolute_difference"],
    )
    return rows

def _read_trec_run(path: Path) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        qid, _, doc_id, _, score, _ = line.split()
        run.setdefault(qid, {})[doc_id] = float(score)
    return run


def run_evaluation(
    reports: Path = REPORTS,
    index_dir: Path | None = None,
    index_name: str = storage.DEFAULT_INDEX_NAME,
) -> dict:
    reports = Path(reports)
    runs_dir = reports / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    index = storage.load_index(index_dir=index_dir, index_name=index_name)
    queries = corpus.read_queries()
    write_qrels_from_docs(index.docs)
    qrels = read_qrels()
    searcher = Searcher(index)
    payload = {
        "index": index.manifest.get("name", index_name),
        "document_count": len(index.doc_ids),
        "vocabulary_size": len(index.vocab),
        "queries": queries,
        "configurations": {},
    }

    for config in CONFIGURATIONS:
        for form in FORMS:
            configured = dict(config)
            configured["_form"] = form
            rankings = _run_configuration(searcher, configured, queries)
            runtag = f"{config['id']}-{form}"
            _write_run(runs_dir / _config_filename(config, form), rankings, runtag)
            metrics = evaluate_run(
                {qid: [doc_id for doc_id, _ in ranked] for qid, ranked in rankings.items()},
                qrels,
            )
            per_query = metrics["queries"]
            # P@k curve 1..50 for the summary figures.
            p_at_k = []
            for k in range(1, 51):
                p_at_k.append(
                    sum(
                        precision_at([doc_id for doc_id, _ in rankings[qid]], relevant_set(qrels, qid), k)
                        for qid in qrels
                    ) / len(qrels)
                )
            metrics["mean"]["P_at_k_1_50"] = p_at_k
            payload["configurations"][f"{config['id']}|{form}"] = metrics

    (reports / "evaluation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    rows = []
    for key, metrics in payload["configurations"].items():
        config_id, form = key.split("|")
        mean = metrics["mean"]
        set_only = config_id.endswith(("-and", "-or"))
        rows.append({
            "configuration": config_id,
            "form": form,
            "MAP": "" if set_only else mean["MAP"],
            "P@10": mean["P@10"],
            "R@20": mean["R@20"],
            "F@20": mean["F@20"],
            "R-precision": "" if set_only else mean["R-precision"],
            "MRR": "" if set_only else mean["MRR"],
            "nDCG@10": "" if set_only else mean["nDCG@10"],
        })
    columns = [
        "configuration", "form", "MAP", "P@10", "R@20", "F@20",
        "R-precision", "MRR", "nDCG@10",
    ]
    _write_csv(reports / "summary.csv", rows, columns)
    _write_markdown(reports / "summary.md", rows, columns)

    comparison = []
    for config in CONFIGURATIONS:
        nom = payload["configurations"][f"{config['id']}|nom"]["mean"]
        desc = payload["configurations"][f"{config['id']}|desc"]["mean"]
        set_only = config["function"] in ("and", "or")
        comparison.append({
            "configuration": config["id"],
            "MAP_nom": "" if set_only else nom["MAP"],
            "MAP_desc": "" if set_only else desc["MAP"],
            "delta_MAP": "" if set_only else desc["MAP"] - nom["MAP"],
            "P@10_nom": nom["P@10"],
            "P@10_desc": desc["P@10"],
            "delta_P@10": desc["P@10"] - nom["P@10"],
            "nDCG_nom": "" if set_only else nom["nDCG@10"],
            "nDCG_desc": "" if set_only else desc["nDCG@10"],
            "delta_nDCG": "" if set_only else desc["nDCG@10"] - nom["nDCG@10"],
        })
    comp_columns = [
        "configuration", "MAP_nom", "MAP_desc", "delta_MAP",
        "P@10_nom", "P@10_desc", "delta_P@10",
        "nDCG_nom", "nDCG_desc", "delta_nDCG",
    ]
    _write_csv(reports / "qnom_vs_qdesc.csv", comparison, comp_columns)
    _write_markdown(reports / "qnom_vs_qdesc.md", comparison, comp_columns)

    _plot_figures(reports, payload, qrels, queries)
    payload["agreement"] = _agreement(reports, payload, qrels)
    (reports / "evaluation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Phase-2 TREC evaluation.")
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--index", default=storage.DEFAULT_INDEX_NAME)
    args = parser.parse_args()
    payload = run_evaluation(reports=args.reports, index_name=args.index)
    print(f"Wrote evaluation for {payload['document_count']} documents to {args.reports}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
