# Evaluation report — Phase 2

This note records the reproducible experiment behind the dashboard. The raw
outputs are in `reports/`: `evaluation_results.json`, `summary.csv`,
`summary.md`, `qnom_vs_qdesc.csv`, `qnom_vs_qdesc.md`,
`trec_eval_agreement.csv`, the 26 TREC runs under `runs/`, and the four PNG
figures.

## Protocol

- Index: `default`, 1,023 documents, 6,927 terms, format v3.
- Working classes / test queries: `earn`, `acq`, `money-fx`, `crude`, `grain`,
  `trade`, `interest`, `ship`, `coffee`, `gold`.
- Relevance: a document is relevant to class `c` iff `c` is in its TOPICS.
  `qrels.txt` was regenerated from `data/indexes/default/docs.json`; relevant
  set sizes are 110–124 documents per query.
- Forms: `Q-nom` is the class name; `Q-desc` is the frozen group description in
  `data/queries/queries.json`.
- Configurations: all four models with cosine and dot product; TF-IDF with
  `and`, `or`, `dot`, `cosine`, `dice`, `jaccard`, and `euclidean`. There are
  26 configuration/form pairs. Boolean runs are evaluated with set measures
  only (P, R, F); full rankings use every positive-scoring document, not the
  displayed K.
- Every measure in the main results table is implemented in `app/evaluation.py`.
  `trec_eval` was used only for the independent agreement check.

Reproduce from the repository root:

```bash
TREC_EVAL=/path/to/trec_eval .venv/bin/python -m app.evaluation
```

The command took a few seconds for this corpus and wrote the files listed
above. The report date shown in the UI is the generated file's timestamp.

## Headline results

Q-desc, selected configurations (means over the ten queries):

| Configuration | MAP | P@10 | R-precision | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| **TF-IDF · cosine** | **0.6565** | 0.9700 | **0.6468** | 0.9500 | 0.9632 |
| TF-IDF · dice | 0.6505 | **0.9800** | 0.6423 | 0.9500 | **0.9685** |
| TF-IDF · jaccard | 0.6505 | **0.9800** | 0.6423 | 0.9500 | **0.9685** |
| TF-IDF · dot | 0.6467 | 0.9500 | 0.6520 | 0.9500 | 0.9376 |
| F / TF · cosine | 0.6030 | 0.9500 | 0.5968 | 0.9500 | 0.9479 |
| BoW · cosine | 0.5734 | 0.9100 | 0.5726 | 0.9333 | 0.9104 |
| TF-IDF · euclidean | 0.3606 | 0.6400 | 0.4177 | 0.7750 | 0.6349 |
| TF-IDF · AND | — | 0.4600 | — | — | — |
| TF-IDF · OR | — | 0.3200 | — | — | — |

TF-IDF + cosine is the best overall ranking configuration by MAP,
R-precision, and MRR. Dice and Jaccard are narrowly better at the top of the
list: P@10 0.98 and nDCG@10 0.9685 versus 0.97 and 0.9632. They share the same
denominator structure and produce identical rankings for binary relevance on
this corpus. The Boolean functions are set operations, not ranked measures, and
perform poorly at P@10; Euclidean distance is also not competitive because
large document norms dominate the distance.

## Which queries

For TF-IDF + cosine Q-desc, per-query AP is strongest for `coffee` (0.8606),
`ship` (0.8368), `gold` (0.8223), `grain` (0.8003), `trade` (0.7309), and
`crude` (0.7335). The weakest are `earn` (0.3745), `money-fx` (0.3861), and
`acq` (0.4614). The class `earn` is dominated by the ambiguous word “earn” in
the corpus and its description still broadens the query; `money-fx` is a
hyphenated label whose natural-language description is more useful; `acq` is
not a word in the news text.

## IDF and length normalisation

At Q-desc cosine, moving from BoW to raw frequency to TF keeps the MAP close
(`0.5734` → `0.6030` → `0.6030`) but raises P@10 from 0.91 to 0.95. Adding
IDF (TF-IDF cosine) raises MAP to 0.6565, R-precision to 0.6468, and nDCG@10
to 0.9632. IDF therefore contributes more than length normalisation on this
corpus. It downweights frequent class-description words such as `trade`,
`price`, and `market` that otherwise match many documents.

Length normalisation matters most for raw frequency. Q-desc MAP for F is
0.5256 with dot product versus 0.6030 with cosine; for BoW it is 0.5378 versus
0.5734. TF-IDF is less sensitive (0.6467 dot versus 0.6565 cosine) because its
weights are already smaller, but cosine still wins. Dot product rewards long
documents; cosine removes that bias. The full comparison is in
`qnom_vs_qdesc.csv` and the per-configuration rows in `summary.csv`.

## Q-nom versus Q-desc

The description form changes results substantially:

- TF-IDF + cosine: MAP 0.4823 (Q-nom) → 0.6565 (Q-desc), Δ +0.1742;
  P@10 0.81 → 0.97; nDCG@10 0.8239 → 0.9632.
- BoW + cosine: MAP 0.4298 → 0.5734.
- F/TF + cosine: MAP 0.4778 → 0.6030.
- Boolean AND/OR: P@10 falls for Q-desc (0.61 → 0.46 for AND; 0.61 → 0.32
  for OR) because the longer descriptions add words that are not mandatory
  class evidence.
- TF-IDF + euclidean is the exception: MAP 0.4242 → 0.3606, because the
  longer description increases the query norm and the distance.

The class-name form is not uniformly bad: `coffee` (AP 0.9902) and `gold`
(0.9882) are strong because the class name is a literal, discriminative word.
`crude` (0.4277), `grain` (0.4056), `ship` (0.6341), and `trade` (0.6883) are
also usable. `acq` produces no recognised term and AP 0. `earn` has AP 0.0722.
`money-fx` is tokenised as `monei` plus an unknown `fx`; it retains AP 0.4346
but loses the explicit “foreign exchange” meaning. Q-desc is the defensible
default for evaluation and for the user's test-query selector.

## Overlapping classes

The working corpus keeps all TOPICS labels on multi-label documents, so the
ten relevance sets overlap (for example crude-oil stories can also be `ship` or
`trade`). The qrels contain 110–124 relevant documents per class, substantially
more than the displayed K; this is why R@20 is low while P@10 is high. Overlap
also explains some strong P@10 values: a top-ranked document may be relevant to
both the test class and a neighbouring class. It does not justify treating
scores across classes as independent labels; the evaluation is per class.

## Agreement with trec_eval

The independent check uses `TF-IDF-cosine|desc` and `trec_eval` 10.0-rc4:

| metric | ours | trec_eval | difference |
|---|---:|---:|---:|
| MAP | 0.656500 | 0.6565 | 2.99e-5 |
| P@10 | 0.970000 | 0.9700 | 0 |
| R-precision | 0.646800 | 0.6468 | 4.87e-5 |
| MRR | 0.950000 | 0.9500 | 0 |
| nDCG@10 | 0.963200 | 0.9632 | 7.87e-6 |

The differences are rounding/reference-precision effects, below 1e-4. The
machine-readable table is `reports/trec_eval_agreement.csv` and is rendered in
the admin Evaluation page. Without an external reference installed, the same
CSV records that fact rather than silently showing an empty agreement.

## Figures

- `fig_models_pr.png`: 11-point interpolated precision/recall, cosine, four
  models, Q-desc.
- `fig_functions_pr.png`: the same curves for five TF-IDF functions.
- `fig_ap_histogram.png`: AP per query and model.
- `fig_precision_at_k.png`: mean P@k for k = 1..50, four models.

The charts use the Soft Lavender palette only: two high-contrast tones plus
line styles and hatches. No green is used in report figures; the only green in
the application is the relevance surface `#D4EDDA`.
