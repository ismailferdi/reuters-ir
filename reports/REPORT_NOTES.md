# Reuters IR — Phase 1/2 Completion Report

Source revision: `acf82140fa1e05b38525e3d00e476ed7240d8520`.

All numbers below were produced by the checked-in code and corpus; the raw
evidence is in `reports/evaluation_results.json`, `reports/runs/`, the CSV/MD
summaries, and the PNG figures.

---

## 1. What changed, by specification section

### 1.1 Working corpus (§2.1)

- Parsed `<TOPICS>`, `<TITLE>`, `<TEXT>`/`<BODY>` and `LEWISSPLIT` from all 22
  SGM files: 21,578 unique NEWIDs, 11,367 with TOPICS.
- Selected ten classes and took the first 110 NEWIDs per class (numeric order),
  then their union: **1,023 unique documents**, every class present in at least
  110 documents. Multi-label documents keep all labels.
- Wrote `data/corpus/classes.json` with each indexed NEWID's classes and
  `lewissplit`, plus class counts.
- Wrote `data/queries/qrels.txt` (1,154 binary judgments).

Class frequencies: `acq 122, coffee 110, crude 124, earn 113, gold 110,
grain 121, interest 110, money-fx 117, ship 111, trade 116`. Splits:
1,004 TRAIN, 14 TEST, 5 NOT-USED. Average labels per document: 1.52.

### 1.2 Admin module (§2.2)

- Removed NLTK and WordNet entirely. The fixed pipeline is Tag cleaning →
  Normalization → Stopword removal → Porter stemming, in
  `app/nlp.py` + `app/porter.py`.
- Stopwords are in `data/resources/stopwords_en.txt`; `as`, `its`, and `is` are
  removed.
- Index generation is pure Python (`app/indexing.py`): BoW, F, TF, TF-IDF ×
  three representations (`docs_terms`, `terms_docs`, `inverted`) = 12 tables.
- IDF is unsmoothed `log2(N/df)`; TF divides by each document's maximum term
  frequency.
- Storage format is version 3, named JSON indexes under `data/indexes/<name>/`,
  with staging/swap and shape validation (`app/storage.py`).
- Added the admin "Paramètres de recherche" tab, backed by
  `data/config/search_settings.json`: index, model, matching function, maximum
  distinct query terms, refuse/truncate policy, K. The search API reads the same
  file.

### 1.3 Matching functions (§2.3)

Implemented from scratch in `app/similarity.py` and `app/search.py`:

- Boolean AND and OR on BoW presence; unranked, ascending NEWID.
- Dot product, cosine, Dice, Jaccard (descending), Euclidean distance
  (ascending).
- Scoring visits only the postings of recognized query terms. Document
  squared norms are precomputed; query squared norm is computed once.
- Results with no shared term are never candidates. Ties use ascending NEWID.
- Query size is checked on distinct terms *after preprocessing* before scoring:
  `refuse` returns HTTP 400, `truncate` keeps the first N and reports the
  dropped terms.
- Unknown query terms are ignored and reported.

### 1.4 Users, roles, search UI (§2.4)

- Guest: `/search` and `/api/search` are public; guests receive the top K.
- Registration: `/register` + `POST /api/auth/register`, role `user`, salted
  scrypt hashes, rate limiting retained.
- Authenticated: relevance colouring (`#D4EDDA`), test-query relevance from
  classes with P@K, free-query relevance checkboxes persisted to history,
  save search, "Mes recherches", delete, CSV/JSON downloads with logging,
  history and profile.
- Admin: admin page and all admin APIs.

### 1.5 Evaluation (§2.5)

- Frozen `data/queries/queries.json` **before** running experiments:
  ten Q-nom classes + ten Q-desc descriptions.
- Implemented P/R/F@10 and @20, P/R at each relevant document, 11-point
  interpolated precision, AP, P@5/10/20, R-precision, reciprocal rank, and
  binary-gain nDCG@10 in `app/evaluation.py`.
- TREC runs for 13 configurations × 2 query forms = 26 files, with full
  non-zero rankings: `reports/runs/*.trec`.
- Four PNG figure groups, CSV/Markdown summary, Q-nom/Q-desc comparison, full
  per-query JSON.
- Boolean configurations are reported with set measures only; their rank-only
  summary columns are N/A.
- Agreement with external `trec_eval` for TF-IDF cosine/Q-desc.

### 1.6 Tests (§2.6)

Added NLP, indexing, matching, storage, evaluation, TREC agreement, registration,
guest search, account, settings and page tests. The suite is **43 passed**.

---

## 2. Decisions where the brief was open

### 2.1 Ten classes

Final classes: **earn, acq, money-fx, crude, grain, trade, interest, ship,
coffee, gold**.

`wheat` and `corn` were replaced by `coffee` and `gold`. Wheat/corn nearly
always co-occur with `grain` (in the full collection they add little label
diversity), while coffee (145 docs) and gold (135 docs) are distinct topics with
enough examples. The union remains over 1,000 documents.

### 2.2 Ten Q-desc descriptions (frozen 2026-12-05)

| Class | Description |
|---|---|
| `earn` | corporate earnings profit quarterly results |
| `acq` | acquisition merger takeover stake |
| `money-fx` | dollar foreign exchange currency intervention |
| `crude` | crude oil prices output opec |
| `grain` | grain wheat corn harvest exports |
| `trade` | trade deficit imports exports tariffs |
| `interest` | interest rates central bank |
| `ship` | shipping freighter vessel port tanker |
| `coffee` | coffee crop prices exports brazil |
| `gold` | gold prices bullion market |

These are 3–5 words each, within the 3–8 word constraint, and were written before
any experiment. They are stored in `data/queries/queries.json`; the evaluator
validates the class order.

### 2.3 Stopword source

`data/resources/stopwords_en.txt` starts with an origin comment: the classic
SMART English stopword list (Gerard Salton, 1971), in the commonly reproduced
public-domain form used in IR courses, manually extended with Reuters function
words. It is plain text, has 496 entries, and requires no NLTK download.

### 2.4 Euclidean handling

The brief says both "rank Euclidean ascending" and "results with score 0 are
not returned." These conflict for an identical document/query vector: distance
0 is a perfect match. The implementation:

- visits only documents that share at least one query term;
- retains a visited Euclidean candidate even when its distance is exactly 0;
- excludes zero scores for dot/cosine/Dice/Jaccard.

This preserves the retrieval meaning of Euclidean distance. No other function
returns zero-score documents.

### 2.5 Other choices

- The ten Q-nom queries are derived by running the class name through the same
  pipeline. `acq` therefore becomes an OOV term; `money-fx` tokenizes to `money`
  and `fx`, and `fx` is OOV. This is reported rather than special-cased.
- Guest and authenticated users both display the configured K. Guests get the
  same top K but no history/save/download.
- Every authenticated search is recorded in history automatically; "Save"
  promotes an entry to a saved search. This makes relevance/download logging
  consistent and satisfies the required `saved` field.
- Boolean configurations are run after applying the same preprocessing and
  query-size rule, but they use BoW presence rather than the selected weighting
  model.
- The evaluation dashboard displays generated reports; it does not run the
  experiment in the request thread.

---

## 3. Evaluation results and analysis

### 3.1 Reproduce

```bash
export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/python -m app.build_index
git clone --depth 1 https://github.com/usnistgov/trec_eval.git /tmp/trec_eval-src
make -C /tmp/trec_eval-src
TREC_EVAL=/tmp/trec_eval-src/trec_eval .venv/bin/python -m app.evaluation
.venv/bin/python -m pytest -q
```

Reports: `reports/summary.md`, `reports/qnom_vs_qdesc.md`,
`reports/evaluation_results.json`, `reports/runs/`, four `fig_*.png`.

### 3.2 Best model and matching function

For the recommended TF-IDF family, Q-desc:

| Configuration | MAP | P@10 | R-precision | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| TF-IDF cosine | **0.6565** | 0.9700 | 0.6468 | 0.9500 | 0.9632 |
| TF-IDF Dice | 0.6505 | **0.9800** | 0.6423 | 0.9500 | **0.9685** |
| TF-IDF Jaccard | 0.6505 | **0.9800** | 0.6423 | 0.9500 | **0.9685** |
| TF-IDF dot | 0.6467 | 0.9500 | 0.6520 | 0.9500 | 0.9376 |
| TF-IDF Euclidean | 0.3606 | 0.6400 | 0.4177 | 0.7750 | 0.6349 |

TF-IDF cosine has the highest MAP; Dice/Jaccard have a slightly higher P@10 and
nDCG@10. The best function therefore depends on the headline measure: cosine for
MAP/R-precision, Dice/Jaccard for early precision. The plain frequency models
are clearly lower (`F-cosine` MAP 0.6030; `TF-cosine` 0.6030; `BoW-cosine`
0.5734).

The best individual Q-nom queries are `coffee` (AP 0.9902), `gold` (0.9882),
`trade` (0.6883), and `ship` (0.6341) under TF-IDF cosine. The worst are `acq`
(0.0000), `earn` (0.0722), and `interest` (0.1818). With Q-desc, the strongest
are `ship` (0.8368), `gold` (0.8223), `grain` (0.8003), `crude` (0.7335), and
`trade` (0.7309).

### 3.3 IDF and length normalization

Using cosine/Q-desc:

| Model | MAP | P@10 | nDCG@10 |
|---|---:|---:|---:|
| BoW | 0.5734 | 0.9100 | 0.9104 |
| F | 0.6030 | 0.9500 | 0.9479 |
| TF | 0.6030 | 0.9500 | 0.9479 |
| TF-IDF | **0.6565** | **0.9700** | **0.9632** |

BoW to F/TF gains about 0.03 MAP from using frequency; adding IDF (TF → TF-IDF)
adds another 0.053. IDF therefore helps most: it downweights terms present in
many documents and makes the class-specific vocabulary more influential. F and
TF cosine tie here because cosine normalization cancels the per-query/document
scale for this query set; in the dot-product setting F (0.5256), TF (0.5876),
and TF-IDF (0.6467) separate, showing both normalization and IDF matter.

Length normalization (cosine vs dot) consistently helps:

| Model, Q-desc | Dot MAP | Cosine MAP |
|---|---:|---:|
| BoW | 0.5378 | 0.5734 |
| F | 0.5256 | 0.6030 |
| TF | 0.5876 | 0.6030 |
| TF-IDF | 0.6467 | 0.6565 |

The gain is largest for raw F (0.0774 MAP), because dot product rewards long
documents; cosine divides by the document norm.

### 3.4 Q-nom versus Q-desc

Q-desc improves every similarity-ranked configuration except Euclidean (discussed below). For TF-IDF cosine:

| Measure | Q-nom | Q-desc | Change |
|---|---:|---:|---:|
| MAP | 0.4823 | 0.6565 | +0.1742 |
| P@10 | 0.8100 | 0.9700 | +0.1600 |
| R-precision | 0.5105 | 0.6468 | +0.1363 |
| nDCG@10 | 0.8239 | 0.9632 | +0.1393 |

Q-nom works when the class name is a content word that appears in the news text:
`coffee`, `gold`, `ship`, `trade`, `crude`, `grain` all reach P@10 1.00 under
TF-IDF cosine, with AP 0.99, 0.99, 0.63, 0.69, 0.43, 0.41 respectively. It fails
or is weak for abbreviations/ambiguous words:

- `acq`: the token `acq` is not in the vocabulary, so the query is empty and AP=0.
- `earn`: `earn` is present but is a broad verb; AP=0.0722.
- `interest`: the word is common in finance and non-topic senses; AP=0.1818.
- `money-fx`: preprocessing gives `monei` + `fx`; `fx` is OOV, `monei` is common.
  AP is still 0.4346 because many relevant documents contain "money".

Q-desc also exposes the weakness of Boolean retrieval: requiring all 4–5
description terms (`and`) yields P@10 0.46 and R@20 0.0508; `or` yields P@10
0.32. Unranked Boolean is not competitive for topic-level TREC judgments.
Euclidean also degrades Q-desc (MAP 0.3606 vs 0.4242 Q-nom) because distance is
dominated by vector magnitude and does not behave like a topical similarity.

### 3.5 Overlapping classes

The selected classes are not disjoint. Overlap counts (working corpus):

| Pair | Shared docs |
|---|---:|
| money-fx / interest | 52 |
| crude / ship | 18 |
| grain / ship | 10 |
| money-fx / trade | 8 |
| acq / gold | 7 |
| crude / trade | 6 |
| trade / coffee | 5 |
| grain / coffee | 4 |
| earn / acq, acq / ship | 3 each |

122 documents carry more than one selected class (115 with two, 5 with three,
2 with four). qrels mark each such document relevant to every class it carries.
This inflates cross-class hits for related topics (especially money-fx and
interest) and is a plausible explanation for some of the high P@10 despite
modest MAP. It is not a qrels bug: the Reuters TOPICS are multi-label.

### 3.6 Figures and tables

- `fig_models_pr.png`: 11-point interpolated curves, cosine, four models,
  Q-desc.
- `fig_functions_pr.png`: the five ranked functions on TF-IDF, Q-desc; Boolean
  set models are excluded from P/R curves by design.
- `fig_ap_histogram.png`: AP for each query, four models.
- `fig_precision_at_k.png`: mean P@k, k=1..50, four models.
- `summary.md/csv`: every configuration and both forms, with boolean rows
  showing P/R/F only.
- `qnom_vs_qdesc.md/csv`: MAP/nDCG and P@10 side by side.

### 3.7 trec_eval agreement

Configuration: TF-IDF cosine, Q-desc. Reference: external `trec_eval` (built
from the NIST repository) on `data/queries/qrels.txt` and
`reports/runs/TF-IDF-cosine_desc.trec`.

| Metric | Ours | trec_eval | Absolute difference |
|---|---:|---:|---:|
| MAP | 0.656470 | 0.6565 | 0.0000299 |
| P@10 | 0.970000 | 0.9700 | 0.0000000 |
| R-precision | 0.646751 | 0.6468 | 0.0000487 |
| MRR | 0.950000 | 0.9500 | 0.0000000 |
| nDCG@10 | 0.963208 | 0.9632 | 0.0000079 |

The differences are rounding in `trec_eval`'s four-decimal output. They are all
below 1e-4.

---

## 4. Deviations

| Deviation | Reason |
|---|---|
| Euclidean zero distance retained | Perfect match; only documents sharing a query term are candidates. The brief's zero-score rule conflicts with ascending-distance retrieval. |
| Boolean summary has N/A for MAP/R-precision/MRR/nDCG | The brief limits Boolean evaluation to set measures (P/R/F); rank-only values would be meaningless for NEWID-ordered unranked output. |
| Full 21,578-document index not offered | Working corpus is required; full-collection indexing was optional and would complicate qrels/settings. |
| Evaluation reports regenerated by CLI, not browser | Long experiment; avoids blocking the API and keeps results reproducible. |
| `trec_eval` is an external build prerequisite | `pytrec_eval` failed to compile against Python 3.14; external trec_eval is the reference. If absent, the agreement CSV records unavailability. |
| Test-query dropdown exposes Q-nom only | The brief requires ten test queries; Q-desc is used in the controlled evaluation. A selected test class still defines relevance if the query text is edited. |
| History capped at 500 entries | Bounds the per-user JSON file; course workload does not need longer retention. |
| CSRF relies on SameSite=Strict/JSON, no token | Existing security model; token ceremony is not a Phase-2 requirement. |
| Index uses JSON, not binary matrices | Constraint forbids NumPy/SciPy in index/scoring; 13 MB is acceptable for 1,023 docs. |
| Stopword list is a static SMART-derived list, not interactively editable | Fixed pipeline and reproducible index; the brief only requires file-backed stopwords. |

---

## 5. Main difficulties and resolutions

1. **Matching the specified mini-corpus numbers without NLTK.** The expected
   numbers depend on exact tokenization, stopword removal, unstemmed `rose`,
   and the corpus df for `output` (d1 and d2). I implemented Porter 1980
   manually, removed `as`/`its`, and checked every expected cosine/dot/Dice/
   Jaccard/Euclidean value at 1e-4. In particular, treating `output` as df=2
   gives the expected d1 TF-IDF norm and cosine 0.5101.

2. **Replacing CSR/NumPy while keeping the 12 representations.** The index now
   stores three explicit posting views per model. Scoring walks only query-term
   postings and precomputes document squared norms. This made the validation
   values and all matching functions straightforward to test.

3. **Query-size and Boolean semantics.** Distinct terms are counted after
   preprocessing but before vocabulary filtering; `truncate` keeps first
   occurrences; Boolean results are unranked NEWID order. Tests cover refusal,
   truncation, unknown terms, ties and Boolean ordering.

4. **Q-nom corpus realities.** `acq` is absent from the vocabulary and
   `money-fx` is split by the tokenizer. Rather than special-casing query text,
   the system reports OOV terms and the report documents the consequence. This
   is exactly the Q-nom/Q-desc question the assignment asks about.

5. **Evaluation reproducibility.** Q-desc was frozen before experiments.
   TREC runs use the full ranking, independent of displayed K. Boolean rows are
   set-only. The 11-point curves use per-query PR points and the mean curve.
   `trec_eval` verified MAP/P@10/R-precision/MRR/nDCG within 1e-4.

6. **`pytrec_eval` would not build on Python 3.14.** I compiled the NIST
   `trec_eval` C program instead, wired it through `TREC_EVAL`, and generated
   the agreement table. `pytrec_eval` remains an optional fallback.

7. **Settings/test isolation.** The first implementation bound
   `SETTINGS_PATH` as a default argument, so monkeypatching it in tests did not
   take effect. The bug leaked a test K=2 into the real config. I changed
   `load_settings`/`save_settings` to resolve the module path at call time,
   restored the default config, and re-ran all tests.

8. **Guest/authenticated UI split.** The old `/search` page required a session
   and only supported three functions. The new page renders public options for
   guests, hides account actions, and shows checkboxes only for authenticated
   users. Reopening a saved search is a GET of the stored entry; it never calls
   the search API.

---

## 6. Verification summary

- `pytest -q`: **43 passed**.
- `grep -r "nltk\|numpy\|scipy" app/`: no matches.
- Index: version 3, 1,023 docs, 6,927 terms, all 12 tables, `classes.json`
  matches `docs.json` exactly.
- Browser smoke test: admin login, table rendering, settings save, evaluation
  dashboard, test-query search with green rows/P@K, profile.
- TREC agreement: all five metrics within 1e-4 of `trec_eval`.
- Reports: 26 run files, four figures, summary/Q-nom tables, agreement CSV,
  full JSON.

### Remaining limitations

See `PROJECT_EXPLAINED.md` §1.1 and §19. The main operational limitations are
single-worker in-process state, manual report regeneration, external `trec_eval`,
JSON history capped at 500 entries, no optional fuzzy/p-norm/LSI bonus, and
SameSite/JSON CSRF rather than a token. None blocks the mandatory Phase-1/2
acceptance criteria.
