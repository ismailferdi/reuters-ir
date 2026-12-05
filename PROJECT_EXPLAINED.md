# Reuters IR — Feature-by-Feature Code Walkthrough

**Implementation state:** current working tree. This document describes the
completed version-3 index, the pure-Python Phase-1/Phase-2 retrieval code, the
React/Astryx UI served by FastAPI, and the reproducible evaluation artifacts.

This document explains the completed Reuters IR project: the administrator
module, the user search module, the authentication/account features, and the
evaluation module. It deliberately describes symbols rather than line numbers,
because line numbers drift while function names remain stable.

The short operational checklist is [`AGENTS.md`](AGENTS.md); this file is the
long-form explanation. The experiment log and per-query analysis are in
[`reports/REPORT_NOTES.md`](reports/REPORT_NOTES.md).

---

## Table of contents

1. [What the project is](#1-what-the-project-is)
2. [Running the project](#2-running-the-project)
3. [Repository map](#3-repository-map)
4. [Feature 1 — Corpus ingestion and working-corpus selection](#4-feature-1--corpus-ingestion-and-working-corpus-selection)
5. [Feature 2 — Preprocessing](#5-feature-2--preprocessing)
6. [Feature 3 — Index construction](#6-feature-3--index-construction)
7. [Feature 4 — Index persistence](#7-feature-4--index-persistence)
8. [Feature 5 — Similarity functions](#8-feature-5--similarity-functions)
9. [Feature 6 — Search engine](#9-feature-6--search-engine)
10. [Feature 7 — Authentication, users, roles, and sessions](#10-feature-7--authentication-users-roles-and-sessions)
11. [Feature 8 — HTTP API, settings, history, and evaluation dashboard](#11-feature-8--http-api-settings-history-and-evaluation-dashboard)
12. [Feature 9 — Admin UI](#12-feature-9--admin-ui)
13. [Feature 10 — Search and account UIs](#13-feature-10--search-and-account-uis)
14. [Feature 11 — Login and registration UI](#14-feature-11--login-and-registration-ui)
15. [Feature 12 — Tests](#15-feature-12--tests)
16. [Data and index semantics](#16-data-and-index-semantics)
17. [End-to-end workflows and reproduction](#17-end-to-end-workflows-and-reproduction)
18. [Security model](#18-security-model)
19. [Known limitations and gotchas](#19-known-limitations-and-gotchas)
20. [Glossary](#20-glossary)

---

## 1. What the project is

Reuters IR is a self-contained information-retrieval system for the
Reuters-21578 news collection. It is implemented with FastAPI, a React 19 +
Vite + Astryx frontend, and the Python standard library. The retrieval pipeline is written
from scratch: tokenization, normalization, stopword filtering, Porter stemming,
document weighting, postings construction/traversal, seven matching functions,
ranking, every evaluation measure, and interpolation. NLTK, NumPy, and SciPy
are absent from `app/` and from the requirements. Matplotlib is used only to
draw report figures.

### Pages and roles

| Page | URL | Who can use it | Purpose |
|---|---|---|---|
| Login | `/login` | Anyone | Sign in |
| Registration | `/register` | Anyone | Create a standard `user` |
| Admin | `/` | `admin` role | Load corpus, generate index, inspect 12 tables, edit shared search settings |
| Evaluation | `/evaluation` | `admin` role | Summary tables, four figures, Q-nom/Q-desc comparison, trec_eval agreement, exports |
| Search | `/search` | **Guest or authenticated** | Query the configured model/function, see top K, snippets and classes |
| Saved searches | `/saved` | Authenticated | Reopen a saved search without recomputation, delete it |
| Profile | `/profile` | Authenticated | History, downloads, term weights, relevant docs, class interest |
| Health | `/health` | Anyone | Liveness check |
| Reports | `/reports/...` | Anyone | Static PNG/CSV/Markdown/JSON evaluation exports |

A guest has no account and sees the top K results. An authenticated user adds
relevance marking, saved searches, CSV/JSON downloads, history and profile. An
admin has all of that plus the `/` workbench, index/job/table/settings APIs, and
the admin-only `/evaluation` dashboard.

### The four models and twelve tables

The system builds exactly four weighting models:

| Internal key | Display name | Weight `w(t,d)` |
|---|---|---|
| `BoW` | BoW (binary bag of words) | `1` if `t` occurs in `d`, else `0` |
| `F` | Raw frequency | `f(t,d)` |
| `TF` | Max-normalized frequency | `f(t,d) / max_{t'} f(t',d)` |
| `TF-IDF` | TF × IDF | `TF(t,d) × log2(N/df(t))` |

Each model has the three required representations:

| Key | Shape | Contents |
|---|---|---|
| `docs_terms` | documents × terms | one list of `[term_id, weight]` per document |
| `terms_docs` | terms × documents | one list of `[doc_id, weight]` per vocabulary term |
| `inverted` | terms × documents | the postings read by scoring; independently materialised |

That is 4 × 3 = **12 tables**. All are stored as JSON lists; no sparse matrix
library is involved.

### Feature map

| Feature | Primary code | Entry point |
|---|---|---|
| SGM parsing, TOPICS/TITLE/LEWISSPLIT | `app/ingestion.py` | `load_documents()` |
| Class selection, `classes.json`, qrels | `app/corpus.py` | `select_working_corpus()`, `write_classes()`, `write_qrels()` |
| Fixed preprocessing | `app/nlp.py`, `app/porter.py` | `run_pipeline()`, `PorterStemmer` |
| Four models and three representations | `app/indexing.py` | `build_index()` |
| Version-3 JSON persistence | `app/storage.py` | `save_index()`, `load_index()`, `list_indexes()` |
| Weighting and similarity formulae | `app/similarity.py` | `query_weight()`, `score()` |
| Query execution and ranking | `app/search.py` | `Searcher.search()` |
| Passwords, roles, sessions, rate limits | `app/auth.py` | `authenticate()`, `create_session()`, `_cli()` |
| History, saved searches, profile | `app/userdata.py` | `record_search()`, `set_relevance()`, `profile()` |
| Shared search configuration | `app/settings.py` | `load_settings()`, `save_settings()` |
| Measures, TREC runs, figures | `app/evaluation.py` | `evaluate_ranking()`, `run_evaluation()` |
| Index CLI | `app/build_index.py` | `python -m app.build_index` |
| API, middleware, pages, background jobs | `app/main.py` | `app.main:app` |
| Admin/settings UI | `frontend/src/pages/AdminPage.tsx` | `/` |
| Evaluation UI | `frontend/src/pages/EvaluationPage.tsx` | `/evaluation` |
| Search UI | `frontend/src/pages/SearchPage.tsx` | `/search` |
| Profile and saved-search UI | `frontend/src/pages/AccountPage.tsx` | `/profile`, `/saved` |
| Login/registration UI | `frontend/src/pages/AuthPage.tsx` | `/login`, `/register` |
| Shell, navigation, API client | `frontend/src/components/Shell.tsx`, `frontend/src/lib/api.ts` | all SPA routes |

### Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.14 (the checked-in `.venv`) |
| Web | FastAPI + Starlette + Uvicorn |
| Validation | Pydantic v2 |
| Retrieval | Pure Python dictionaries/lists |
| NLP | Local tokenizer and Porter (1980) stemmer; plain-text stopwords |
| Index persistence | `json` (standard library) |
| Reports | Matplotlib (Agg backend) |
| Verification | external `trec_eval` binary (optional `pytrec_eval` fallback) |
| Frontend | React 19 + Vite + Astryx Core 0.7.19 + self-hosted Figtree |
| Frontend styling | Astryx theme + tokens; source `frontend/src/themes/soft-lavender/softLavenderTheme.ts` |
| Tests | pytest + FastAPI `TestClient`, Playwright critical paths, axe-core |

### High-level data flow

```text
data/reuters/source/*.sgm
        │
        │ ingestion.load_documents()       (21,578 unique documents, 11,367 with TOPICS)
        ▼
full corpus + classes + titles + LEWISSPLIT
        │
        │ corpus.select_working_corpus()   (first 110 per class, union)
        ▼
1,023 documents, 10 classes, 6,927 terms
        │
        │ nlp.run_pipeline()               (fixed four stages)
        ▼
token_lists
        │
        │ indexing.build_index()           (BoW/F/TF/TF-IDF × 3 representations)
        ▼
doc_ids, vocab, idf, 12 tables
        │
        │ storage.save_index("default")    (staging swap, JSON v3)
        ▼
data/indexes/default/
        │
        │ storage.load_index() at startup
        ▼
LoadedIndex → Searcher → /api/search → K results + snippets + classes
        │
        ├── authenticated: history/saved search/download/profile
        └── admin: tables/settings/evaluation dashboard
```

### 1.1 Remaining gaps

The required Phase-1 and Phase-2 features are implemented and tested. The
following are the only known gaps; each is intentional or outside the mandated
scope:

| Gap | Reason / effect |
|---|---|
| The evaluation dashboard displays the last generated reports; it cannot launch the experiment from the browser. | Running 26 TREC runs, plotting, and the agreement check is a reproducible CLI operation (`python -m app.evaluation`). Keeping it out of the request thread avoids a long blocking request and keeps report generation deterministic. |
| Reports are not automatically invalidated when a new index is generated. | The index and the report set are separate reproducible artifacts. Re-run the evaluation CLI after an intentional index change; the dashboard then serves the new files. |
| Admin index generation is an in-process background job, not a durable queue. | The project specifies one Uvicorn worker; a durable queue/broker is outside the scope and would add operational complexity. A restart loses the job and requires regeneration. |
| Per-user history/saved searches use one JSON file per user, capped at 500 entries and scanned linearly. | The expected course workload is small, the store is dependency-free, and the required `history`/`profile` structure maps directly to JSON. A database would be the next step for multi-instance deployment. |
| The `trec_eval` agreement check needs an external C binary. | `pytrec_eval` did not build on Python 3.14 in this environment. `trec_eval` is the reference implementation; the CSV explicitly records when no reference tool is installed. The checked-in run used trec_eval 10.0-rc4 and differences are below 1e-4. |
| CSRF protection relies on `SameSite=Strict`, JSON-only POST/PUT bodies, and the same-origin policy; there is no separate CSRF token. | The session cookie is `HttpOnly`, `Secure` by default, and `SameSite=Strict`, which blocks cross-site cookie submission for this app. A token ceremony would be additional defence-in-depth, not a Phase-2 requirement. |
| Password reset/email verification and account self-service are absent. | Accounts are created through registration or the CLI; no email infrastructure is part of the project. |

---

## 2. Running the project

### 2.1 Prerequisites

- Python 3.10+ (the checked-in `.venv` uses 3.14).
- Node.js/npm for the React frontend and Playwright.
- The 22 Reuters SGM files in `data/reuters/source` (tracked).
- A generated version-3 index in `data/indexes/default` (tracked, 1,023 docs).
- `matplotlib` for report generation only.
- Optional: `trec_eval` C binary for the agreement check.

No NLTK data, NumPy, SciPy, or WordNet is required. The SPA must be built with
`cd frontend && npm install && npm run build` before FastAPI can serve the UI.

### 2.2 Fresh setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cd frontend
npm install
npm run build
cd ..
```

`requirements.txt` contains FastAPI, Uvicorn, Pydantic, python-multipart, and
Matplotlib. `requirements-dev.txt` adds pytest and httpx. The frontend install
also supplies Playwright and axe-core; run `npx playwright install chromium` once
if the browser binary is absent.

### 2.3 Required environment variables

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `REUTERS_IR_SECRET` | **Yes** | none | HMAC key for session cookies/CSRF signing; at least 32 characters, checked at import in `app/auth.py` |
| `REUTERS_IR_COOKIE_SECURE` | No | `1` | Set to `0` to omit `Secure` on cookies for plain-HTTP localhost |
| `REUTERS_IR_TRUSTED_PROXIES` | No | empty | Comma-separated IPs/CIDRs; only these peers may supply `X-Forwarded-For` |
| `TREC_EVAL` | No | `trec_eval` on `PATH` | Path used by the evaluation agreement check |

```bash
export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

### 2.4 Accounts

There is no user-management UI. Users can register at `/register` (role
`user`), or an admin can use the CLI:

```bash
.venv/bin/python -m app.auth create-user alice --role admin
.venv/bin/python -m app.auth create-user bob --role user
```

Passwords are prompted twice and must be at least 12 characters. Other
subcommands:

```text
set-password <username>
set-role <username> --role admin|user
disable-user <username>
enable-user <username>
delete-user <username>
logout-everywhere <username>
list-users
```

`data/auth/users.json` and `data/users/<name>.json` are gitignored.

### 2.5 Generate the index

```bash
REUTERS_IR_SECRET=... .venv/bin/python -m app.build_index
```

This parses the full collection, selects the working corpus, writes
`data/corpus/classes.json` and `data/queries/qrels.txt`, tokenizes 1,023
documents, builds the 12 tables, and atomically writes
`data/indexes/default`. The admin UI can also do this after "Load corpus".

### 2.6 Start the server

```bash
REUTERS_IR_SECRET=... REUTERS_IR_COOKIE_SECURE=0 \
  .venv/bin/uvicorn app.main:app --reload
```

Use exactly one worker. Runtime state (`STATE`) lives in the process.

### 2.7 Search settings

The admin **Settings** tab writes `data/config/search_settings.json`. Search reads
it on every request:

```json
{
  "index": "default",
  "model": "TF-IDF",
  "matching": "cosine",
  "max_query_terms": 10,
  "on_exceed": "truncate",
  "k": 10
}
```

- `index`: a named directory under `data/indexes`.
- `model`: `BoW`, `F`, `TF`, or `TF-IDF`.
- `matching`: `and`, `or`, `dot`, `cosine`, `dice`, `jaccard`, or `euclidean`.
- `max_query_terms`: 1–100 distinct terms after preprocessing.
- `on_exceed`: `refuse` (HTTP 400) or `truncate` (keep first N and report).
- `k`: 1–100 displayed results.

### 2.8 Tests, evaluation, and agreement

```bash
.venv/bin/python -m pytest -q
TREC_EVAL=/path/to/trec_eval .venv/bin/python -m app.evaluation
```

The backend suite's baseline is **43 passed** with `TREC_EVAL` set (otherwise
one agreement test skips). The Playwright suite adds four critical-path tests.
The evaluation writes
`reports/runs/*.trec`, the four figures, `summary.csv`/`.md`,
`qnom_vs_qdesc.csv`/`.md`, `evaluation_results.json`, and
`trec_eval_agreement.csv`.

Build `trec_eval` if needed:

```bash
git clone --depth 1 https://github.com/usnistgov/trec_eval.git /tmp/trec_eval-src
make -C /tmp/trec_eval-src
export TREC_EVAL=/tmp/trec_eval-src/trec_eval
```

---

## 3. Repository map

```text
.
├── AGENTS.md                     Operational checklist for coding agents
├── PROJECT_EXPLAINED.md          This document
├── requirements.txt              Runtime dependencies
├── requirements-dev.txt          Runtime + pytest + httpx
├── app/
│   ├── __init__.py
│   ├── main.py                   FastAPI app, middleware, routes, STATE, background jobs
│   ├── auth.py                   User store, scrypt, sessions, rate limits, CLI
│   ├── ingestion.py              SGM parser (TEXT, TITLE, TOPICS, LEWISSPLIT)
│   ├── corpus.py                 Working-corpus selection, classes.json, qrels
│   ├── nlp.py                    Fixed four-stage preprocessing
│   ├── porter.py                 Porter (1980) stemmer
│   ├── indexing.py               Four models × three pure-Python representations
│   ├── storage.py                Version-3 named JSON index, staging/swap
│   ├── similarity.py             Query weighting and seven scoring formulae
│   ├── search.py                 Postings traversal, ranking, snippets, query-size rule
│   ├── settings.py               search_settings.json validation/atomic write
│   ├── userdata.py               Per-user history, saved searches, profile
│   ├── evaluation.py             Measures, TREC runs, figures, agreement
│   ├── build_index.py            Reproducible index-generation CLI
│   └── static/favicon.ico
├── frontend/
│   ├── src/components/Shell.tsx  AppShell, TopNav, mobile drawer/status
│   ├── src/pages/                Auth, Search, Account, Admin, Evaluation
│   ├── src/lib/api.ts            SPA API types and session bootstrapping
│   ├── src/styles.css            App glue/touch tokens (no palette hex)
│   ├── src/themes/               Soft Lavender Astryx theme source + built output
│   ├── src/assets/fonts/         Self-hosted Figtree variable font + OFL
│   ├── e2e/critical.spec.ts      Playwright critical paths
│   ├── playwright.config.ts
│   └── dist/                     Built shell served by FastAPI (not source)
├── docs/
│   ├── DESIGN_SYSTEM.md          Astryx/palette/accessibility handoff
│   └── design/{before,after}/    Screenshots + axe-after.json
├── data/
│   ├── auth/users.json           Local users (gitignored)
│   ├── config/search_settings.json
│   ├── corpus/classes.json       Indexed NEWIDs → classes + LEWISSPLIT
│   ├── indexes/default/          Version-3 index (tracked, ~13 MB)
│   ├── queries/qrels.txt         Binary qrels for the ten classes
│   ├── queries/queries.json      Frozen Q-nom/Q-desc definitions
│   ├── resources/stopwords_en.txt
│   ├── reuters/source/           22 SGM files (tracked)
│   └── users/<name>.json         Per-user history (gitignored)
├── reports/
│   ├── runs/                     26 TREC run files
│   ├── fig_*.png                 Four evaluation figures
│   ├── summary.csv/.md
│   ├── qnom_vs_qdesc.csv/.md
│   ├── evaluation_results.json
│   ├── trec_eval_agreement.csv
│   └── REPORT_NOTES.md
└── tests/
    ├── conftest.py               Secrets, temp users/history, mini index, TestClient
    ├── test_auth_sessions.py     Session/role/revocation tests
    ├── test_nlp_index_search.py  NLP, weighting, matching, storage
    ├── test_evaluation.py        TD3, measures, trec_eval agreement
    └── test_api_features.py      Registration, guest search, history/settings/pages
```

The old v2 NumPy/SciPy index was removed in the same source revision. Do not
reintroduce `data/indexes/F|TF|IDF|TFIDF` alongside the named version-3 layout.

---

## 4. Feature 1 — Corpus ingestion and working-corpus selection

### 4.1 `app/ingestion.py`

`load_documents(src=SRC)` reads every `*.sgm` file as `latin-1`, scans complete
`<REUTERS ...>...</REUTERS>` records, and keeps only digit-only `NEWID`s. For
each unique record it stores:

- `documents[NEWID]`: the `<TEXT>` content (falling back to `<BODY>`, else empty);
- `titles[NEWID]`: the `<TITLE>` content;
- `classes[NEWID]`: every `<D>...</D>` label inside `<TOPICS>`;
- `splits[NEWID]`: the header's `LEWISSPLIT` value.

It also returns file count, duplicate count, empty-text count, number of
documents with TOPICS, and global class frequencies. On the checked-in
collection: **22 files, 21,578 unique documents, 11,367 with TOPICS, 120 class
labels, 2,535 empty texts, 0 duplicates**.

### 4.2 `app/corpus.py`

The ten chosen classes are:

```text
earn, acq, money-fx, crude, grain, trade, interest, ship, coffee, gold
```

`wheat` and `corn` were replaced by `coffee` and `gold`. Wheat/corn almost
always co-occur with `grain`, while coffee and gold are distinct, well-populated
topics (145 and 135 documents in the full collection). This improves class
separation without reducing the corpus below the requirement.

`WORKING_CLASSES` is the single source of class order. `TARGET_PER_CLASS = 110`.

`select_working_corpus(corpus, target_per_class=110)`:

1. Groups NEWIDs by every selected class.
2. Sorts each class's NEWIDs numerically.
3. Takes the first `110` per class.
4. Takes the union and sorts it numerically.
5. Keeps multi-label documents unchanged; all their TOPICS labels remain.

The union has **1,023 unique documents** and these class frequencies (a
document can count in several classes):

| Class | Documents |
|---|---:|
| `acq` | 122 |
| `coffee` | 110 |
| `crude` | 124 |
| `earn` | 113 |
| `gold` | 110 |
| `grain` | 121 |
| `interest` | 110 |
| `money-fx` | 117 |
| `ship` | 111 |
| `trade` | 116 |

The selected documents have 1,522 labels total (average 1.52 per document);
901 have one selected class, 115 have two, 5 have three, and 2 have four.
`LEWISSPLIT` is preserved: 1,004 `TRAIN`, 14 `TEST`, 5 `NOT-USED`.

`write_classes(path=data/corpus/classes.json)` writes:

```json
{
  "classes": ["earn", "acq", "..."],
  "class_counts": {"earn": 113, "...": 0},
  "documents": {
    "123": {"classes": ["earn", "..."], "lewissplit": "TRAIN"}
  }
}
```

`write_qrels()` writes one binary qrels line per `(class, relevant NEWID)`:
`qid 0 NEWID 1`; the file has 1,154 lines. `read_queries()` validates that
`data/queries/queries.json` still has the frozen class order.

`document_metadata()` stores a cleaned title, a 1,200-character cleaned snippet,
the full class list and `LEWISSPLIT` in the index. Snippets therefore survive a
restart without reloading the corpus.

---

## 5. Feature 2 — Preprocessing

The pipeline order is fixed and is part of the index contract:

```text
Tag cleaning → Normalization → Stopword removal → Porter stemming
```

`app/nlp.py` exports `PIPELINE_STEPS` and `STAGES`. `run_pipeline(text)` rejects
any other step sequence, so an index cannot accidentally be built with a
different pipeline from the one `Searcher` uses for queries.

### 5.1 Tag cleaning

`tag_clean()`:

- replaces each `<...>` span with a space, preserving the surrounding text;
- decodes `&amp;`, `&lt;`, `&gt;`, `&quot;`, `&nbsp;`;
- removes numeric character references such as `&#12;`.

### 5.2 Normalization

`normalize()` lowercases and uses the local regex `[a-z0-9]+`. A token is kept
only if it contains at least one letter, so `123` is discarded while `386` in
`386bsd`-style alphanumeric words would be kept as part of the token.

### 5.3 Stopword removal

`STOPWORDS` is loaded from `data/resources/stopwords_en.txt`, a plain text file
whose origin comment identifies the classic SMART English stopword list
(Salton, 1971), manually extended with Reuters function words. `as`, `its`, and
`is` are present. No NLTK corpus is loaded.

### 5.4 Porter stemming

`app/porter.py` implements Porter (1980) with the publishable measure/VC rules,
steps 1a/1b/1c, 2, 3, 4, 5a and 5b. `_measure()` counts VC sequences; `_cons()`
handles the special `y` rule; step 2/3 suffix tables preserve longest-match
behaviour; step 4 requires `m > 1`; step 5 handles final `e`/`ll`.
`stem_word()` is `lru_cache`d. Important examples:

| Word | Stem |
|---|---|
| `prices` | `price` |
| `rose` | `rose` (Porter does not map it to `rise`) |
| `steady` | `steadi` |
| `coffee` | `coffe` |
| `meets` | `meet` |

The mini-corpus query `OPEC oil prices` becomes `["opec", "oil", "price"]`.

---

## 6. Feature 3 — Index construction

`app/indexing.py` is pure Python. `MODELS` and `REPRESENTATIONS` are the single
lists imported by storage, search, the API and the admin.

### 6.1 Counts, document frequency, IDF

For each document, a `collections.Counter` stores raw counts. `df` is the number
of documents containing each term. `idf_values(df, N)` returns:

```text
idf(t) = log2(N / df(t))     if df > 0
         0                    otherwise
```

No smoothing. On the mini corpus, `N=3`; a term in two documents has
`idf = log2(1.5) = 0.5849625`.

### 6.2 The four models

`_model_rows()` walks documents in fixed order and terms in sorted vocabulary
id order:

- `BoW`: weight 1.
- `F`: weight count.
- `TF`: count / maximum count in that document.
- `TF-IDF`: TF × idf.

Weights equal to zero are dropped (notably TF-IDF terms with idf 0 when a term
occurs in every document). `docs_terms` is built per document. Every posting
`[term_id, weight]` is simultaneously appended to `terms_docs[term_id]` as
`[doc_id, weight]`. Finally `inverted` is an independent copy of `terms_docs`.
Posting lists are naturally in ascending document order.

`build_index(token_lists, doc_ids=None)` validates that `doc_ids` and the
token mapping describe the same unique documents and returns
`(doc_ids, vocab, idf, tables)`. `build_tables` is an alias for compatibility.
`doc_squared_norms(rows)` precomputes `Σ wd²` for every model.

### 6.3 The 12 tables

For each of `BoW, F, TF, TF-IDF` the tables are:

```text
docs_terms: list[document] -> list[[term_id, weight]]
terms_docs: list[term]     -> list[[doc_id, weight]]
inverted:   list[term]     -> list[[doc_id, weight]]
```

The admin `/api/tables` lists all 12 with row/column counts and posting count.
`/api/tables/{model}/{representation}` pages flattened postings;
`/api/grid/{model}/{docs_terms|terms_docs}` pages dense blocks.

---

## 7. Feature 4 — Index persistence

`app/storage.py` defines `FORMAT = "reuters-ir-index"`, `VERSION = 3`,
`DEFAULT_INDEX_NAME = "default"`, and named indexes under
`data/indexes/<name>/`.

### 7.1 Layout

```text
data/indexes/default/
├── manifest.json
├── doc_ids.json
├── vocab.json
├── idf.json
├── docs.json
├── BoW/{docs_terms,terms_docs,inverted}.json
├── F/{docs_terms,terms_docs,inverted}.json
├── TF/{docs_terms,terms_docs,inverted}.json
└── TF-IDF/{docs_terms,terms_docs,inverted}.json
```

`docs.json` maps each NEWID to title, snippet, classes and `LEWISSPLIT`.
`manifest.json` records format/version/name, creation time, document count,
vocabulary size, preprocessing steps, model/representation lists, observed
class labels and class counts. The checked-in index has **1,023 documents,
6,927 terms, 13 MB**.

### 7.2 Save/load

`save_index()`:

1. creates `<target>.staging-<uuid>`;
2. writes all 12 tables, idf, vocab, doc_ids, docs and manifest;
3. renames the old target to `<target>.old` and the staging directory to the
   target, then removes the old directory.

A failure removes only the staging directory, leaving the previous index intact.
`load_index(index_dir=None, index_name="default")` validates format/version,
unique doc IDs, `docs.json` ↔ `doc_ids.json` agreement, idf length, per-model row
counts, posting entry shapes, sorted IDs and numeric weights.

`list_indexes()` exposes readable version-3 directories for the admin selector.
`resolve_index(name)` accepts only names matching `[a-z0-9][a-z0-9._-]{0,63}`,
blocking path traversal.

Bumping any layout field requires incrementing `VERSION` and regenerating.

---

## 8. Feature 5 — Similarity functions

Let `dot = Σ_t wd(t)·wq(t)`, `D = Σ_t wd(t)²`, `Q = Σ_t wq(t)²`.

| Function | Formula | Ranking |
|---|---|---|
| `and` | all query terms present (BoW) | unranked, NEWID ascending |
| `or` | at least one query term present (BoW) | unranked, NEWID ascending |
| `dot` | `dot` | descending |
| `cosine` | `dot / sqrt(D·Q)` | descending |
| `dice` | `2·dot / (D + Q)` | descending |
| `jaccard` | `dot / (D + Q − dot)` | descending |
| `euclidean` | `sqrt(D + Q − 2·dot)` | **ascending** distance |

`app/similarity.py` contains `query_weight()`, `score()`, and each formula as a
small testable function. `sqrt` uses `math.sqrt`; no arrays are created.

Query weights use the same model as documents:

- BoW: 1 per distinct recognised term;
- F: query count;
- TF: count / maximum query count;
- TF-IDF: TF × idf.

Terms absent from the vocabulary are ignored and listed in
`unknown_tokens`; they do not contribute to the query norm.

---

## 9. Feature 6 — Search engine

`app/search.py::Searcher` is built once per loaded index and holds:

- `term_ids` (term → vocabulary position);
- `doc_positions` and `newid_order` (numeric NEWID sort key);
- **precomputed `doc_squared_norms`** for each model;
- references to the tables and `docs.json` metadata.

### 9.1 Query preprocessing and the size rule

`preprocess_query(query, max_query_terms, on_exceed)` runs the exact index
pipeline. It preserves order and removes duplicate terms with `_distinct`.
If the distinct count exceeds the maximum:

- `refuse`: raises `QueryTooLarge`; the API converts it to HTTP 400;
- `truncate`: keeps the first N distinct terms and records `dropped_terms`.

The rule is applied **before vocabulary filtering and scoring**. The response
returns `tokens`, `processed_terms`, `query_terms` (recognised), `unknown_tokens`,
`truncated` and `dropped_terms`.

### 9.2 Postings traversal

For ranked functions, only the postings of recognised query terms are visited:

```text
for each query term:
    for (doc_index, doc_weight) in inverted[term]:
        dot[doc_index] += doc_weight * query_weight
```

Thus documents sharing no query term are never candidates. `Q` is computed
once from the query weights; `D` is precomputed. The selected formula produces
one score per visited document. For Euclidean, `D + Q − 2·dot` avoids
constructing dense difference vectors; a zero distance is a perfect match and
is retained (documents with no shared term are still absent).

### 9.3 Ranking and response

- Boolean candidates are set intersection (`and`) or union (`or`) of BoW
  postings; results are sorted by numeric NEWID and marked `ranked=false`.
- Ranked results sort by `(-score, numeric NEWID)`, except Euclidean which sorts
  by `(distance, numeric NEWID)`.
- Scores are rounded to 6 decimals only after ranking. The full number of
  matches is returned even though only `top_k` are displayed.
- Each result has rank, `doc_id`/`newid`, title, score, classes, relevance,
  plain snippet and `snippet_html`.
- `snippet_for()` cleans the stored snippet, finds the first token whose
  Porter stem is a query term, centers a 280-character window on it, HTML-escapes
  all text, and wraps matching raw tokens in `<mark>`. The frontend inserts this
  escaped HTML.

`response_time_ms` is measured with `perf_counter` around preprocessing,
scoring, ranking and snippets.

---

## 10. Feature 7 — Authentication, users, roles, and sessions

`app/auth.py` is unchanged in its security mechanics and extended by the API's
registration route.

### 10.1 User store

`data/auth/users.json` maps usernames to:

```json
{
  "role": "admin|user",
  "password_hash": "scrypt$N$r$p$salt$digest",
  "session_version": 2,
  "disabled": false,
  "deleted": false
}
```

Writes are atomic (`temp` then `os.replace`), mode `0600` when possible, and
cached by `(mtime_ns, size)`. Deleted users keep a tombstone so old sessions
cannot replay.

### 10.2 Passwords and sessions

`hash_password()` uses `hashlib.scrypt` with N=2^14, r=8, p=1, 16-byte random
salt, 32-byte output; passwords must be at least 12 characters.
`verify_password()` is constant-time (`hmac.compare_digest`). A dummy hash gives
unknown users the same timing profile.

`create_session()` issues a random URL-safe token and appends an HMAC-SHA256
signature. The cookie value is `token.signature`, `HttpOnly`,
`SameSite=Strict`, `Secure` by default, absolute 8-hour expiry. `get_session()`
re-verifies the signature, expiry, and current `session_version`/role from the
store on every request. Password change, disable, delete, and
`logout-everywhere` bump `session_version` and purge in-memory sessions.

### 10.3 Rate limiting

Failed logins and registration failures are counted per username and per client
IP in a 60-second sliding window; 5 failures block for the window. Successful
login/registration clears both buckets. Client IP honours `X-Forwarded-For` only
from configured trusted proxies.

### 10.4 Roles

- **Guest**: `/search`, `/api/search`, public options/state/health.
- **User**: everything guest can do, plus relevance, saved searches, downloads,
  history/profile.
- **Admin**: everything a user can do, plus `/`, index/dataset/jobs/tables,
  settings, and the `/evaluation` dashboard with its admin-only overview API.

The role is re-read from the store on each request, so promotion/demotion takes
effect immediately. Registration creates role `user`.

---

## 11. Feature 8 — HTTP API, settings, history, and evaluation dashboard

`app/main.py` owns `STATE`:

```text
docs, full_document_count, index, searcher, index_error,
settings_error, jobs
```

At startup it reads settings, loads the configured named index (if present),
and constructs `Searcher`. Missing/unreadable indexes leave the app running and
surface `index_error`.

### 11.1 Middleware and dependencies

- `BodySizeLimitMiddleware`: 8 KiB request cap; 413 above it.
- JSON-only POST middleware: any POST without `Content-Type: application/json`
  returns 415, including bodyless POSTs.
- Security headers: nosniff, DENY framing, same-origin referrer, CSP; HSTS when
  HTTPS or secure cookies are configured.
- `current_user`: API 401; `optional_user`: guest allowed;
  `current_page_user`: 303 to `/login?next=...`; `require_admin`: 403/redirect.
- Trusted-proxy resolution and structured audit logging.

### 11.2 Settings and guest search

`GET /api/search/options` is public and returns the shared settings, models,
functions, policies, frozen test queries, user/role, index counts. The search
page uses this to render parameters; guests are not redirected.

`POST /api/search` is public. It:

1. loads settings (model, matching, K, max terms, policy, index);
2. calls `Searcher.search` with those values and optional `test_class`;
3. returns parameters, query terms, unknown/truncated terms, response time,
   ranking, snippets and classes;
4. for authenticated users, records a history entry and returns `history_id`.

Test-query relevance is computed from the document classes; P@K is returned.
Free-query relevance starts false and is changed by the relevance endpoint.

### 11.3 History, saved searches, downloads, profile

`app/userdata.py` stores `data/users/<username>.json`:

```json
{
  "user": "etudiant42",
  "history": [
    {
      "id": "hex",
      "date": "2026-12-05T17:13:00",
      "query_raw": "OPEC oil prices",
      "query_terms": ["opec", "oil", "price"],
      "params": {"index": "default", "model": "TF-IDF",
                 "matching": "cosine", "K": 10,
                 "max_query_terms": 10, "on_exceed": "truncate"},
      "results": [
        {"rank": 1, "newid": 144, "score": 0.621553,
         "relevant": false, "title": "...", "classes": ["crude"],
         "snippet": "..."}
      ],
      "saved": false,
      "downloads": [{"date": "...", "format": "csv", "file": "res.csv"}]
    }
  ],
  "profile": {
    "term_weights": {"oil": 3.0, "opec": 2.0},
    "relevant_docs": [144],
    "class_interest": {"crude": 0.7, "ship": 0.3}
  }
}
```

Every authenticated search is appended (history capped at 500 entries). The
profile is recomputed after every mutation:

- `term_weights`: one count per occurrence of each recognised query term;
- `relevant_docs`: union of relevant result NEWIDs;
- `class_interest`: normalized counts of classes on relevant results.

Routes:

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/history` | all entries (or `?saved=true`) |
| GET | `/api/saved` | saved entries |
| GET | `/api/history/{id}` | reopen one entry without recomputation |
| POST | `/api/history/{id}/save` | set `saved=true` |
| DELETE | `/api/history/{id}` | delete the entry |
| PUT | `/api/history/{id}/relevance` | replace relevance flags |
| GET | `/api/history/{id}/download?format=csv\|json` | download and log |
| GET | `/api/profile` | profile + counts |

Downloads build CSV/JSON in memory, set `Content-Disposition`, and append
`{date, format, file}` before returning. The CSV columns are
`rank,newid,title,score,relevant,classes`.

For a test query, relevance is immutable from UI clicks: the backend recomputes
it from the class, updates P@K, and recomputes the profile. Free-query flags are
mutable.

### 11.4 Admin settings, tables, generation, evaluation

| Method | Route | Purpose |
|---|---|---|
| POST | `/api/dataset/load` | parse full collection, select 1,023, write classes/qrels |
| POST | `/api/dataset/clear` | clear in-memory corpus/jobs |
| POST | `/api/index/generate` | background build into `{index_name}` |
| GET | `/api/jobs/{id}` | progress/stage/error |
| GET | `/api/tables` | 12-table inventory |
| GET | `/api/tables/{model}/{rep}` | flattened posting page |
| GET | `/api/grid/{model}/{rep}` | 25×12-style matrix page |
| GET/PUT | `/api/settings/search` | read/validate/save search config |
| GET | `/api/evaluation/summary` | admin report payload |
| GET | `/api/evaluation/overview` | admin report payload used by the dashboard |

`PUT /api/settings/search` requires an existing named index, saves the settings
atomically, and immediately loads that index into `STATE`. The admin generation
job tokenizes in the background, reports progress, builds all 12 tables, saves
and reloads. The stage string starts with `NLP` so the admin progress loop
shows `done / total`.

`GET /api/evaluation/overview` (admin only) and the compatibility endpoint
`GET /api/evaluation/summary` read `reports/evaluation_results.json`,
`trec_eval_agreement.csv`, and `qnom_vs_qdesc.csv`, and return rows, figure URLs
(served by the `/reports` StaticFiles mount), the Q-nom/Q-desc comparison and
export links. They do not run experiments.

### 11.5 Other public reads

`GET /api/state` is public and reports loaded document count, index name/counts,
settings, class counts and jobs. `GET /api/auth/me` requires a session.
`GET /health` is the minimal liveness endpoint.

---

## 12. Feature 9 — Admin UI

The admin UI is `frontend/src/pages/AdminPage.tsx`, rendered through the shared
React shell (`frontend/src/components/Shell.tsx`). FastAPI still guards `/`
with `require_page_admin`; the SPA cannot grant access on its own. The old
standalone HTML templates were removed.

### 12.1 Layout

The page is one left-aligned workbench: dark global header, a horizontal
`Stepper` (vertical at ≤700 px), a two-tab `TabList`, and one content column.
There is no sidebar and no second sticky seam. The stepper marks Corpus,
Preprocessing, Index, Inspect and Settings; at 360 px it switches to the
vertical orientation so every step remains visible. The workbench tabs use the
WAI-ARIA tabs pattern (`role="tab"`/`tablist`, `aria-selected`, linked panels,
roving Arrow/Home/End focus; Enter/Space activates).

### 12.2 Corpus and generation

- **Corpus** calls `/api/dataset/load`, then shows full-collection size, SGM
  count, empty-text count and the ten selected classes with counts. The global
  header shows the working index and document count once; the section itself
  omits a duplicate “working corpus” count.
- **Preprocessing** lists the fixed sequence: tag cleaning, normalization,
  stopword removal, Porter stemming.
- **Index** posts `/api/index/generate`, polls `/api/jobs/{id}`, and shows a
  ProgressBar and live stage only while a job is queued/running. A successful
  job shows a success Banner and refreshes `/api/state`, tables and settings.
  The Generate button is disabled until corpus state is available; a secondary
  Refresh action updates index metadata.
- **Inspect** loads `/api/tables`, a row/column-paged `/api/grid` matrix, and
  the paged `/api/tables/{model}/inverted` list. The table is a dense Astryx
  `Table`; its scroll region is focusable, labelled and keyboard-scrollable.
  De-emphasized zeros use secondary text (6.79:1), not the disabled token.

### 12.3 Search settings

The Settings tab loads `/api/settings/search` and edits the saved index,
weighting model, matching function, maximum distinct query terms, exceed policy
(`truncate`/`refuse`) and K. Save PUTs the shared configuration and reports
success/failure inline. The form is constrained to 880 px so controls do not
stretch across the whole workbench. The UI never writes the index itself; it
only changes the search configuration after validating that the index exists.

### 12.4 Evaluation dashboard

Evaluation is a separate admin page at `/evaluation`, linked from the admin
top navigation. It loads `/api/evaluation/overview` (admin-only) and renders:

- the four Matplotlib figures, with captions and alt text;
- the 26-row summary table (configuration × form × MAP/P@10/R@20/F@20/
  R-precision/MRR/nDCG@10; Boolean MAP-style measures show N/A);
- an explicit Q-nom vs Q-desc table with deltas;
- the trec_eval agreement table, with four-decimal references and compact
  scientific differences; and
- export links for `summary.csv`, `summary.md`, `qnom_vs_qdesc.csv` and
  `evaluation_results.json`.

The dashboard reads the last generated reports; it does not launch a long
experiment from a request thread. `python -m app.evaluation` is the reproducible
generator. `reports/REPORT_NOTES.md` contains the result discussion.

---

## 13. Feature 10 — Search and account UIs

### 13.1 Search page

`SearchPage.tsx` is the default page for users and the only search page for
guests. It loads `/api/search/options`, displays the effective model, matching
function, K and query limit, and uses the same shared configuration as the API.
The query is sent to `/api/search`; the server enforces preprocessing, unknown-
term reporting, the query-size policy and the K limit.

For authenticated users the test-query `Selector` lists the ten classes with
their descriptions; selecting one prefills its class name and the response
carries `test_class`, relevance and P@K. Guests do not see the selector or
relevance controls. Results are flat full-width rows with rank, NEWID, title,
score, classes, highlighted snippet and a relevance control. Test-query rows are
green (`#D4EDDA`) when relevant and show P@K. Free-query rows use a labelled
checkbox; checking it PUTs the relevance set and immediately colours the row.

Authenticated results also show Save search, Download CSV and Download JSON.
Downloads call the history endpoint, which records the format/file/date in the
entry. “Reopen” navigates to `/search?history=<id>`; the page fetches the stored
history and renders it without calling `/api/search`. Guests see no save,
download or relevance controls. Errors and notices (unknown terms, truncation,
size refusal) use Astryx Banners.

### 13.2 Account pages

`AccountPage.tsx` serves both `/profile` and `/saved`.

- Profile: a compact metadata summary (history count, saved count, relevant
  count), top 30 term weights, class-interest ProgressBars, relevant NEWIDs and
  the full history. Each history entry shows the raw query, date, parameters,
  saved state, P@K when available, actions (Reopen/Save/CSV/JSON/Delete), the
  download log, and a collapsible stored-results table.
- Saved searches: only `saved=true` entries, reopened from their stored results.
- Delete uses an Astryx `AlertDialog`; the history entry and its download log
  disappear after the DELETE request.
- Relevance marks and downloads persist in `data/users/<name>.json`.

At 360 px the profile and entries use the same vertical flow with 44 px action
targets; no page-level horizontal scroll is produced.

---

## 14. Feature 11 — Login and registration UI

`AuthPage.tsx` handles `/login` and `/register`. The auth page is the only
intentionally centred surface: an Astryx Card in a single column. Its TabList is
navigational (`Sign in`/`Create account` are links), so it does not pretend to
be an ARIA tab widget; the path selects the form.

- Login posts `/api/auth/login`; registration posts `/api/auth/register` with
  username, password and confirmation.
- Registration enforces the server's username/password rules and shows inline
  errors; successful login/registration redirects to `/` for admins or
  `/search` for users.
- Passwords are scrypt-hashed server-side; the browser only sends them over the
  same-origin JSON API. The cookie is HttpOnly, Secure by default,
  SameSite=Strict; the auth page includes a guest-search link.
- The auth screen has the same dark TopNav and CSP-strict assets as the rest of
  the shell. It has an explicit `<noscript>` page-level fallback from FastAPI.

---

## 15. Feature 12 — Tests

Run:

```bash
REUTERS_IR_SECRET=0123456789abcdef0123456789abcdef \
TREC_EVAL=/tmp/trec_eval .venv/bin/python -m pytest -q
```

Current backend result: **43 passed** with `TREC_EVAL` set. The frontend uses `npm run build` (TypeScript check + Vite) and `npx playwright test` (4 tests; the admin test requires credentials).

### `tests/conftest.py`

- Injects a 32-character secret with `setdefault`.
- `users_file`: temporary user store, non-secure cookie, clears sessions and
  rate-limit state before/after.
- `users`: creates `alice` (admin) and `bob` (user).
- `client`: FastAPI `TestClient`.
- `MINI_TEXT` and `mini_index`: builds the specified d1/d2/d3 mini-corpus index
  in memory with class metadata.
- `searcher`: `Searcher(mini_index)`.
- `indexed_client`: puts the mini index into `STATE` for API tests and restores
  the old state.
- `runtime_dirs`: temporary `search_settings.json` and user-data directory
  (patched at call time, not import-time defaults).
- `login()` and `cookie_for()` helpers.

### `tests/test_auth_sessions.py` (10 tests)

Promotion applies to an existing session; demotion is immediately 403; delete
revokes; password change, logout-everywhere, disable and expiry revoke tokens;
bad signature rejected; logout invalidates the issued token; expiry is absolute
and not extended.

### `tests/test_nlp_index_search.py`

- Pipeline stages, required stopwords (`as`, `its`, `is`), Porter examples.
- Mini-corpus token lists exactly as specified.
- Unsmoothed log2 IDF.
- **Validation score tables**: BoW/F/TF/TF-IDF cosine and dot values for d1/d2/d3,
  plus TF-IDF Dice, Jaccard and Euclidean, each with `abs=1e-4`.
- Postings scores equal a brute-force loop over `docs_terms`.
- Tie-breaking by ascending NEWID.
- Boolean AND/OR unranked NEWID order.
- Query-size refusal/truncation.
- Unknown-term reporting.
- Version-3 storage round-trip and equality of all 12 tables.

### `tests/test_evaluation.py`

- TD3 System 1: AP 0.5583, R-precision 0.50.
- TD3 System 2: AP 0.4929, R-precision 0.25.
- Cutoff precision/recall, reciprocal rank, nDCG with binary gain.
- 11-point interpolation is monotone and starts at the maximum precision.
- Aggregate MAP/MRR over queries.
- External `trec_eval` agreement on a handmade qrels/run (skipped with an
  explicit message if the binary is absent) within 1e-4.

### `tests/test_api_features.py`

- Guest search: 200, top K, no `history_id`, parameters, timing, `<mark>`.
- Registration: 201 + session, duplicate 400, short password 422.
- Guest cannot use history/profile/saved/settings routes.
- Authenticated flow: history id, exact parameters, save, relevance, history,
  saved list, reopen, profile, CSV/JSON downloads both logged, delete.
- Test-query relevance and P@K; unknown test class 400.
- Admin settings and `refuse` 400 / `truncate` with dropped terms; user 403.
- Pages render; the admin shell/fallback includes the legacy
  “Paramètres de recherche” marker; evaluation summary/overview endpoints return
  a payload for admins (overview is admin-only).

The backend suite does not start Uvicorn; it exercises the app and the JSON
stores through `TestClient`. The React/Astryx UI is covered separately by
`frontend/e2e/critical.spec.ts`: guest search, registration + login, free
relevance marking, save/download/reopen, the 360 px mobile drawer, and the admin
workbench, settings, and evaluation (when `E2E_ADMIN_USERNAME`/`E2E_ADMIN_PASSWORD` are set).
`npm run build` runs `tsc --noEmit` and Vite. axe-core is run against all page/
viewport combinations; `docs/design/axe-after.json` records zero WCAG 2.0/2.1
A/AA violations.

---

## 16. Data and index semantics

### 16.1 Corpus facts

| Fact | Value |
|---|---|
| SGM files | 22 |
| Full unique documents | 21,578 |
| Documents with TOPICS | 11,367 |
| Distinct full-corpus class labels | 120 |
| Empty texts in full collection | 2,535 |
| Working classes | 10 |
| Working documents | **1,023** |
| Working vocabulary | **6,927** |
| Working qrels lines | 1,154 |
| Selected `TRAIN` / `TEST` / `NOT-USED` | 1,004 / 14 / 5 |
| Average selected labels per document | 1.52 |
| Index size | ~13 MB |

Class frequencies are at least 110 each and at most 124. The union exceeds the
1,000-document requirement.

### 16.2 Correct weighting formulas

For document `d`, term `t`, frequency `f(t,d)`, document maximum
`max_t' f(t',d)`, collection size `N`, document frequency `df(t)`:

```text
BoW(t,d)    = 1 if f(t,d) > 0 else 0
F(t,d)      = f(t,d)
TF(t,d)     = f(t,d) / max_t' f(t',d)
idf(t)      = log2(N / df(t))             (unsmoothed)
TF-IDF(t,d) = TF(t,d) * idf(t)
```

TF-IDF entries with idf 0 are omitted. The old documentation's natural-log
`IDF` model and `TFIDF` key are gone; the four keys are `BoW`, `F`, `TF`,
`TF-IDF`.

### 16.3 Query vector

The query uses the same preprocessing and model. If the query has counts `c(t)`
and maximum count `cmax`:

```text
BoW:    1
F:      c(t)
TF:     c(t) / cmax
TF-IDF: (c(t) / cmax) * idf(t)
```

Only recognised vocabulary terms have weights. Unknown terms are reported.
Query size is based on distinct terms after preprocessing, before vocabulary
filtering.

### 16.4 The 12 tables in numbers

For the checked-in index, `docs_terms` has 1,023 rows; `terms_docs` and
`inverted` have 6,927 rows. Posting counts differ by model because TF-IDF drops
zero-IDF postings. The admin lists each table's row/column/posting count; it does
not hardcode totals.

### 16.5 Ranking and snippets

- Similarities: descending, ties by numeric NEWID ascending.
- Euclidean: ascending distance, ties by NEWID.
- Boolean: unranked, NEWID ascending.
- Similarity scores of 0 are not returned. Euclidean zero is retained as a
  perfect match (a deliberate reading of the otherwise contradictory
  zero-score rule; see §19).
- Snippets are stored in `docs.json`, so no corpus reload is needed after a
  restart. Query stems mark the corresponding raw words.

### 16.6 Persistence summary

| Object | Persisted? |
|---|---|
| Index tables, vocab, idf, classes, titles, snippets | yes, `data/indexes/<name>` |
| Working corpus documents/tokens | no (load on demand) |
| Settings | yes, `data/config/search_settings.json` |
| Users/sessions | users yes; sessions in memory |
| History/saved/profile | yes, `data/users/<name>.json` |
| Jobs | no |
| Reports | yes, `reports/` |

---

## 17. End-to-end workflows and reproduction

### 17.1 Fresh checkout → index

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/python -m app.build_index
```

This writes `classes.json`, `qrels.txt`, and the named `default` index. Verify:

```bash
.venv/bin/python - <<'PY'
from app import storage
i = storage.load_index(index_name="default")
print(len(i.doc_ids), len(i.vocab), i.manifest["version"])
print(sorted(i.tables["TF-IDF"]))
PY
```

Expected: `1023 6927 3` and the three representations.

### 17.2 Admin workflow

1. Start Uvicorn with one worker.
2. Sign in as admin at `/login`.
3. `/` → "Load corpus" reports 1,023 working documents and class counts.
4. "Generate indexes" (or use the CLI) creates `default`.
5. Open the **Index** tab, choose any of the 12 tables, and page grids/inverted
   lists. The table scrolls inside its labelled region.
6. Open the **Settings** tab, choose index/model/function/max terms/policy/K,
   save. The search page immediately uses the new settings.
7. Open **Evaluation** in the admin navigation for the summary, Q-nom/Q-desc
   comparison, figures, agreement table and export links.

### 17.3 Registration and login

- Guest: open `/search`, type a query, press Search. No cookie is required.
- New user: `/register` → username + 12-character password + confirmation.
  Server creates role `user` and logs in.
- Existing user: `/login`. Admin is redirected to `/`; user to `/search`.
- Sessions expire absolutely after 8 hours; sign-out deletes the token.

### 17.4 Search, relevance, save, download

1. Free query: results show rank, NEWID, title, score, classes, highlighted
   snippet and parameters/time.
2. Test query: select one of the 10 classes; the query is prefilled with the
   class (Q-nom). Relevant rows are green and P@K appears.
3. Free query relevance: tick results; each change is persisted to the current
   history entry.
4. "Save search" marks the entry saved. "Saved searches" lists it.
5. "Reopen" loads `/search?history=<id>` and renders stored results without a
   search request.
6. CSV/JSON downloads log `{date, format, file}` in the entry.
7. "Profile" shows history, downloads, term weights, relevant docs and class
   interest.

### 17.5 Evaluation workflow

```bash
export TREC_EVAL=/path/to/trec_eval
.venv/bin/python -m app.evaluation
```

For each of 13 configurations (`cosine` and `dot` for four models; all seven
functions for TF-IDF, deduplicating cosine/dot) and both query forms, the runner
executes a full ranking (all non-zero-scoring documents) for every class. It
writes 26 TREC files and per-query metrics. Boolean configurations report only
set measures; rank-only columns are `N/A`.

Files:

```text
reports/runs/{config}_{nom|desc}.trec
reports/fig_models_pr.png
reports/fig_functions_pr.png
reports/fig_ap_histogram.png
reports/fig_precision_at_k.png
reports/summary.csv / summary.md
reports/qnom_vs_qdesc.csv / qnom_vs_qdesc.md
reports/evaluation_results.json
reports/trec_eval_agreement.csv
```

### 17.6 Reproduce the agreement check

```bash
trec_eval -m map -m P.10 -m Rprec -m recip_rank -m ndcg_cut.10 \
  data/queries/qrels.txt reports/runs/TF-IDF-cosine_desc.trec
```

The checked-in table:

| Metric | Ours | trec_eval | Abs. difference |
|---|---:|---:|---:|
| MAP | 0.656470 | 0.6565 | 0.0000299 |
| P@10 | 0.970000 | 0.9700 | 0 |
| R-precision | 0.646751 | 0.6468 | 0.0000487 |
| MRR | 0.950000 | 0.9500 | 0 |
| nDCG@10 | 0.963208 | 0.9632 | 0.0000079 |

The tiny differences come from `trec_eval`'s four-decimal printing.

### 17.7 Restart behavior

The index, metadata, settings, users, history and reports survive a restart.
Sessions and jobs do not. The corpus is not loaded at startup, so admin
generation requires "Load corpus" after a restart, but search works immediately
because titles/snippets are in the index.

---

## 18. Security model

### 18.1 Trust boundaries

- User-controlled: usernames/passwords, queries, class names, settings only via
  admin, filenames never derived from user input except a fixed entry ID.
- Server-controlled: index names validated by regex; entry IDs looked up inside
  the user's own file; JSON-only bodies.
- Untrusted output: all rendered text is escaped. Snippets are built by the
  server from escaped text; only `<mark>` is added.

### 18.2 Controls

| Risk | Control |
|---|---|
| Password theft | scrypt with random salt, constant-time compare, no plaintext |
| Session forgery | HMAC-SHA256 signature, HttpOnly/SameSite/ Secure cookie |
| Session fixation/replay | random token, absolute expiry, server-side revocation |
| Brute force | 5 failures/60 s per username and IP |
| Role tampering | role read from user store every request |
| Proxy spoofing | XFF trusted only from configured networks |
| Large bodies | 8 KiB middleware limit |
| MIME confusion | JSON-only POST/PUT |
| XSS | React escaping for text; server-generated snippet HTML is built from escaped text; strict CSP |
| Clickjacking | X-Frame-Options DENY + CSP |
| Open redirect | `next` must be single-leading-slash local path |
| Path traversal | index/username regex; fixed history paths |
| CSRF | SameSite=Strict + JSON content type + same-origin CSP |

### 18.3 Authorization matrix

| Operation | Guest | User | Admin |
|---|---:|---:|---:|
| `/search`, `/api/search` | ✓ | ✓ | ✓ |
| Public options/state/health | ✓ | ✓ | ✓ |
| Mark relevance/save/download/history/profile | — | ✓ | ✓ |
| `/` admin page and admin APIs | — | — | ✓ |
| Settings/evaluation dashboard | — | — | ✓ |

### 18.4 Residual risks

CSRF relies on SameSite/JSON rather than a token; a compromised same-site
origin could issue JSON requests. Memory-resident sessions mean a restart logs
everyone out and multiple workers would not share sessions. Per-user history is
plain JSON (no encryption at rest) with restrictive file permissions. These are
acceptable for the course deployment and are listed in §1.1/§19.

---

## 19. Known limitations and gotchas

### Operational

- One Uvicorn worker only: sessions/jobs/searcher are in-process.
- Loading the corpus is required after restart before generating an index; search
  does not need it.
- `data/indexes/default` is tracked; intentional regeneration rewrites tracked
  JSON. Do not stage it accidentally.
- Reports are static; rerun the CLI after changing the index.
- `trec_eval` must be built/installed for the agreement table.
- No linter/formatter/typechecker/CI.

### Behavioral

- Euclidean zero distance is retained as a perfect match, even though the brief
  also says "results with score 0 are not returned." Documents sharing no term
  are still excluded by postings traversal. This is the only deliberate reading
  of a contradictory rule; all similarity functions drop zero scores.
- Boolean functions ignore weighting and are unranked; their P/R/F values depend
  on the NEWID order used for the run file.
- Q-nom `acq` is an empty query (AP 0); `money-fx` stems to `monei` and drops
  unknown `fx`. Q-desc fixes both, as discussed in the report.
- The class labels are not disjoint. `money-fx` and `interest` share 52 working
  documents; `earn`/`acq` share 3; other overlaps are smaller. qrels deliberately
  mark a document relevant to each class it carries.
- Snippets are stored from the first 1,200 cleaned characters, not the full
  article.
- The search page shows only K results; older results are not paginated. This is
  the specified user behavior.
- History is capped at 500 entries per user.
- Only the Q-nom form is exposed by the test-query dropdown; Q-desc is evaluated
  offline. A user can select a class and then edit the query, but the class still
  defines relevance.
- Test-query relevance is fixed by classes and cannot be overridden by clicks.
- Profile term weights count query-term occurrences, not discovered terms.

### Maintenance hazards

- Keep `MODELS`/`REPRESENTATIONS` synchronized in `indexing.py`, `storage.py`,
  `search.py`, `main.py`, and the admin/search React pages.
- Changing preprocessing requires regenerating the index; the manifest stores
  the exact four steps and `Searcher` rejects a mismatch.
- Changing the storage layout requires bumping `FORMAT`/`VERSION`.
- `data/corpus/classes.json`, the index `docs.json`, and `qrels.txt` must be
  regenerated together.
- Admin settings cannot select an index that does not exist yet.
- `qrels.txt` is rewritten from the loaded index by the evaluation runner.

### Things that look like bugs but are not

- TF and F cosine can coincide on some queries because cosine normalization
  cancels scale; that is expected.
- `BoW-dot` and Boolean scores look similar but are different candidates: dot
  sums presence overlap, Boolean returns presence as an unranked set.
- `Coffee` stems to `coffe`; the query is preprocessed identically.
- `rose` is not conflated with `rise` by Porter.
- The Q-nom ranking can be excellent for a class word (`coffee`, `gold`) and
  useless for an abbreviation (`acq`); this is the finding, not a coding error.

---

## 20. Glossary

| Term | Meaning |
|---|---|
| BoW | Binary presence model |
| F | Raw term frequency |
| TF | Frequency normalized by the document's maximum frequency |
| IDF | `log2(N/df)`; base 2, unsmoothed |
| TF-IDF | TF × IDF |
| Posting | One `(document, weight)` entry for a term |
| Inverted list | Term → postings |
| Q-nom | Query formed from the class name |
| Q-desc | Frozen 3–8 word description for a class |
| qrels | Binary relevance judgments in TREC format |
| TREC run | `qid Q0 docid rank score runtag` |
| AP / MAP | Average precision / mean AP |
| P@K / R@K / F@K | Precision/recall/F1 at cutoff K |
| R-precision | Precision after R retrieved, R = number relevant |
| MRR | Mean reciprocal rank |
| nDCG@10 | Binary-gain normalized discounted cumulative gain at 10 |
| 11-point interpolation | Max precision at recall levels 0, .1, …, 1.0 |
| Guest | Unauthenticated visitor |
| Saved search | History entry with `saved=true` |
| Profile | Term weights, relevant docs and class interest derived from history |

---

## Appendix A — API quick reference

| Method | Route | Auth | Notes |
|---|---|---|---|
| GET | `/health` | public | `{"status":"ok"}` |
| GET | `/login`, `/register` | public | HTML |
| GET | `/` | admin page | HTML |
| GET | `/search` | public | HTML |
| GET | `/profile`, `/saved` | user/admin | HTML |
| POST | `/api/auth/login` | public | JSON username/password |
| POST | `/api/auth/register` | public | JSON, role user, 201 |
| POST | `/api/auth/logout` | public | deletes cookie |
| GET | `/api/auth/me` | user/admin | username/role |
| GET | `/api/state` | public | counts/settings/jobs |
| GET | `/api/search/options` | public | settings, test queries, role |
| POST | `/api/search` | public | guest K results; auth records history |
| GET | `/api/history` | user/admin | `?saved=true` |
| GET | `/api/saved` | user/admin | saved only |
| GET | `/api/history/{id}` | user/admin | stored entry |
| POST | `/api/history/{id}/save` | user/admin | JSON body |
| DELETE | `/api/history/{id}` | user/admin | delete |
| PUT | `/api/history/{id}/relevance` | user/admin | JSON `{"relevant":[...]}` |
| GET | `/api/history/{id}/download` | user/admin | `?format=csv|json`, logs |
| GET | `/api/profile` | user/admin | profile + counts |
| POST | `/api/dataset/load` | admin | parse/select/write metadata |
| POST | `/api/dataset/clear` | admin | clear memory |
| POST | `/api/index/generate` | admin | JSON `{"index_name":"default"}` |
| GET | `/api/jobs/{id}` | admin | status |
| GET | `/api/tables` | admin | 12 tables |
| GET | `/api/tables/{model}/{rep}` | admin | offset/limit ≤200 |
| GET | `/api/grid/{model}/{rep}` | admin | docs_terms/terms_docs |
| GET | `/api/settings/search` | admin | settings + index list |
| PUT | `/api/settings/search` | admin | validate/load/save |
| GET | `/api/evaluation/summary` | admin | dashboard payload (compatibility) |
| GET | `/api/evaluation/overview` | admin | dashboard payload |
| GET | `/evaluation` | admin | evaluation dashboard page |
| GET | `/reports/...` | public | static reports |

POST bodies must be JSON. Error codes: 400 validation/refuse, 401 unauth,
403 role, 404 missing, 409 generation conflict, 413 body, 415 MIME, 422 Pydantic,
429 rate limit, 503 no index.

## Appendix B — Command cheat sheet

```bash
# Environment
export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export REUTERS_IR_COOKIE_SECURE=0          # local plain HTTP only

# Setup
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt

# Build corpus metadata + index
.venv/bin/python -m app.build_index

# Users
.venv/bin/python -m app.auth create-user alice --role admin
.venv/bin/python -m app.auth create-user bob --role user
.venv/bin/python -m app.auth list-users
.venv/bin/python -m app.auth set-role bob --role admin
.venv/bin/python -m app.auth logout-everywhere bob

# Server
.venv/bin/uvicorn app.main:app --reload

# Tests
.venv/bin/python -m pytest -q
cd frontend && npm run build && npx playwright test

# Evaluation + agreement
git clone --depth 1 https://github.com/usnistgov/trec_eval.git /tmp/trec_eval-src
make -C /tmp/trec_eval-src
TREC_EVAL=/tmp/trec_eval-src/trec_eval .venv/bin/python -m app.evaluation

# Inspect the index
.venv/bin/python - <<'PY'
from app import storage
i = storage.load_index(index_name="default")
print(i.manifest["version"], len(i.doc_ids), len(i.vocab))
print(i.manifest["preprocessing"])
PY

# Health
curl -s http://127.0.0.1:8000/health
```
