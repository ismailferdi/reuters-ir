# Reuters IR

A self-contained information-retrieval system for the Reuters-21578 news
collection. It includes corpus administration, four weighting models, seven
matching functions, guest and authenticated search, saved searches/downloads,
and a reproducible TREC evaluation.

Built with FastAPI and a React 19 + Vite + Astryx frontend. The retrieval
pipeline is implemented from scratch in pure Python: tokenization, normalization,
stopwords, Porter stemming, weighting, postings, matching, ranking and every
evaluation measure. NLTK, NumPy and SciPy are not used by the application.

## Quick start

Requirements: Python 3.10+ (the project uses Python 3.14) and the corpus already
checked into `data/reuters/source`.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cd frontend && npm install && npx playwright install chromium && npm run build && cd ..

# Required: at least 32 characters.
export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

# For plain-HTTP localhost only, so the Secure cookie is accepted.
export REUTERS_IR_COOKIE_SECURE=0
```

A generated version-3 index is checked in at `data/indexes/default`. To rebuild
it from the SGM files:

```bash
.venv/bin/python -m app.build_index
```

Create an administrator (prompts twice; minimum 12 characters):

```bash
.venv/bin/python -m app.auth create-user admin --role admin
```

Start the server with exactly one worker:

```bash
.venv/bin/uvicorn app.main:app --reload
```

Open:

| URL | Who | Purpose |
|---|---|---|
| http://127.0.0.1:8000/login | Anyone | Sign in / registration |
| http://127.0.0.1:8000/register | Anyone | Create a standard user |
| http://127.0.0.1:8000/search | Guest or user | Search the index |
| http://127.0.0.1:8000/ | Admin | Corpus, index, tables, settings |
| http://127.0.0.1:8000/evaluation | Admin | Evaluation summary, figures, Q-nom comparison, exports |
| http://127.0.0.1:8000/profile | Authenticated | History, downloads, profile |
| http://127.0.0.1:8000/saved | Authenticated | Saved searches |
| http://127.0.0.1:8000/health | Anyone | Health check |

## Using the app

### Guest

Open `/search`, enter a query and submit. Guests receive the configured top K
results with rank, NEWID, title, score, classes, highlighted snippets, the
parameters used and response time.

### Registration and login

Use `/register` to create a `user` account, or `/login` to sign in. Remove
`REUTERS_IR_COOKIE_SECURE=0` in production and serve the app over HTTPS.

### Authenticated user

- Select a test query from the ten class names to get automatic relevance from
  `classes.json` and a P@K value.
- For free queries, tick results to mark them relevant. The row turns green
  (`#D4EDDA`) and the marks are stored in history.
- Save a search, reopen it without recomputing, delete it, or download CSV/JSON.
  Every download is logged in the history entry.
- `/profile` shows history, downloads, term weights, relevant documents and
  class interest. `/saved` lists only saved searches.

### Administrator

At `/`:

1. **Load corpus** parses the 22 SGM files and selects the 1,023-document
   working corpus (10 classes; first 110 NEWIDs per class, union preserved).
2. **Generate indexes** builds BoW/F/TF/TF-IDF × the three representations.
3. **Index tables** pages through all 12 tables.
4. **Settings** edits `data/config/search_settings.json`: index, model,
   matching function, maximum distinct query terms, `refuse`/`truncate`, and K.
5. **Evaluation** (admin top navigation) displays the generated figures, summary,
   Q-nom/Q-desc comparison, trec_eval agreement and export links.

User management is CLI-only:

```bash
.venv/bin/python -m app.auth create-user bob --role user
.venv/bin/python -m app.auth set-password bob
.venv/bin/python -m app.auth set-role bob --role admin
.venv/bin/python -m app.auth disable-user bob
.venv/bin/python -m app.auth enable-user bob
.venv/bin/python -m app.auth delete-user bob
.venv/bin/python -m app.auth logout-everywhere bob
.venv/bin/python -m app.auth list-users
```

## Search models and functions

Models: `BoW`, `F`, `TF`, `TF-IDF` with unsmoothed `idf = log2(N/df)`.

Matching functions:

- Boolean AND / OR on BoW presence, unranked, sorted by NEWID
- Dot product, cosine, Dice, Jaccard
- Euclidean distance (ascending; documents sharing no query term are excluded)

Queries use the same preprocessing as documents:

```text
Tag cleaning → Normalization → Stopword removal → Porter stemming
```

Queries with too many distinct terms are refused (HTTP 400) or truncated,
according to the admin setting. Unknown terms are ignored and reported.

## Configuration

`data/config/search_settings.json`:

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

Saved indexes live under `data/indexes/<name>/`. The admin selector lists
readable version-3 indexes.

## Evaluation

The checked-in results are in `reports/`:

- `runs/` — 26 TREC run files
- `fig_models_pr.png`, `fig_functions_pr.png`, `fig_ap_histogram.png`,
  `fig_precision_at_k.png`
- `summary.csv`, `summary.md`
- `qnom_vs_qdesc.csv`, `qnom_vs_qdesc.md`
- `evaluation_results.json`
- `trec_eval_agreement.csv`
- `REPORT_NOTES.md`

Regenerate them:

```bash
git clone --depth 1 https://github.com/usnistgov/trec_eval.git /tmp/trec_eval-src
make -C /tmp/trec_eval-src

TREC_EVAL=/tmp/trec_eval-src/trec_eval \
  .venv/bin/python -m app.evaluation
```

The evaluation converts `data/corpus/classes.json` into
`data/queries/qrels.txt`, uses the frozen queries in
`data/queries/queries.json`, and compares MAP, P@10, R-precision, MRR and
nDCG@10 with `trec_eval`.

## Tests

```bash
TREC_EVAL=/path/to/trec_eval .venv/bin/python -m pytest -q
cd frontend && npm run build && npx playwright test
```

Current backend baseline: **43 passed**. The suite covers the specified
mini-corpus values, all matching functions, storage, TD3 measures, `trec_eval`
agreement, registration, guest search, account endpoints, settings and pages.
The Playwright suite covers guest search, registration/login, free relevance,
save/download/reopen, the 360 px drawer, and the admin workbench/settings/
evaluation; set
`E2E_ADMIN_USERNAME`/`E2E_ADMIN_PASSWORD` for the optional admin check.

## Environment variables

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `REUTERS_IR_SECRET` | Yes | — | Session HMAC key, at least 32 characters |
| `REUTERS_IR_COOKIE_SECURE` | No | `1` | `0` omits the cookie's `Secure` attribute for local HTTP |
| `REUTERS_IR_TRUSTED_PROXIES` | No | empty | Trusted proxy IPs/CIDRs for `X-Forwarded-For` |
| `TREC_EVAL` | No | `trec_eval` in `PATH` | Reference binary for the agreement check |

## Important operational notes

- Run **one Uvicorn worker**: sessions, jobs, corpus and the loaded searcher are
  in-process.
- Search works after a restart without loading the corpus because titles and
  snippets are stored in the index. Loading the corpus is only needed before
  regenerating the index.
- `data/indexes/default` and `data/reuters/source` are tracked. Regenerating the
  index intentionally rewrites tracked files.
- `data/auth/users.json` and `data/users/<name>.json` are gitignored.
- Reports are static; rerun the evaluation CLI after an intentional index change.
- The React shell is built with Vite; FastAPI serves `frontend/dist`. Rebuild it
  after UI changes. There is no Jinja/template fallback. The CSP is strict for
  scripts and allows inline styles for Astryx/StyleX.

## More documentation

- `PROJECT_EXPLAINED.md` — full architecture and code walkthrough.
- `AGENTS.md` — short operational guide.
- `reports/REPORT_NOTES.md` — decisions, evaluation analysis and deviations.
