# AGENTS.md

## Run & verify
- `REUTERS_IR_SECRET` (at least 32 characters) is read at import in `app/auth.py`; the server and `python -m app.auth` abort without it. Export it before starting either.
- Start: `.venv/bin/uvicorn app.main:app --reload`. Admin UI `/`, search UI `/search` (public, guests allowed), login `/login`, registration `/register`, account `/profile`, saved searches `/saved`. Templates are read verbatim (no Jinja or frontend build).
- Session cookies are `Secure` by default. For plain-HTTP localhost, set `REUTERS_IR_COOKIE_SECURE=0` if login does not persist.
- The user store (`data/auth/users.json`) and per-user history (`data/users/<name>.json`) are gitignored, so a fresh checkout has no accounts or history. Create an account with `.venv/bin/python -m app.auth create-user <name> --role admin` (prompts twice, minimum 12 characters), or use the registration form for a normal user. Other CLI subcommands: `set-password`, `set-role`, `disable-user`, `enable-user`, `delete-user`, `logout-everywhere`, `list-users`.
- Tests: `.venv/bin/python -m pytest -q`. `tests/conftest.py` injects the secret, a temporary user store/history directory, a mini index, and clears in-memory sessions and rate-limit state.
- Fresh setup: `python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`. No NLTK data, NumPy, or SciPy is required.
- Rebuild the working-corpus index: `.venv/bin/python -m app.build_index` (writes `data/indexes/default/`, `data/corpus/classes.json`, `data/queries/qrels.txt`).
- Evaluation: `TREC_EVAL=/path/to/trec_eval .venv/bin/python -m app.evaluation`; writes `reports/` (runs, figures, summary tables, agreement CSV). If `trec_eval` is not installed, the agreement CSV records that fact.
- No linter, formatter, typechecker, or CI. `/health` is the only unauthenticated health check; `/api/state` and `/api/search` are public, while account endpoints require a session.

## Architecture
- FastAPI entrypoint `app/main.py` (`app.main:app`). Backend modules: `ingestion.py` SGM parsing, `corpus.py` working-corpus selection/metadata, `nlp.py` fixed preprocessing, `porter.py` stemming, `indexing.py` pure-Python matrices/postings, `storage.py` JSON persistence, `similarity.py` scoring formulae, `search.py` query execution, `auth.py` users/sessions, `settings.py` shared search configuration, `userdata.py` history/profile, `evaluation.py` measures and experiments, `build_index.py` CLI.
- All runtime state is the in-process `STATE`: corpus, loaded index, searcher, jobs. Run one uvicorn worker. The index, corpus metadata, titles and snippets are persisted; the corpus, jobs, and sessions are not.
- Working corpus: 10 classes `earn, acq, money-fx, crude, grain, trade, interest, ship, coffee, gold`; first 110 NEWIDs per class, union = 1,023 unique documents. Multi-label documents keep all TOPICS labels; `LEWISSPLIT` is stored in `data/corpus/classes.json` and in `docs.json`.
- Preprocessing is fixed: Tag cleaning → Normalization → Stopword removal → Porter stemming. Stopwords come from `data/resources/stopwords_en.txt`; there is no lemmatization stage.
- Models are exactly `BoW`, `F`, `TF`, `TF-IDF`. Representations are exactly `docs_terms`, `terms_docs`, `inverted` (12 tables). IDF is unsmoothed `log2(N/df)`.
- Matching functions: `and`, `or` (BoW, unranked, NEWID order), `dot`, `cosine`, `dice`, `jaccard`, `euclidean` (ascending distance, postings candidates only).
- Search parameters come from `data/config/search_settings.json` (admin UI "Paramètres de recherche"): index name, model, matching, maximum distinct query terms, `refuse|truncate`, K. All searches use this shared configuration.
- Index layout v3: `data/indexes/<name>/manifest.json`, `doc_ids.json`, `vocab.json`, `idf.json`, `docs.json`, and `{BoW,F,TF,TF-IDF}/{docs_terms,terms_docs,inverted}.json`. `FORMAT`/`VERSION` live in `storage.py`; changing the layout requires bumping both and regenerating.
- Auth: scrypt hashes in `data/auth/users.json`; sessions are an in-memory token map signed with an HMAC of `REUTERS_IR_SECRET`, with an absolute 8-hour TTL. The role is re-read from the store on every request. Password change, disable, delete, and `logout-everywhere` bump `session_version` and purge sessions.
- Roles and access: Guest (no account) can use `/search` and `/api/search`; authenticated user adds relevance marking, saved searches, CSV/JSON downloads, history and profile; admin adds `/`, index generation, tables, settings, jobs and evaluation dashboard. Registration creates role `user`.
- Every POST must send `Content-Type: application/json` (415 otherwise), even bodyless ones. Request bodies are capped at 8 KiB (413). `X-Forwarded-For` is honored only when the peer matches `REUTERS_IR_TRUSTED_PROXIES`.
- History entries store raw query, recognized query terms, parameters, date, ranked results with relevance, a `saved` flag and download records under `data/users/<name>.json`; the profile is recomputed from history.

## Traps
- `data/indexes/default/` is committed (13 MB, format v3, 1,023 documents, 6,927 terms). Regenerating rewrites tracked JSON; do not stage it unless the corpus/index change is intentional. The full Reuters corpus (`data/reuters/source`, 22 SGM files) is committed too.
- `data/corpus/classes.json` and `data/indexes/default/docs.json` must stay consistent. Both are regenerated by `python -m app.build_index`; the test suite checks the mini index, and the evaluation script rewrites `qrels.txt` from the loaded index.
- `data/queries/queries.json` is frozen. Do not edit the ten descriptions after running experiments; regenerate reports if they genuinely change.
- Search snippets come from the persisted `docs.json` metadata, so snippets survive a restart without reloading the corpus.
- Job `stage` strings drive the admin UI; it checks `startsWith("NLP")`, so keep that prefix or update `admin.html`.
- The grid API clamps to 50 rows × 30 columns and supports only `docs_terms`/`terms_docs`; table pagination caps `limit` at `MAX_PAGE = 200`.
- Admin settings validation requires the selected index directory to exist. Build the index before saving a different index name.
- Boolean AND/OR ignore the selected weighting model and operate on BoW presence, as specified.
- Euclidean distance zero denotes a perfect match. Unlike similarity scores, a zero-distance candidate is retained; documents sharing no query term are never visited.
- `trec_eval` is an external C binary, not a Python dependency. `pytrec_eval` may fail to build on Python 3.14; use `git clone https://github.com/usnistgov/trec_eval && make` and set `TREC_EVAL`.

## Index semantics
- `TF` divides by each document's maximum raw term count, not its token total.
- `IDF` is unsmoothed `log2(N/df)`; the IDF model stores that value at occurrence positions, while `idf.json` is the per-term vector.
- `TF-IDF` drops zero-IDF entries. `inverted` is the terms × documents posting view used by scoring.
- Query terms use the same model weighting: BoW 1, F count, TF count / max query count, TF-IDF TF × idf. Unknown query terms are reported and ignored.
- Scores accumulate only over postings of recognized query terms; ties are ascending NEWID. P@K for test queries uses the class membership in `classes.json`/`docs.json`.
