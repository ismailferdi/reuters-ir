# AGENTS.md

## Run & verify
- `REUTERS_IR_SECRET` (at least 32 characters) is read at import in `app/auth.py`; the server and `python -m app.auth` abort without it. Export it before starting either.
- Start: `.venv/bin/uvicorn app.main:app --reload`. Admin UI `/`, search UI `/search`, login `/login`; templates are read verbatim (no Jinja or frontend build).
- Session cookies are `Secure` by default. For plain-HTTP localhost, set `REUTERS_IR_COOKIE_SECURE=0` if login does not persist.
- The user store (`data/auth/users.json`) is gitignored, so a fresh checkout has no accounts. Create one from the repo root with `.venv/bin/python -m app.auth create-user <name> --role admin` (prompts twice, minimum 12 characters). Other subcommands: `set-password`, `set-role`, `disable-user`, `enable-user`, `delete-user`, `logout-everywhere`, `list-users`. There is no user-management UI or API.
- Tests: `.venv/bin/python -m pytest -q`. `tests/conftest.py` injects the secret, a temporary user store, and clears in-memory sessions and rate-limit state; coverage is auth/session only.
- Fresh setup: `python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install nltk` (`requirements.txt` omits NLTK though `app/nlp.py` imports it). Then `.venv/bin/python -m nltk.downloader stopwords wordnet`.
- No linter, formatter, typechecker, or CI. `/health` is the only unauthenticated health check; `/api/state` requires a session cookie.

## Architecture
- FastAPI entrypoint `app/main.py` (`app.main:app`). Backend modules: `ingestion.py` SGM parsing, `nlp.py` stages, `indexing.py` matrices, `storage.py` persistence, `search.py`/`similarity.py` scoring, `auth.py` users/sessions.
- All runtime state is the in-process `STATE`: corpus, loaded index, searcher, jobs. Run one uvicorn worker. The index is persisted and loaded at startup; the corpus, jobs, and sessions are not, so reload the corpus after a restart.
- Generation: `POST /api/dataset/load` -> `POST /api/index/generate` (background `_generate`) -> `nlp.run_pipeline` -> `indexing.build_tables` -> `storage.save_index` -> `_set_index`. `save_index` writes a staging directory and swaps it in.
- `storage.py` owns `FORMAT`/`VERSION`; changing the layout requires bumping both and regenerating. A mismatched index is reported by `/api/state` as `index_error`.
- Auth: scrypt hashes in `data/auth/users.json`; sessions are an in-memory token map signed with an HMAC of `REUTERS_IR_SECRET`, with an absolute 8-hour TTL. The role is re-read from the store on every request, so role changes apply immediately; password change, disable, delete, and `logout-everywhere` bump `session_version` and purge sessions.
- Access: `/` is admin only, `/search` allows any authenticated user; dataset load/clear, index generate, jobs, tables, and grid are admin-only. Search, state, and auth-me allow any session.
- Every POST must send `Content-Type: application/json` (415 otherwise), even bodyless ones such as `/api/dataset/load`; request bodies are capped at 8 KiB (413). `X-Forwarded-For` is honored only when the peer matches `REUTERS_IR_TRUSTED_PROXIES` (comma-separated IPs/CIDRs).
- Model/representation/step/function lists are duplicated in `storage.py`, `nlp.py`, `search.py`, `main.py` (`SearchRequest` and `/api/search/options`), `admin.html` (`MODELS`/`REPS`/`STAGES`), and `client.html` label maps. Update every site; `_generate` also hardcodes "Building the 12 tables".
- `Searcher` preprocesses queries with the steps recorded in `manifest.preprocessing.steps`, so changing generation steps also changes search behavior.

## Traps
- `data/indexes/` is committed (16 files, about 154 MB, format v2, 21,578 documents). Regenerating rewrites tracked binaries; do not stage it unless the index change is intentional. The corpus (`data/reuters/source`, 22 SGM files) is committed too.
- Search snippets come from `STATE["docs"]`; after a restart search uses the persisted index but returns empty snippets until the corpus is loaded again.
- Corpus parsing is manual: files are decoded as `latin-1`, only digit-only `NEWID`s are kept, duplicate NEWIDs are skipped, and `<TEXT>` is preferred over `<BODY>`.
- Job `stage` strings drive the admin UI; it checks `startsWith("NLP")`, so keep that prefix or update `admin.html`.
- The grid API clamps to 50 rows x 30 columns and supports only `docs_terms`/`terms_docs`; table pagination caps `limit` at `MAX_PAGE = 200`.

## Index semantics
- `TF` divides by each document's maximum term count, not its token total.
- `IDF` is unsmoothed `ln(N/df)`; the IDF model stores that value at occurrence positions, while `idf.npy` is the per-term vector.
- `TFIDF` drops zero-IDF entries; `inverted` is the terms x documents CSR arrays exposed as postings.
