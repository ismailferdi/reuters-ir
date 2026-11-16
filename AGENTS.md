# AGENTS.md

## Run & verify
- Start with `.venv/bin/uvicorn app.main:app --reload`; the admin UI is at `http://127.0.0.1:8000/`.
- Quick checks: `curl -s http://127.0.0.1:8000/health` and `curl -s http://127.0.0.1:8000/api/state`.
- Fresh setup: `python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install nltk` (`requirements.txt` omits NLTK even though `app/nlp.py` imports it).
- NLTK data: `stopwords` is loaded at import; `wordnet` is needed by the `lemmatize` step. Download both: `.venv/bin/python -m nltk.downloader stopwords wordnet`.
- There is no test suite, linter, formatter, typechecker, or CI. `pytest` collects nothing; verify changes by running the server and exercising the affected endpoint.

## Architecture
- FastAPI entrypoint: `app/main.py` (`app.main:app`). `/` returns `app/templates/admin.html` verbatim; there is no Jinja or frontend build step. The page is inline CSS/JS calling the `/api/*` routes.
- All runtime state is in-process (`STATE`): corpus, index, and generation jobs. Run a single uvicorn worker; restarts lose loaded data and jobs. The corpus is not persisted—reload it after a restart before generating.
- Generation flow: `POST /api/dataset/load` → `POST /api/index/generate` (background task) → `nlp.run_pipeline` → `indexing.build_tables` → `storage.save_index`; startup loads `data/indexes` via `storage.load_index`.
- `app/storage.py` owns the index format/version. Changing the layout requires bumping `FORMAT`/`VERSION` and regenerating; older indexes then appear as unreadable.
- Model, representation, and step lists are duplicated in backend constants and `admin.html` (`MODELS`, `REPS`, `STAGES`). Update both sides.
- Backend stage/error strings in `main.py` are French even though the admin UI is English. The UI uses `job.stage.startsWith("Pipeline")`; preserve that prefix or update both.
- Grid API clamps requests to 50 rows × 30 columns; inverted-list pagination caps at `MAX_PAGE = 200`.

## Traps
- `app/search.py` and `app/templates/client.html` are unwired Phase 2 artifacts. No route serves `client.html`, and `/api/search` / `/api/search/config` do not exist. `Searcher` expects the old bundle shape, not the current `storage.LoadedIndex`.
- `data/indexes/` is a ~154 MB generated index, currently untracked and not gitignored. Do not `git add .` or commit it unless explicitly asked; `storage.save_index` replaces the whole directory through a staging swap.
- Corpus parsing in `app/ingestion.py` is intentionally manual: SGM files are decoded as `latin-1`; only digit-only `NEWID`s are kept; duplicate NEWIDs are skipped; `<TEXT>` is preferred over `<BODY>`.

## Index semantics
- `TF` is normalized by each document's maximum term count, not total tokens. `IDF` is unsmoothed `ln(N/df)`; the `IDF` table stores that value at occurrence positions, while `idf.npy` is the per-term vector. TF-IDF drops zero-IDF entries.
