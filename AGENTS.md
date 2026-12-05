# AGENTS.md

## Run & verify
- `REUTERS_IR_SECRET` (at least 32 characters) is read at import in `app/auth.py`; the server and `python -m app.auth` abort without it. Export it before starting either.
- Build the React shell once with `cd frontend && npm install && npm run build`. The FastAPI server serves the resulting `frontend/dist` SPA shell from `/`, `/login`, `/register`, `/search`, `/profile`, `/saved`, `/evaluation`, plus `/assets`, `/static`, `/reports`. There is no Jinja/template fallback beyond the `<noscript>` route messages.
- Start: `.venv/bin/uvicorn app.main:app --reload` (one worker). For a local HTTP test set `REUTERS_IR_COOKIE_SECURE=0`; session cookies are `Secure` by default.
- Pages: admin `/`; search `/search` (guest allowed); login `/login`; registration `/register`; profile `/profile`; saved searches `/saved`; evaluation `/evaluation` (admin only). The UI is English; the API still uses the project's French feature names where documented.
- The user store (`data/auth/users.json`) and history (`data/users/<name>.json`) are gitignored. Create an account with `.venv/bin/python -m app.auth create-user <name> --role admin` (prompts twice, minimum 12 characters), or use the registration form for a normal user. Other CLI subcommands: `set-password`, `set-role`, `disable-user`, `enable-user`, `delete-user`, `logout-everywhere`, `list-users`.
- Tests: `TREC_EVAL=/path/to/trec_eval .venv/bin/python -m pytest -q` (43 pass when the external binary is present; otherwise the single agreement test skips). `cd frontend && npm run build && npx playwright test` covers guest search, registration/login, free relevance marking, save/download/reopen, the 360 px menu, and (when available) the admin workbench. Set `E2E_ADMIN_USERNAME`/`E2E_ADMIN_PASSWORD` to include the admin test.
- Fresh setup: `python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`, then the frontend install above. Run `npx playwright install chromium` once for the browser-critical-path suite. No NLTK data, NumPy, or SciPy is required; Matplotlib is report-only.
- Rebuild the working-corpus index: `.venv/bin/python -m app.build_index` (writes `data/indexes/default/`, `data/corpus/classes.json`, `data/queries/qrels.txt`).
- Evaluation: `TREC_EVAL=/path/to/trec_eval .venv/bin/python -m app.evaluation`; writes `reports/` (runs, figures, summary tables, qnom comparison, agreement CSV). See `reports/REPORT_NOTES.md`.
- `/health` is the only unauthenticated health check. `/api/state` and `/api/search` are public; account/history APIs require a session. CSP is `script-src 'self'`, `style-src 'self' 'unsafe-inline'` (Astryx StyleX), and no external font/image origins. Figtree is self-hosted from `frontend/src/assets/fonts`.

## Architecture
- FastAPI entrypoint `app/main.py` (`app.main:app`). Backend modules: `ingestion.py` SGM parsing, `corpus.py` working-corpus selection/metadata, `nlp.py` fixed preprocessing, `porter.py` stemming, `indexing.py` pure-Python matrices/postings, `storage.py` JSON persistence, `similarity.py` scoring formulae, `search.py` query execution, `auth.py` users/sessions, `settings.py` shared search configuration, `userdata.py` history/profile, `evaluation.py` measures/experiments, `build_index.py` CLI.
- Frontend: React 19 + Vite + Astryx Core under `frontend/`. Entry `src/main.tsx`; shell/nav `src/components/Shell.tsx`; pages in `src/pages/`; API/client types in `src/lib/api.ts`; the app-specific theme source is `src/themes/soft-lavender/softLavenderTheme.ts`, built with `npm run astryx -- theme build src/themes/soft-lavender/softLavenderTheme.ts`. `frontend/dist` is what FastAPI serves; rebuild after source changes.
- All runtime state is the in-process `STATE`: corpus, loaded index, searcher, jobs. Run one uvicorn worker. The index, corpus metadata, titles and snippets are persisted; the corpus, jobs, and sessions are not.
- Working corpus: 10 classes `earn, acq, money-fx, crude, grain, trade, interest, ship, coffee, gold`; first 110 NEWIDs per class, union = 1,023 unique documents. Multi-label documents keep all TOPICS labels; `LEWISSPLIT` is stored in `data/corpus/classes.json` and in `docs.json`.
- Preprocessing is fixed: Tag cleaning → Normalization → Stopword removal → Porter stemming. Stopwords come from `data/resources/stopwords_en.txt`; there is no lemmatization stage.
- Models exactly: `BoW`, `F`, `TF`, `TF-IDF`. Representations exactly: `docs_terms`, `terms_docs`, `inverted` (12 tables). IDF is unsmoothed `log2(N/df)`.
- Matching functions: `and`, `or` (BoW, unranked, NEWID order), `dot`, `cosine`, `dice`, `jaccard`, `euclidean` (ascending distance, postings candidates only).
- Search parameters come from `data/config/search_settings.json` (admin Settings tab): index name, model, matching, maximum distinct query terms, `refuse|truncate`, K. All searches use the shared configuration.
- Index layout v3: `data/indexes/<name>/manifest.json`, `doc_ids.json`, `vocab.json`, `idf.json`, `docs.json`, and `{BoW,F,TF,TF-IDF}/{docs_terms,terms_docs,inverted}.json`. `FORMAT`/`VERSION` live in `storage.py`; changing the layout requires bumping both and regenerating.
- Auth: scrypt hashes in `data/auth/users.json`; sessions are an in-memory token map signed with an HMAC of `REUTERS_IR_SECRET`, with an absolute 8-hour TTL. The role is re-read from the store on every request. Password change, disable, delete, and `logout-everywhere` bump `session_version` and purge sessions.
- Roles and access: Guest can use `/search` and `/api/search`; authenticated user adds relevance marking, saved searches, CSV/JSON downloads, history and profile; admin adds `/`, index generation, tables, settings, jobs—and the Evaluation dashboard (both `/evaluation` and `/api/evaluation/overview` require admin). Registration creates role `user`.
- Every POST must send `Content-Type: application/json` (415 otherwise), even bodyless ones. Request bodies are capped at 8 KiB (413). `X-Forwarded-For` is honored only when the peer matches `REUTERS_IR_TRUSTED_PROXIES`.
- History entries store raw query, recognized query terms, parameters, date, ranked results with relevance, a `saved` flag and download records under `data/users/<name>.json`; the profile is recomputed from history.
- SPA routes read the built shell and inject a route-specific `<noscript>`; API auth is still enforced server-side on `/`, `/profile`, `/saved`, `/evaluation`. The shell bootstraps session/state/options from APIs. The old `app/templates/` files are removed; do not reintroduce Jinja or a second design system.
- UI: header is one dark TopNav; mobile uses the Astryx drawer (custom visible `MobileNavToggle` for signed-in users; guest only has Search). Main data uses Astryx `Table`/`List`/`Item`; touch targets are at least 44 px through `src/styles.css` + Astryx size tokens at ≤900 px. The only green is relevance `#D4EDDA`. The palette is five Soft Lavender colours plus semantic error/warning; success uses Dusky Grape/Almond, not green.

## Traps
- `data/indexes/default/` is committed (13 MB, format v3, 1,023 documents, 6,927 terms). Regenerating rewrites tracked JSON; do not stage it unless the corpus/index change is intentional.
- `data/corpus/classes.json` and `data/indexes/default/docs.json` must stay consistent. Both are regenerated by `python -m app.build_index`; the evaluation script rewrites `qrels.txt` from the loaded index.
- `data/queries/queries.json` is frozen. Do not edit the ten descriptions after running experiments; regenerate reports if they genuinely change.
- Search snippets come from the persisted `docs.json` metadata, so they survive a restart without loading the corpus. The corpus (`data/reuters/source`) is still needed to regenerate or to populate administrative corpus stats after a restart; use Load corpus.
- Job `stage` strings drive the admin progress status. The current UI expects `NLP…`-prefixed stage strings; keep the prefix or update `frontend/src/pages/AdminPage.tsx`.
- The grid API clamps to 50 rows × 30 columns and supports only `docs_terms`/`terms_docs`; table pagination caps `limit` at `MAX_PAGE = 200`. The admin table's own scroll region is keyboard focusable.
- Admin settings validation requires the selected index directory to exist. Build the index before saving a different index name.
- Boolean AND/OR ignore the selected weighting model and operate on BoW presence. Euclidean zero is a perfect match and a valid candidate; documents sharing no query term are never visited.
- `trec_eval` is an external C binary, not a Python dependency. `pytrec_eval` may fail to build on Python 3.14; use `git clone https://github.com/usnistgov/trec_eval && make` and set `TREC_EVAL`. The current reports were generated against `trec_eval` 10.0-rc4.
- The backend build is not a substitute for the frontend build: `npm run build` runs `tsc --noEmit` and Vite, writes `frontend/dist`, and must be repeated before the FastAPI server will serve new UI. If `/` returns 503, the dist is missing.
- The Playwright test creates real users in `data/auth/users.json`; it uses unique names and does not clean them up (both stores are gitignored). Pass admin credentials via env for the optional admin check.

## Index semantics
- `TF` divides by each document's maximum raw term count, not its token total.
- `IDF` is unsmoothed `log2(N/df)`; the IDF model stores that value at occurrence positions, while `idf.json` is the per-term vector.
- `TF-IDF` drops zero-IDF entries. `inverted` is the terms × documents posting view used by scoring.
- Query terms use the same model weighting: BoW 1, F count, TF count / max query count, TF-IDF TF × idf. Unknown query terms are reported and ignored.
- Scores accumulate only over postings of recognized query terms; ties are ascending NEWID. P@K for test queries uses class membership in `classes.json`/`docs.json`.
