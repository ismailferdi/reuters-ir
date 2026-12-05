# Reuters IR — Feature-by-Feature Code Walkthrough

This document explains every feature of the Reuters IR project and walks through the
implementation line by line. It is written for someone who wants to understand, modify,
or debug the system without first reverse-engineering the whole repository.

**How to read this document**

- Line numbers refer to the files in this revision. If the code changes, the numbers may
  drift; the function names and code snippets are the durable reference.
- Backend sections show the actual code with inline annotations.
- Frontend sections explain the HTML structure first, then the JavaScript function by
  function. CSS is explained as a design system rather than property by property.
- The short operational checklist for coding agents lives in [`AGENTS.md`](AGENTS.md);
  this file is the long-form explanation.

---

## Table of contents

1. [What the project is](#1-what-the-project-is)
2. [Running the project](#2-running-the-project)
3. [Repository map](#3-repository-map)
4. [Feature 1 — Corpus ingestion](#4-feature-1--corpus-ingestion-appingestionpy)
5. [Feature 2 — Text preprocessing](#5-feature-2--text-preprocessing-appnlppy)
6. [Feature 3 — Index construction](#6-feature-3--index-construction-appindexingpy)
7. [Feature 4 — Index persistence](#7-feature-4--index-persistence-appstoragepy)
8. [Feature 5 — Similarity functions](#8-feature-5--similarity-functions-appsimilaritypy)
9. [Feature 6 — Search engine](#9-feature-6--search-engine-appsearchpy)
10. [Feature 7 — Authentication, users, and sessions](#10-feature-7--authentication-users-and-sessions-appauthpy)
11. [Feature 8 — HTTP API and middleware](#11-feature-8--http-api-and-middleware-appmainpy)
12. [Feature 9 — Admin UI](#12-feature-9--admin-ui-apptemplatesadminhtml)
13. [Feature 10 — Search UI](#13-feature-10--search-ui-apptemplatesclienthtml)
14. [Feature 11 — Login UI](#14-feature-11--login-ui-apptemplatesloginhtml)
15. [Feature 12 — Tests](#15-feature-12--tests)
16. [Data and index semantics](#16-data-and-index-semantics)
17. [End-to-end workflows](#17-end-to-end-workflows)
18. [Security model](#18-security-model)
19. [Known limitations and gotchas](#19-known-limitations-and-gotchas)
20. [Glossary](#20-glossary)

---

## 1. What the project is

Reuters IR is a small, self-contained information-retrieval system for the Reuters-21578
news corpus. It has three user-facing pages:

| Page | URL | Who can use it | Purpose |
|---|---|---|---|
| Login | `/login` | Anyone | Sign in and obtain a session cookie |
| Admin | `/` | `admin` role | Load the corpus, choose preprocessing steps, generate the index, inspect all index tables |
| Search | `/search` | Any signed-in user | Query the index with four weighting models and three similarity functions |

The backend builds **four term-weighting models** — `F`, `TF`, `IDF`, `TFIDF` — and
**three sparse representations** of each model — `docs_terms`, `terms_docs`, `inverted`
— for a total of **12 tables**. The admin page exposes every table, and the search page
uses the `docs_terms` table plus precomputed norms and a presence matrix.

### Feature map

| Feature | Primary code | Entry point |
|---|---|---|
| SGM corpus parsing | `app/ingestion.py` | `load_documents()` |
| Text preprocessing pipeline | `app/nlp.py` | `run_pipeline()` |
| Index construction | `app/indexing.py` | `build_tables()` |
| Index persistence / versioning | `app/storage.py` | `save_index()`, `load_index()` |
| Similarity math | `app/similarity.py` | `cosine_scores()`, `dot_scores()`, `boolean_scores()` |
| Query execution and ranking | `app/search.py` | `Searcher.search()` |
| Users, passwords, sessions, rate limits | `app/auth.py` | `authenticate()`, `create_session()`, `_cli()` |
| HTTP routes, middleware, background jobs | `app/main.py` | `app.main:app` |
| Admin workbench | `app/templates/admin.html` | `/` |
| Search workbench | `app/templates/client.html` | `/search` |
| Login page | `app/templates/login.html` | `/login` |
| Auth/session tests | `tests/` | `pytest` |

### Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.14 (the checked-in `.venv` uses 3.14) |
| Web framework | FastAPI + Starlette |
| Validation / models | Pydantic v2 |
| Numeric arrays | NumPy |
| Sparse matrices | SciPy `scipy.sparse` (CSR) |
| NLP | NLTK (`stopwords`, `PorterStemmer`, `WordNetLemmatizer`, `RegexpTokenizer`) |
| Server | Uvicorn |
| Frontend | Plain HTML + inline CSS + inline JavaScript; no Jinja, no bundler, no framework |
| Tests | pytest + FastAPI `TestClient` |

### High-level data flow

```text
data/reuters/source/*.sgm
        │
        │  ingestion.load_documents()
        ▼
STATE["docs"]["documents"] = { NEWID: raw_text }
        │
        │  nlp.run_pipeline(text, steps)   (per document, in a background task)
        ▼
token_lists = { NEWID: [token, token, ...] }
        │
        │  indexing.build_tables()
        ▼
doc_ids, vocab, idf, tables
        │
        │  storage.save_index()
        ▼
data/indexes/
  manifest.json, vocab.json, doc_ids.json, idf.npy
  F/{docs_terms,terms_docs,inverted}.npz
  TF/{...}.npz
  IDF/{...}.npz
  TFIDF/{...}.npz
        │
        │  storage.load_index() at application startup
        ▼
LoadedIndex → Searcher → POST /api/search → ranked results + snippets
```

The corpus, the loaded index, the searcher, and generation jobs all live in one
in-process dictionary (`STATE` in `app/main.py`). Only the index is written to disk.
That is why the application must run as a single Uvicorn worker, and why reloading the
corpus after a restart is required before regenerating the index.

---

## 2. Running the project

### 2.1 Prerequisites

- Python 3.10+ (the checked-in environment uses 3.14).
- The repository already contains the Reuters SGM corpus in `data/reuters/source`
  (22 files, about 27 MB) and a generated v2 index in `data/indexes` (about 154 MB).
- NLTK data: `stopwords` is loaded at import time; `wordnet` is needed by the
  lemmatization stage.

### 2.2 Fresh setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install nltk
.venv/bin/python -m nltk.downloader stopwords wordnet
```

`requirements.txt` contains `numpy`, `scipy`, `fastapi`, `uvicorn`, `pydantic`, and
`python-multipart`, but **not** `nltk`, even though `app/nlp.py` imports it.
`requirements-dev.txt` adds `pytest` and `httpx`.

### 2.3 Required environment variables

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `REUTERS_IR_SECRET` | **Yes** | none | HMAC key for session cookies. Must be at least 32 characters. Checked at import time in `app/auth.py`. |
| `REUTERS_IR_COOKIE_SECURE` | No | `1` | Set to `0` to omit the `Secure` cookie attribute. Useful for plain-HTTP local development if the browser drops the cookie. |
| `REUTERS_IR_TRUSTED_PROXIES` | No | empty | Comma-separated IPs/CIDRs of reverse proxies. `X-Forwarded-For` is honored only when the socket peer is in this list. |

Generate a secret with:

```bash
export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

The secret must be present in the shell that starts Uvicorn **and** in the shell that
runs the `python -m app.auth` CLI, because `app/auth.py` raises at import when it is
missing.

### 2.4 Create a user

There is no user-management UI or API. Users are managed by the CLI:

```bash
.venv/bin/python -m app.auth create-user alice --role admin
.venv/bin/python -m app.auth create-user bob   --role user
```

The command prompts twice for a password and enforces a minimum of 12 characters.
Other subcommands:

```text
set-password <username>
set-role <username> --role admin|user
disable-user <username>
enable-user <username>
delete-user <username>
logout-everywhere <username>
list-users
```

The user store is `data/auth/users.json` and is gitignored. It is written atomically
with mode `0600` when the platform permits it.

### 2.5 Start the server

```bash
.venv/bin/uvicorn app.main:app --reload
```

Useful URLs:

- `http://127.0.0.1:8000/` — admin page (admin only)
- `http://127.0.0.1:8000/search` — search page (any signed-in user)
- `http://127.0.0.1:8000/login` — login page
- `http://127.0.0.1:8000/health` — public health check
- `http://127.0.0.1:8000/docs` — FastAPI's generated OpenAPI UI (not linked from the app)

At startup the application tries to load `data/indexes`. If the index is absent, the
server still starts; if the index exists but is unreadable or has the wrong version,
`STATE["index_error"]` is set and the admin page reports "Unreadable index".

### 2.6 Verify

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok"}
```

`/api/state` requires a session cookie, so the old unauthenticated curl check now
returns `401`. To test the API from the shell, log in first and keep the cookie jar:

```bash
curl -s -c /tmp/reuters-cookies.txt \
  -H 'Content-Type: application/json' \
  -d '{"username":"alice","password":"your-password"}' \
  http://127.0.0.1:8000/api/auth/login

curl -s -b /tmp/reuters-cookies.txt http://127.0.0.1:8000/api/state
```

If `REUTERS_IR_COOKIE_SECURE=1` (the default) and you are using plain HTTP, curl may
refuse to send the `Secure` cookie. Set `REUTERS_IR_COOKIE_SECURE=0` for local HTTP
testing, or use HTTPS.

### 2.7 Tests

```bash
.venv/bin/python -m pytest -q
```

`tests/conftest.py` sets `REUTERS_IR_SECRET` with `setdefault`, points `auth.USERS_PATH`
at a temporary file, disables `COOKIE_SECURE`, and clears the in-memory session and
rate-limit dictionaries before and after each test. The only test module currently is
`tests/test_auth_sessions.py`, which covers login, role changes, revocation, expiry,
and signature tampering. There is no test coverage for ingestion, indexing, storage,
search, or the templates.

There is no linter, formatter, type checker, or CI configuration in the repository.

---

## 3. Repository map

```text
.
├── AGENTS.md                     Short operational guide for coding agents
├── PROJECT_EXPLAINED.md          This document
├── requirements.txt              Runtime dependencies (no NLTK)
├── requirements-dev.txt          Runtime + pytest + httpx
├── app/
│   ├── __init__.py               Empty package marker
│   ├── main.py                   FastAPI app, middleware, routes, STATE, background jobs
│   ├── auth.py                   User store, scrypt hashing, sessions, rate limits, CLI
│   ├── ingestion.py              Manual Reuters SGM parser
│   ├── nlp.py                    Five-stage text preprocessing pipeline
│   ├── indexing.py               Four models × three sparse representations
│   ├── storage.py                Versioned on-disk index format, atomic save/load
│   ├── similarity.py             Cosine, dot product, boolean scoring
│   ├── search.py                 Query preprocessing, scoring, ranking, top-k
│   ├── static/
│   │   └── favicon.ico
│   └── templates/
│       ├── admin.html            Admin workbench (inline CSS/JS)
│       ├── client.html           Search workbench (inline CSS/JS)
│       └── login.html            Login form (inline CSS/JS)
├── data/
│   ├── auth/users.json           Local user store (gitignored)
│   ├── indexes/                  Generated v2 index (tracked in git)
│   │   ├── manifest.json
│   │   ├── vocab.json
│   │   ├── doc_ids.json
│   │   ├── idf.npy
│   │   └── {F,TF,IDF,TFIDF}/
│   │       ├── docs_terms.npz
│   │       ├── terms_docs.npz
│   │       └── inverted.npz
│   └── reuters/source/           22 Reuters-21578 SGM files (tracked)
└── tests/
    ├── __init__.py
    ├── conftest.py               Fixtures: secret, temp users, TestClient
    └── test_auth_sessions.py     Session/role/revocation tests
```

`data/indexes/` and `data/reuters/source/` are tracked in git. Regenerating the index
rewrites tracked binary files, so do not stage them accidentally. `data/auth/users.json`
is ignored.

---

## 4. Feature 1 — Corpus ingestion (`app/ingestion.py`)

### 4.1 What the feature does

`load_documents()` walks `data/reuters/source`, reads every file as Latin-1, extracts
each `<REUTERS ...>...</REUTERS>` record, keeps records whose `NEWID` is all digits,
skips duplicate IDs, and stores the contents of `<TEXT>` (or `<BODY>` as a fallback).
It returns a dictionary keyed by `NEWID` plus counters for files, duplicates, and empty
texts.

### 4.2 The input format

A Reuters SGM record looks like this (abridged from `reut2-000.sgm`):

```xml
<!DOCTYPE lewis SYSTEM "lewis.dtd">
<REUTERS TOPICS="YES" LEWISSPLIT="TRAIN" CGISPLIT="TRAINING-SET"
          OLDID="5544" NEWID="1">
<DATE>26-FEB-1987 15:01:01.79</DATE>
<TOPICS><D>cocoa</D></TOPICS>
...
<TEXT>&#2;
<TITLE>BAHIA COCOA REVIEW</TITLE>
<DATELINE>    SALVADOR, Feb 26 - </DATELINE><BODY>Showers continued ...</BODY></TEXT>
</REUTERS>
```

The file is *almost* XML but not reliably well-formed: it contains numeric character
entities, stray control bytes, and encoded angle brackets such as `&lt;SRD>`. That is
why the project parses it with plain string searches rather than an XML parser.

### 4.3 Line-by-line walkthrough

```python
# app/ingestion.py
 1  from __future__ import annotations
 2
 3  from pathlib import Path
 4  from typing import Final, TypedDict
 5
 6  SRC: Final[Path] = Path(__file__).resolve().parents[1] / "data" / "reuters" / "source"
 7
 8  REUTERS_OPEN: Final = "<REUTERS"
 9  REUTERS_CLOSE: Final = "</REUTERS>"
10  TEXT_OPEN: Final = "<TEXT>"
11  TEXT_CLOSE: Final = "</TEXT>"
12  BODY_OPEN: Final = "<BODY>"
13  BODY_CLOSE: Final = "</BODY>"
14
15
16  class Corpus(TypedDict):
17      documents: dict[str, str]
18      files: int
19      duplicates: int
20      empty_text: int
21
22
23  def _between(s: str, start: str, end: str) -> str | None:
24      """Text between the first `start` and the following `end`, or None."""
25      i = s.find(start)
26      if i == -1:
27          return None
28      j = s.find(end, i + len(start))
29      return None if j == -1 else s[i + len(start):j]
30
31
32  def _newid(header: str) -> str | None:
33      """Digits of the NEWID attribute, or None (same rule as the original regex)."""
34      i = header.find('NEWID="')
35      if i == -1:
36          return None
37      start = i + 7
38      end = header.find('"', start)
39      if end == -1:
40          return None
41      value = header[start:end]
42      return value if value.isdigit() else None
43
44
45  def _records(raw: str):
46      """Yield (header, body) for each complete <REUTERS ...>...</REUTERS>."""
47      pos = 0
48      while (start := raw.find(REUTERS_OPEN, pos)) != -1:
49          if (gt := raw.find(">", start)) == -1:
50              return
51          if (close := raw.find(REUTERS_CLOSE, gt)) == -1:
52              return
53          yield raw[start:gt], raw[gt + 1:close]
54          pos = close + len(REUTERS_CLOSE)
55
56
57  def _text(body: str) -> str:
58      """TEXT content if present, else BODY content, else empty."""
59      t = _between(body, TEXT_OPEN, TEXT_CLOSE)
60      if t is None:
61          t = _between(body, BODY_OPEN, BODY_CLOSE)
62      return t or ""
63
64
65  def load_documents(src: Path = SRC) -> Corpus:
66      documents: dict[str, str] = {}
67      duplicates = 0
68      files = sorted(src.iterdir())
69      for path in files:
70          for header, body in _records(path.read_text(encoding="latin-1")):
71              newid = _newid(header)
72              if newid is None:
73                  continue
74              if newid in documents:
75                  duplicates += 1
76                  continue
77              documents[newid] = _text(body)
78      return {
79          "documents": documents,
80          "files": len(files),
81          "duplicates": duplicates,
82          "empty_text": sum(1 for t in documents.values() if not t.strip()),
83      }
```

**Line-by-line notes**

| Lines | Explanation |
|---|---|
| 1 | `from __future__ import annotations` stores annotations as strings, so modern hints such as `str | None` work on older interpreters too. |
| 3 | `Path` is used for the source directory and file iteration. |
| 4 | `Final` marks module constants; `TypedDict` describes the return dictionary. |
| 6 | `SRC` resolves to `<repo>/data/reuters/source`, independent of the current working directory. |
| 8–13 | Literal markers used by the manual parser. They are case-sensitive and assume no whitespace inside the tags. |
| 16–20 | The `Corpus` `TypedDict` documents the exact shape returned by `load_documents()`: a mapping of NEWID to text plus three counters. |
| 23 | `_between` is a tiny "substring between delimiters" helper. |
| 24 | The docstring explains that it returns `None` if either delimiter is missing. |
| 25 | `s.find(start)` finds the first opening delimiter. |
| 26–27 | If the opening delimiter is absent, return `None`. |
| 28 | Find the closing delimiter *after* the opening one. `i + len(start)` avoids matching the opening delimiter itself. |
| 29 | Return the slice between the delimiters, or `None` if the closing delimiter is missing. |
| 32 | `_newid` extracts the `NEWID` attribute from a record header. |
| 33 | The docstring notes it reproduces the original regex rule: only digit-only IDs are accepted. |
| 34 | Find the literal `NEWID="` in the header. |
| 35–36 | No attribute → no ID. |
| 37 | `i + 7` skips the seven characters of `NEWID="`. |
| 38 | Find the next double quote. |
| 39–40 | Unterminated attribute → no ID. |
| 41 | Extract the raw value. |
| 42 | `value.isdigit()` accepts only ASCII digits (and only a non-empty string). Anything else is rejected. |
| 45 | `_records` is a generator over complete records. |
| 46 | The docstring states the contract: yield `(header, body)` for each complete `<REUTERS ...>...</REUTERS>`. |
| 47 | `pos` tracks the search position in the file. |
| 48 | The walrus operator finds the next `<REUTERS` and stops when none remain. |
| 49–50 | Find the `>` that ends the opening tag. If the file is truncated, stop quietly. |
| 51–52 | Find the matching `</REUTERS>`. If missing, stop quietly. |
| 53 | Yield the header (from `<REUTERS` through the `>`) and the body (between the opening `>` and the closing tag). |
| 54 | Advance past the closing tag. |
| 57 | `_text` chooses the article text. |
| 58 | The docstring states the fallback order. |
| 59 | Try `<TEXT>...</TEXT>` first. |
| 60–61 | If there is no `<TEXT>` wrapper, try `<BODY>...</BODY>`. |
| 62 | `t or ""` turns `None` and the empty string into `""`, so callers always get a string. |
| 65 | `load_documents` is the public entry point; `src` is injectable for tests or alternate corpora. |
| 66 | `documents` preserves insertion order, which later becomes the document order in the index. |
| 67 | `duplicates` counts records whose NEWID was already seen. |
| 68 | `sorted(src.iterdir())` gives deterministic file order. Note: it iterates **all** entries, not just `.sgm` files. |
| 69 | Loop over files. |
| 70 | Read each file as `latin-1`. This never raises on arbitrary bytes and preserves the Reuters byte values one-to-one. |
| 71 | Extract the NEWID from the header. |
| 72–73 | Skip records without a digit-only NEWID. |
| 74–76 | Skip duplicate IDs and count them; the first occurrence wins. |
| 77 | Store the extracted text under the NEWID. |
| 78–83 | Return the corpus dictionary. `empty_text` counts documents whose text is empty or whitespace-only. |

### 4.4 Behavior notes and edge cases

- **Only digit-only NEWIDs survive.** A header such as `NEWID="abc"` or a missing
  attribute is silently skipped. This matches the original Reuters loader.
- **Duplicates are skipped, not merged.** The first occurrence in sorted file order wins.
  The checked-in corpus currently reports `duplicates = 0`.
- **`<TEXT>` wins over `<BODY>`.** In practice `<BODY>` lives inside `<TEXT>`, so the
  `<TEXT>` branch is the normal path. The fallback matters for records without `<TEXT>`.
- **Tags are not stripped here.** `_text` returns the raw inner text, including
  `<TITLE>`, `<DATELINE>`, `<BODY>`, numeric entities, and so on. Stripping happens in
  the preprocessing stage (`nlp.tag_clean`).
- **The parser is tolerant, not validating.** A truncated record stops the generator for
  that file; it does not raise. A malformed record before a valid one does not prevent
  later records from being read as long as the delimiters are present.
- **All entries in `src` are read.** Adding a README or a non-SGM file to
  `data/reuters/source` would make the loader try to parse it as Latin-1 text. It would
  simply find no `<REUTERS>` records, but it would still count toward `files`.
- **The current corpus statistics** (from `load_documents()`): 22 files, 21,578
  documents, 0 duplicates, 2,535 documents with empty text.

---

## 5. Feature 2 — Text preprocessing (`app/nlp.py`)

### 5.1 What the feature does

The preprocessing pipeline turns raw article text into a list of normalized tokens. It
has five stages, each a pure `str -> str` function:

| Stage key | UI label | Function | Effect |
|---|---|---|---|
| `tag_clean` | Tag Cleaning | `tag_clean` | Removes `<...>` spans, decodes named entities, removes `&#NN;` entities |
| `normalize` | Normalization | `normalize` | Lowercases, tokenizes `[a-z0-9]+`, keeps tokens containing a letter |
| `stopwords` | Stopwords | `remove_stopwords` | Removes NLTK English stopwords |
| `stem` | Stemming | `stem` | Porter stemmer |
| `lemmatize` | Lemmatization | `lemmatize` | WordNet lemmatizer (verb first, then noun) |

The admin UI lets the user enable/disable stages and reorder them. The chosen order is
stored in the index manifest and reused for queries, so query preprocessing always
matches document preprocessing.

### 5.2 Line-by-line walkthrough

```python
# app/nlp.py
  1  from __future__ import annotations
  2
  3  from functools import lru_cache
  4  from typing import Callable, Final
  5
  6  from nltk.corpus import stopwords as _nltk_stopwords
  7  from nltk.stem import PorterStemmer, WordNetLemmatizer
  8  from nltk.tokenize import RegexpTokenizer
  9
 10  STOPWORDS: Final[frozenset[str]] = frozenset(_nltk_stopwords.words("english"))
 11  _TOKENS: Final = RegexpTokenizer(r"[a-z0-9]+")
 12  _stemmer: Final = PorterStemmer()
 13  _lemmatizer: Final = WordNetLemmatizer()
 14  ENTITIES: Final = (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&nbsp;", " "))
 15
 16
 17  def _strip_tags(text: str) -> str:
 18      """Replace each <...> span (at least one character inside) with a space."""
 19      out, pos = [], 0
 20      while True:
 21          start = text.find("<", pos)
 22          if start == -1:
 23              break
 24          end = text.find(">", start + 1)
 25          if end == -1:
 26              break
 27          if end == start + 1:
 28              out.append(text[pos:start + 1])
 29              pos = start + 1
 30              continue
 31          out.append(text[pos:start])
 32          out.append(" ")
 33          pos = end + 1
 34      out.append(text[pos:])
 35      return "".join(out)
 36
 37
 38  def _numeric_entities(text: str) -> str:
 39      """Replace every &#<digits>; with a space."""
 40      out, pos = [], 0
 41      while True:
 42          start = text.find("&#", pos)
 43          if start == -1:
 44              break
 45          end = start + 2
 46          while end < len(text) and text[end].isdecimal():
 47              end += 1
 48          if end == start + 2 or end >= len(text) or text[end] != ";":
 49              out.append(text[pos:start + 2])
 50              pos = start + 2
 51              continue
 52          out.append(text[pos:start])
 53          out.append(" ")
 54          pos = end + 1
 55      out.append(text[pos:])
 56      return "".join(out)
 57
 58
 59  @lru_cache(maxsize=None)
 60  def _stem(word: str) -> str:
 61      return _stemmer.stem(word)
 62
 63
 64  @lru_cache(maxsize=None)
 65  def _lemma(word: str) -> str:
 66      for pos in ("v", "n"):
 67          lemma = _lemmatizer.lemmatize(word, pos=pos)
 68          if lemma != word:
 69              return lemma
 70      return word
 71
 72
 73  def tag_clean(text: str) -> str:
 74      text = _strip_tags(text)
 75      for entity, char in ENTITIES:
 76          text = text.replace(entity, char)
 77      return _numeric_entities(text)
 78
 79
 80  def normalize(text: str) -> str:
 81      """Lowercase tokens made of letters and digits, keeping only tokens that contain a letter."""
 82      return " ".join(
 83          t for t in _TOKENS.tokenize(text.lower()) if any(c.isalpha() for c in t)
 84      )
 85
 86
 87  def remove_stopwords(text: str) -> str:
 88      return " ".join(w for w in text.split() if w not in STOPWORDS)
 89
 90
 91  def stem(text: str) -> str:
 92      return " ".join(_stem(w) for w in text.split())
 93
 94
 95  def lemmatize(text: str) -> str:
 96      return " ".join(_lemma(w) for w in text.split())
 97
 98
 99  STAGES: Final[dict[str, Callable[[str], str]]] = {
100      "tag_clean": tag_clean,
101      "normalize": normalize,
102      "stopwords": remove_stopwords,
103      "stem": stem,
104      "lemmatize": lemmatize,
105  }
106
107
108  def run_pipeline(text: str, steps: list[str]) -> list[str]:
109      for step in steps:
110          text = STAGES[step](text)
111      return text.split()
```

**Line-by-line notes**

| Lines | Explanation |
|---|---|
| 1 | Lazy annotations. |
| 3 | `lru_cache` memoizes stem/lemma results, which matters on a 21k-document corpus. |
| 4 | `Callable` and `Final` type the stage table and constants. |
| 6 | NLTK's English stopword list is loaded **at import time**. If the `stopwords` corpus is missing, importing `app.nlp` fails. |
| 7 | Porter stemmer and WordNet lemmatizer classes. |
| 8 | `RegexpTokenizer` with the pattern `[a-z0-9]+`. |
| 10 | Freeze the stopword list into a set for O(1) membership tests. |
| 11 | One reusable tokenizer instance. |
| 12–13 | One reusable stemmer and lemmatizer instance. |
| 14 | Named HTML entities decoded by `tag_clean`. The order matters: `&amp;` is replaced before the others, so `&amp;lt;` becomes `&lt;` and then `<`. |
| 17 | `_strip_tags` removes angle-bracket spans manually. |
| 18 | The docstring clarifies that a span must contain at least one character (`<...>`), so `<>` is not treated as a tag. |
| 19 | `out` collects chunks; `pos` is the current read position. |
| 20 | Loop until no more `<` is found. |
| 21 | Find the next `<`. |
| 22–23 | No more `<` → stop. |
| 24 | Find the next `>` after the `<`. |
| 25–26 | No closing `>` → stop; the rest is copied verbatim at line 34. |
| 27–30 | Special case `<>`: copy through the `<`, advance one character, and continue. This preserves `<>` instead of swallowing it as an empty tag. |
| 31 | Copy the text before the tag. |
| 32 | Replace the whole tag with a single space, preventing adjacent words from merging. |
| 33 | Advance past the `>`. |
| 34 | Append whatever remains after the last tag. |
| 35 | Join the chunks. |
| 38 | `_numeric_entities` removes numeric character references such as `&#2;` and `&#31;`. |
| 39 | The docstring states the pattern: `&#<digits>;`. |
| 40 | `out` and `pos` as above. |
| 41 | Loop over `&#` occurrences. |
| 42 | Find the next `&#`. |
| 43–44 | None left → stop. |
| 45 | `end` starts just after `&#`. |
| 46–47 | Consume decimal digits. `str.isdecimal()` accepts Unicode decimal digits, not just ASCII. |
| 48 | Malformed if there are no digits, the string ends, or the next character is not `;`. |
| 49–51 | Copy through the `&#` and continue searching after it, leaving the malformed sequence in the text. |
| 52 | Copy the text before the entity. |
| 53 | Replace the entity with a space. |
| 54 | Advance past the `;`. |
| 55–56 | Append the tail and join. |
| 59–61 | `_stem` memoizes the Porter stemmer. The cache is unbounded; the vocabulary is finite, so this is acceptable for a long-running process. |
| 64–70 | `_lemma` tries verb part-of-speech first, then noun. It returns the first result that differs from the input; if neither changes the word, it returns the word unchanged. This is a simple, deterministic disambiguation, not a full POS tagger. |
| 73–77 | `tag_clean` is the composed stage: strip tags, decode named entities, then remove numeric entities. |
| 74 | Tag stripping happens **before** entity decoding. As a result, an encoded tag such as `&lt;SRD>` survives tag stripping, becomes `<SRD>` after decoding, and is then reduced to the token `srd` by `normalize` (angle brackets are not in `[a-z0-9]`). |
| 75–76 | Decode each named entity in order. |
| 77 | Remove numeric references last. |
| 80–84 | `normalize` lowercases the text, tokenizes runs of ASCII letters/digits, and drops tokens with no letter at all (pure numbers such as `1987` or `155`). The result is a space-joined string. |
| 87–88 | `remove_stopwords` splits on whitespace and keeps words not in the NLTK English set. |
| 91–92 | `stem` applies the memoized Porter stemmer to each whitespace-separated token. |
| 95–96 | `lemmatize` applies the memoized WordNet lemmatizer to each token. |
| 99–105 | `STAGES` is the single source of truth for valid stage keys. `main.generate` validates requested steps against this dictionary, and `run_pipeline` indexes into it. |
| 108–111 | `run_pipeline` applies each stage in the caller-provided order and returns `text.split()`. If `steps` is empty, it returns the raw whitespace-split text, tags and punctuation included. |

### 5.3 Examples

Starting from the first Reuters record:

```text
&#2;
<TITLE>BAHIA COCOA REVIEW</TITLE>
<DATELINE>    SALVADOR, Feb 26 - </DATELINE><BODY>Showers continued ...</BODY>
```

| Stage | Result (abridged) |
|---|---|
| `tag_clean` | `  BAHIA COCOA REVIEW     SALVADOR, Feb 26 -   Showers continued ...` |
| `normalize` | `bahia cocoa review salvador feb 26 showers continued ...` (the `26` is dropped because it has no letter) |
| `stopwords` | `bahia cocoa review salvador feb showers continued ...` |
| `stem` | `bahia cocoa review salvador feb shower continu ...` |
| `lemmatize` | `bahia cocoa review salvador feb shower continue ...` |

The exact output depends on the order and on NLTK's data. Stemming and lemmatization
are usually alternatives, not both, but the UI allows both.

### 5.4 Important consequences

- **Query preprocessing is not separate code.** `Searcher` calls
  `nlp.run_pipeline(query, self.steps)` with the steps stored in the index manifest.
  Change the steps during generation and the query behavior changes with the index.
- **Missing NLTK data is a runtime failure.** `stopwords` fails at import; `wordnet`
  fails the first time `lemmatize` runs. Download both before generating or searching.
- **Pure numbers are discarded** by `normalize`, so years, prices, and quantities do
  not become searchable terms unless they contain a letter (for example, `100k` keeps
  its `k`).
- **Empty step lists are legal but rarely useful.** The admin UI lets you uncheck every
  stage; the resulting index is built from raw whitespace tokens.
- **The stage functions are pure string transforms.** They do not know about documents
  or vocabulary; all corpus-level decisions happen in `indexing.py`.

## 6. Feature 3 — Index construction (`app/indexing.py`)

### 6.1 The four models

All models start from a **document × term count matrix** `c`, where `c[d, t]` is the
number of times term `t` occurs in document `d`.

| Model | Definition | Intuition |
|---|---|---|
| `F` | `c[d, t]` | Raw frequency: longer documents naturally have larger values |
| `TF` | `c[d, t] / max_t(c[d, t])` | Normalize by the document's most frequent term, so every document's largest value is 1 |
| `IDF` | `ln(N / df(t))` at every position where `t` occurs | Rare terms get larger weights; the matrix is 2-D so it can be stored like the others |
| `TFIDF` | `TF[d, t] * IDF[t]`, zero-IDF entries removed | Combines local frequency with global rarity |

`N` is the number of documents and `df(t)` is the number of documents containing `t`.
The IDF is **unsmoothed**: `ln(N/df)`, not `ln((N+1)/(df+1)) + 1`.

### 6.2 The three representations

| Representation | Shape | Meaning |
|---|---|---|
| `docs_terms` | documents × terms | One row per document; the natural form for scoring a query |
| `terms_docs` | terms × documents | Transpose; one row per term |
| `inverted` | postings | For each term, a list of documents and weights |

The first two are SciPy CSR matrices. The third is a `Postings` named tuple of three
NumPy arrays that mirror the CSR arrays of the transposed matrix.

### 6.3 Why CSR?

A Reuters document contains a small fraction of the 32,650-term vocabulary. A dense
21,578 × 32,650 matrix would need about 5.6 GB for `float64` values. CSR stores only
non-zero entries plus one offset per row, which is why the whole index fits in about
154 MB on disk and a few hundred MB in memory.

### 6.4 Line-by-line walkthrough

```python
# app/indexing.py
  1  from __future__ import annotations
  2
  3  from typing import Mapping, NamedTuple, Sequence
  4
  5  import numpy as np
  6  from scipy import sparse
  7
  8  Matrix = sparse.csr_matrix
  9
 10
 11  class Postings(NamedTuple):
 12      """Inverted list as NumPy arrays: for term t, doc_index[indptr[t]:indptr[t+1]]
 13      are its documents and weights[...] their weights."""
 14      indptr: np.ndarray
 15      doc_index: np.ndarray
 16      weights: np.ndarray
 17
 18
 19  # --- preparation ---------------------------------------------------------
 20
 21  def vocabulary(token_lists: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
 22      return tuple(sorted({t for toks in token_lists.values() for t in toks}))
 23
 24
 25  def counts(token_lists: Mapping[str, Sequence[str]], vocab: tuple[str, ...]) -> Matrix:
 26      """Documents x terms matrix of raw occurrence counts (rows follow token_lists order)."""
 27      term_id = {t: i for i, t in enumerate(vocab)}
 28      n_docs = len(token_lists)
 29      lengths = np.fromiter((len(toks) for toks in token_lists.values()), dtype=np.int64, count=n_docs)
 30      total = int(lengths.sum())
 31      cols = np.fromiter((term_id[t] for toks in token_lists.values() for t in toks),
 32                         dtype=np.int32, count=total)
 33      rows = np.repeat(np.arange(n_docs, dtype=np.int32), lengths)
 34      return sparse.csr_matrix((np.ones(total, dtype=np.float64), (rows, cols)),
 35                               shape=(n_docs, len(vocab)))
 36
 37
 38  # --- the four models ------------------------------------------------------
 39
 40  def F(c: Matrix) -> Matrix:
 41      """Raw frequency: the count of each term in each document."""
 42      return c.copy()
 43
 44
 45  def TF(c: Matrix) -> Matrix:
 46      """Term frequency normalised by the most frequent term of each document."""
 47      row_max = np.asarray(c.max(axis=1).todense()).ravel()
 48      row_max[row_max == 0] = 1.0                       # empty documents have no entries
 49      out = c.copy()
 50      out.data = c.data / np.repeat(row_max, np.diff(c.indptr))
 51      return out
 52
 53
 54  def IDF(c: Matrix) -> np.ndarray:
 55      """Inverse document frequency per term, natural log, unsmoothed: ln(N / df).
 56      Returns a 1-D array with one value per vocabulary term."""
 57      n_docs = c.shape[0]
 58      df = np.bincount(c.indices, minlength=c.shape[1])
 59      idf = np.zeros(c.shape[1], dtype=np.float64)
 60      present = df > 0
 61      idf[present] = np.log(n_docs / df[present])
 62      return idf
 63
 64
 65  def IDF_matrix(c: Matrix, idf: np.ndarray) -> Matrix:
 66      """Documents x terms matrix holding IDF(t) at each position where term t occurs.
 67      This is the 2-D form of the IDF model, so it can be stored like the others."""
 68      out = c.copy()
 69      out.data = idf[c.indices]
 70      out.eliminate_zeros()
 71      return out
 72
 73
 74  def TFIDF(tf: Matrix, idf: np.ndarray) -> Matrix:
 75      """TF multiplied by IDF. Terms with IDF 0 are removed."""
 76      out = tf.copy()
 77      out.data = tf.data * idf[tf.indices]
 78      out.eliminate_zeros()
 79      return out
 80
 81
 82  # --- the three representations -------------------------------------------
 83
 84  def docs_terms(m: Matrix) -> Matrix:
 85      """Documents x terms."""
 86      return m.tocsr()
 87
 88
 89  def terms_docs(m: Matrix) -> Matrix:
 90      """Terms x documents (transpose, stored row-major by term)."""
 91      return m.T.tocsr()
 92
 93
 94  def inverted(m: Matrix) -> Postings:
 95      """Inverted list (posting lists). Shares its arrays with terms_docs(m)."""
 96      td = terms_docs(m)
 97      return Postings(td.indptr, td.indices, td.data)
 98
 99
100  # --- memory --------------------------------------------------------------
101
102  def csr_bytes(m: Matrix) -> int:
103      return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
104
105
106  def postings_bytes(p: Postings) -> int:
107      return p.indptr.nbytes + p.doc_index.nbytes + p.weights.nbytes
108
109
110  # --- the four models ------------------------------------------------------
111
112  def build_tables(token_lists: Mapping[str, Sequence[str]]):
113      """Return (doc_ids, vocab, idf, tables). tables maps model -> representation -> object."""
114      doc_ids = tuple(token_lists)
115      vocab = vocabulary(token_lists)
116      c = counts(token_lists, vocab)
117      idf = IDF(c)
118      tf = TF(c)
119      tables = {
120          "F": _three(F(c)),
121          "TF": _three(tf),
122          "IDF": _three(IDF_matrix(c, idf)),
123          "TFIDF": _three(TFIDF(tf, idf)),
124      }
125      return doc_ids, vocab, idf, tables
126
127
128  def _three(m: Matrix) -> dict[str, object]:
129      return {"docs_terms": docs_terms(m), "terms_docs": terms_docs(m), "inverted": inverted(m)}
```

**Line-by-line notes**

| Lines | Explanation |
|---|---|
| 1 | Lazy annotations. |
| 3 | Typing helpers for mappings, the postings tuple, and sequences. |
| 5 | NumPy for arrays and vectorized math. |
| 6 | SciPy sparse matrices. |
| 8 | `Matrix` is a convenient alias for `scipy.sparse.csr_matrix`. |
| 11–16 | `Postings` documents the inverted-list layout: term `t` owns the slice `doc_index[indptr[t]:indptr[t+1]]`, and the parallel slice in `weights` holds the weights. This is exactly the CSR row layout of the terms×documents matrix. |
| 21–22 | `vocabulary` collects every distinct token from every document and sorts it. Sorting makes term IDs deterministic across runs and independent of dictionary iteration order. |
| 25–26 | `counts` builds the document×term raw-count matrix. The docstring notes that row order follows `token_lists` insertion order. |
| 27 | Map each term to its vocabulary column. |
| 28 | Number of documents. |
| 29 | `lengths[d]` is the number of tokens in document `d`. |
| 30 | Total tokens across the corpus; used to preallocate arrays. |
| 31–32 | Flatten every token to its column ID. The generator walks documents in order and tokens in order, so the resulting `cols` aligns with `rows`. |
| 33 | `np.repeat` expands each document index by that document's token count. |
| 34–35 | Construct CSR from coordinate-style `(data, (row, col))`. SciPy sums duplicate `(row, col)` pairs, so repeated tokens become counts. |
| 40–42 | `F` is a defensive copy of the count matrix; callers can mutate the result without touching `c`. |
| 45–46 | `TF` normalizes each document by its maximum term count. |
| 47 | `c.max(axis=1)` returns a sparse column matrix of row maxima; `.todense()` and `np.asarray(...).ravel()` turn it into a 1-D array. |
| 48 | Documents with no tokens have a maximum of 0; replace it with 1 to avoid division by zero. They have no stored entries anyway. |
| 49 | Copy the count matrix. |
| 50 | `np.diff(c.indptr)` gives the number of stored entries in each row. `np.repeat(row_max, ...)` expands the per-row maxima to one value per stored entry, so every entry is divided by its own document's maximum. |
| 51 | Return the normalized matrix. |
| 54–56 | `IDF` computes one value per vocabulary term. The docstring emphasizes natural log and no smoothing. |
| 57 | `N`, the number of documents. |
| 58 | `c.indices` contains one column ID per stored entry. Because `counts` has exactly one entry per (document, term) pair, `np.bincount` over these IDs gives the document frequency `df(t)`. `minlength` keeps the array as long as the vocabulary even when high-numbered terms never occur. |
| 59 | Allocate an IDF array initialized to zero. |
| 60 | `present` marks terms with `df > 0`. |
| 61 | `idf[t] = ln(N / df[t])`. A term in every document gets `ln(1) = 0`; a term in one of 21,578 documents gets `ln(21578) ≈ 9.98`. |
| 62 | Return the vector. |
| 65–67 | `IDF_matrix` turns the 1-D IDF vector into a 2-D document×term matrix so it can be stored and displayed like the other models. |
| 68 | Copy the count matrix. |
| 69 | Replace every stored count with the IDF of its term. The value is the same for every occurrence of a term in every document; this model does not multiply by term frequency. |
| 70 | Remove explicit zeros (terms with IDF 0, i.e. terms in every document). Without this, the matrix would store meaningless zeros. |
| 71 | Return the matrix. |
| 74–75 | `TFIDF` multiplies the TF matrix by the per-term IDF. |
| 76 | Copy the TF matrix. |
| 77 | `tf.data * idf[tf.indices]` multiplies each stored TF value by its term's IDF. |
| 78 | Drop entries whose IDF is zero. A term that appears in every document has IDF 0 and therefore disappears from the TFIDF model. |
| 79 | Return the matrix. |
| 84–86 | `docs_terms` ensures the matrix is CSR. The input already is, so this is effectively a no-op/cheap conversion. |
| 89–91 | `terms_docs` transposes and converts back to CSR, giving one row per term. |
| 94–97 | `inverted` wraps the CSR arrays of a terms×documents matrix as `Postings`. The docstring says it shares arrays with `terms_docs(m)`: that is true of the local `td`, but `_three` calls `terms_docs(m)` separately for the stored `terms_docs` entry, so the two stored representations do **not** share arrays in a freshly built table. After `load_index`, they are loaded from separate files and definitely do not share. |
| 102–103 | `csr_bytes` reports the memory used by the three CSR arrays. It is a utility; `main.py` computes its own `bytes` value for the table listing. |
| 106–107 | `postings_bytes` reports the memory used by the three postings arrays. |
| 112–113 | `build_tables` is the public pipeline: token lists in, `(doc_ids, vocab, idf, tables)` out. |
| 114 | `doc_ids` is a tuple of the dictionary keys, preserving corpus order. This order defines the row order of every `docs_terms` matrix. |
| 115 | Build the sorted vocabulary. |
| 116 | Build the raw count matrix once and reuse it for all models. |
| 117 | Compute the IDF vector once. |
| 118 | Compute TF once. |
| 119–124 | Build all four models, each expanded into its three representations. `_three` calls `docs_terms`, `terms_docs`, and `inverted` for every model. |
| 125 | Return the four values. |
| 128–129 | `_three` is the 4×3 expansion helper. Every model produces the same three representations. |

### 6.5 Worked example

Suppose the vocabulary is `("apple", "banana", "cherry")` and one document contains
`["apple", "apple", "banana"]`.

- `F` row: `[2, 1, 0]`
- `TF` row: `[2/2, 1/2, 0] = [1.0, 0.5, 0]`
- If `apple` appears in 10 of 100 documents, `IDF[apple] = ln(100/10) = 2.302585`
- `IDF` row: `[2.302585, IDF[banana], 0]`
- `TFIDF` row: `[1.0 * 2.302585, 0.5 * IDF[banana], 0]`

The zero entries are not stored in CSR. For `IDF` and `TFIDF`, terms with IDF 0 are
removed entirely by `eliminate_zeros()`.

### 6.6 The "12 tables"

`build_tables` returns a nested mapping:

```text
tables["F"]["docs_terms"]      tables["F"]["terms_docs"]      tables["F"]["inverted"]
tables["TF"]["docs_terms"]     tables["TF"]["terms_docs"]     tables["TF"]["inverted"]
tables["IDF"]["docs_terms"]    tables["IDF"]["terms_docs"]    tables["IDF"]["inverted"]
tables["TFIDF"]["docs_terms"]  tables["TFIDF"]["terms_docs"]  tables["TFIDF"]["inverted"]
```

That is 4 models × 3 representations = 12 tables. The admin UI's `ALL_TABLES` is built
from the same two lists, and `_generate` in `main.py` hardcodes the phrase
"Building the 12 tables". If you add a model or representation, update the backend
constants, the Pydantic `Literal`s, the UI lists, and that stage string.

---

## 7. Feature 4 — Index persistence (`app/storage.py`)

### 7.1 What the feature does

`storage.py` owns the on-disk format. It writes a complete index into a staging
directory, then swaps it into place, and it validates the format/version and matrix
shapes when loading. The format is versioned so an old index is rejected cleanly
instead of being misread.

### 7.2 On-disk layout (format v2)

```text
data/indexes/
├── manifest.json          # format, version, timestamp, counts, steps, lists, compression
├── vocab.json             # JSON array of terms, sorted
├── doc_ids.json           # JSON array of NEWIDs, in corpus order
├── idf.npy                # float64 array, one value per term
├── F/
│   ├── docs_terms.npz     # CSR, documents × terms
│   ├── terms_docs.npz     # CSR, terms × documents
│   └── inverted.npz       # indptr, doc_index, weights arrays
├── TF/...
├── IDF/...
└── TFIDF/...
```

The checked-in manifest describes: format `reuters-ir-index`, version `2`,
21,578 documents, 32,650 terms, steps
`["tag_clean", "normalize", "stopwords", "stem", "lemmatize"]`, all four models, all
three representations, and `compressed: false`.

### 7.3 Line-by-line walkthrough

```python
# app/storage.py
  1  from __future__ import annotations
  2
  3  import json
  4  import os
  5  import shutil
  6  import uuid
  7  from datetime import datetime, timezone
  8  from pathlib import Path
  9  from typing import Final, Mapping, NamedTuple, Sequence
 10
 11  import numpy as np
 12  from scipy import sparse
 13
 14  from app.indexing import Postings
 15
 16  ROOT: Final[Path] = Path(__file__).resolve().parents[1]
 17  INDEX_DIR: Final[Path] = ROOT / "data" / "indexes"
 18
 19  FORMAT: Final = "reuters-ir-index"
 20  VERSION: Final = 2
 21  MODELS: Final = ("F", "TF", "IDF", "TFIDF")
 22  REPRESENTATIONS: Final = ("docs_terms", "terms_docs", "inverted")
 23
 24
 25  class IndexFormatError(ValueError):
 26      """The files on disk do not form a valid index of the expected format."""
 27
 28
 29  class LoadedIndex(NamedTuple):
 30      manifest: dict
 31      doc_ids: tuple[str, ...]
 32      vocab: tuple[str, ...]
 33      idf: np.ndarray
 34      tables: Mapping[str, Mapping[str, object]]
 35
 36
 37  def save_index(
 38      tables: Mapping[str, Mapping[str, object]],
 39      doc_ids: Sequence[str],
 40      vocab: Sequence[str],
 41      idf: np.ndarray,
 42      steps: Sequence[str],
 43      index_dir: Path = INDEX_DIR,
 44      compressed: bool = False,
 45  ) -> Path:
 46      """Write the whole index, then swap it into place. A failed save leaves the old index intact."""
 47      index_dir = Path(index_dir)
 48      index_dir.parent.mkdir(parents=True, exist_ok=True)
 49      staging = index_dir.with_name(f"{index_dir.name}.staging-{uuid.uuid4().hex}")
 50      staging.mkdir()
 51      try:
 52          for model in MODELS:
 53              folder = staging / model
 54              folder.mkdir()
 55              reps = tables[model]
 56              _save_sparse(folder / "docs_terms.npz", reps["docs_terms"], compressed)
 57              _save_sparse(folder / "terms_docs.npz", reps["terms_docs"], compressed)
 58              _save_postings(folder / "inverted.npz", reps["inverted"], compressed)
 59
 60          np.save(staging / "idf.npy", np.asarray(idf, dtype=np.float64))
 61          _write_json(staging / "vocab.json", list(vocab))
 62          _write_json(staging / "doc_ids.json", list(doc_ids))
 63          _write_json(staging / "manifest.json", {
 64              "format": FORMAT,
 65              "version": VERSION,
 66              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
 67              "document_count": len(doc_ids),
 68              "vocabulary_size": len(vocab),
 69              "preprocessing": {"steps": list(steps)},
 70              "models": list(MODELS),
 71              "representations": list(REPRESENTATIONS),
 72              "compressed": compressed,
 73          })
 74          _swap_in(staging, index_dir)
 75      except BaseException:
 76          shutil.rmtree(staging, ignore_errors=True)
 77          raise
 78      return index_dir
 79
 80
 81  def load_index(index_dir: Path = INDEX_DIR) -> LoadedIndex:
 82      index_dir = Path(index_dir)
 83      manifest = _read_json(index_dir / "manifest.json")
 84      if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
 85          raise IndexFormatError(f"{index_dir}: not a {FORMAT} v{VERSION} index")
 86
 87      vocab = tuple(_read_json(index_dir / "vocab.json"))
 88      doc_ids = tuple(_read_json(index_dir / "doc_ids.json"))
 89      idf = np.load(index_dir / "idf.npy")
 90
 91      tables: dict[str, dict[str, object]] = {}
 92      for model in MODELS:
 93          folder = index_dir / model
 94          tables[model] = {
 95              "docs_terms": sparse.load_npz(folder / "docs_terms.npz").tocsr(),
 96              "terms_docs": sparse.load_npz(folder / "terms_docs.npz").tocsr(),
 97              "inverted": _load_postings(folder / "inverted.npz"),
 98          }
 99
100      _check_shapes(len(doc_ids), len(vocab), idf, tables)
101      return LoadedIndex(manifest, doc_ids, vocab, idf, tables)
102
103
104  # --- helpers ----------------------------------------------------------------
105
106  def _save_sparse(path: Path, m: sparse.csr_matrix, compressed: bool) -> None:
107      sparse.save_npz(path, m, compressed=compressed)
108
109
110  def _save_postings(path: Path, p: Postings, compressed: bool) -> None:
111      saver = np.savez_compressed if compressed else np.savez
112      saver(path, indptr=p.indptr, doc_index=p.doc_index, weights=p.weights)
113
114
115  def _load_postings(path: Path) -> Postings:
116      with np.load(path) as z:
117          return Postings(z["indptr"], z["doc_index"], z["weights"])
118
119
120  def _check_shapes(n_docs, n_terms, idf, tables) -> None:
121      if idf.shape != (n_terms,):
122          raise IndexFormatError(f"idf has shape {idf.shape}, expected ({n_terms},)")
123      for model, reps in tables.items():
124          if reps["docs_terms"].shape != (n_docs, n_terms):
125              raise IndexFormatError(f"{model}/docs_terms shape {reps['docs_terms'].shape}")
126          if reps["terms_docs"].shape != (n_terms, n_docs):
127              raise IndexFormatError(f"{model}/terms_docs shape {reps['terms_docs'].shape}")
128          if len(reps["inverted"].indptr) != n_terms + 1:
129              raise IndexFormatError(f"{model}/inverted has {len(reps['inverted'].indptr) - 1} terms")
130
131
132  def _swap_in(staging: Path, target: Path) -> None:
133      old = target.with_name(f"{target.name}.old")
134      if old.exists():
135          shutil.rmtree(old)
136      if target.exists():
137          os.replace(target, old)
138      os.replace(staging, target)
139      if old.exists():
140          shutil.rmtree(old)
141
142
143  def _write_json(path: Path, obj) -> None:
144      path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
145
146
147  def _read_json(path: Path):
148      return json.loads(path.read_text(encoding="utf-8"))
```

**Line-by-line notes**

| Lines | Explanation |
|---|---|
| 1 | Lazy annotations. |
| 3–6 | JSON, OS renames, directory removal, and unique staging names. |
| 7 | UTC timestamp for the manifest. |
| 8–9 | Paths and typing. |
| 11–12 | NumPy arrays and SciPy sparse I/O. |
| 14 | `Postings` is the shared inverted-list type from `indexing.py`. |
| 16 | Repository root, derived from the file location. |
| 17 | Default index directory. |
| 19–20 | Format name and version. Both are checked on load. |
| 21–22 | The canonical model and representation lists. These are the backend source of truth. |
| 25–26 | A dedicated exception for "this is not the index I expected". It subclasses `ValueError`, so callers can catch either. |
| 29–34 | `LoadedIndex` is the in-memory shape of a loaded index: manifest, ordered doc IDs, ordered vocabulary, IDF vector, and the nested tables. It is a `NamedTuple`, so it is immutable and tuple-like. |
| 37–45 | `save_index` takes the tables, IDs, vocabulary, IDF, steps, and optional directory/compression. `compressed=False` is the default, which is why the checked-in index is large. |
| 46 | The docstring states the key guarantee: a failed save leaves the old index intact. |
| 47 | Accept a `str` or `Path` for convenience. |
| 48 | Create `data/` if needed. |
| 49 | Build a unique staging directory name next to the target, e.g. `data/indexes.staging-<hex>`. |
| 50 | Create the staging directory. If this fails, the old index is untouched. |
| 51 | Begin the error-handling block. |
| 52–54 | For each model, create a subdirectory. |
| 55 | Fetch that model's three representations. |
| 56–58 | Write `docs_terms.npz`, `terms_docs.npz`, and `inverted.npz`. |
| 60 | Write the IDF vector as `float64`. |
| 61–62 | Write vocabulary and document IDs as JSON arrays. `list(...)` materializes tuples/sequences. |
| 63–73 | Write the manifest with format/version, UTC timestamp, counts, preprocessing steps, model/representation lists, and compression flag. |
| 74 | Atomically swap the staging directory into place. |
| 75–77 | On **any** exception (including `KeyboardInterrupt`/`SystemExit` because it catches `BaseException`), remove the staging directory and re-raise. The old index remains because the swap has not happened. |
| 78 | Return the index directory. |
| 81–82 | `load_index` accepts a directory, defaulting to `data/indexes`. |
| 83 | Read the manifest first; a missing file raises `FileNotFoundError`. |
| 84–85 | Reject any format/version mismatch with `IndexFormatError`. This is why bumping `VERSION` makes old indexes unreadable. |
| 87–89 | Load the vocabulary, document IDs, and IDF vector. |
| 91 | Prepare the nested table dictionary. |
| 92–98 | For each model, load the two CSR matrices and the postings arrays. `.tocsr()` normalizes the loaded matrix type. |
| 100 | Validate all shapes. |
| 101 | Return the immutable `LoadedIndex`. |
| 106–107 | `_save_sparse` delegates to SciPy. With `compressed=False`, `sparse.save_npz` writes an uncompressed `.npz`; with `True`, it uses zlib compression. |
| 110–112 | `_save_postings` chooses `np.savez_compressed` or `np.savez` and writes the three arrays under their names. |
| 115–117 | `_load_postings` opens the `.npz` as a context manager (so the file handle is closed) and reconstructs the `Postings` tuple. |
| 120–122 | `_check_shapes` first verifies that IDF has one value per term. |
| 123–129 | For each model, verify `docs_terms` is `(n_docs, n_terms)`, `terms_docs` is `(n_terms, n_docs)`, and the inverted `indptr` has `n_terms + 1` entries. |
| 132–140 | `_swap_in` implements the directory swap: remove a stale `.old`; move the current target to `.old`; move staging to the target; remove `.old`. |
| 143–144 | `_write_json` writes compact UTF-8 JSON without escaping non-ASCII characters. |
| 147–148 | `_read_json` reads and parses UTF-8 JSON. |

### 7.4 Why the staging swap matters

Writing files directly into `data/indexes` would leave a half-written index if the
process crashed or the disk filled up. The staging directory keeps the live index
untouched until every file has been written. The final `os.replace` calls are cheap
renames on the same filesystem.

There is still a tiny window between moving the old index to `.old` and moving the
staging index into place. If the process dies exactly there, `data/indexes` is missing
but `data/indexes.old` exists. A later save removes the stale `.old`; a manual recovery
would rename it back. This is a best-effort atomic swap, not a transactional filesystem.

### 7.5 Versioning rules

- Change `FORMAT` or `VERSION` whenever the directory layout, file names, array
  meanings, or manifest fields change.
- Regenerate the index after bumping either value.
- Old indexes are not migrated. `load_index` raises, `main.lifespan` catches it, and
  `/api/state` reports `index_error`; the admin page shows "Unreadable index".

---

## 8. Feature 5 — Similarity functions (`app/similarity.py`)

### 8.1 What the feature does

This module contains the pure numeric kernels used by search:

- L2 norms for cosine similarity
- a presence matrix for boolean matching and matched-term counts
- dot products
- cosine similarity with zero-denominator handling
- boolean OR/AND scores

It has no knowledge of HTTP, queries, or vocabulary strings; it only sees NumPy/SciPy
arrays.

### 8.2 Line-by-line walkthrough

```python
# app/similarity.py
 1  from __future__ import annotations
 2
 3  import numpy as np
 4  from scipy import sparse
 5
 6
 7  def doc_norms(D: sparse.csr_matrix) -> np.ndarray:
 8      """L2 norm of each row of D."""
 9      squared = D.multiply(D).sum(axis=1)
10      return np.sqrt(np.asarray(squared).ravel())
11
12
13  def presence(D: sparse.csr_matrix) -> sparse.csr_matrix:
14      """Copy of D with every stored value replaced by 1."""
15      P = D.copy()
16      P.data = np.ones_like(P.data)
17      return P
18
19
20  def dot_scores(D: sparse.csr_matrix, q: np.ndarray) -> np.ndarray:
21      """Scores for D @ q, where q is a dense vector of length V."""
22      return np.asarray(D @ q).ravel()
23
24
25  def cosine_scores(D: sparse.csr_matrix, q: np.ndarray, norms: np.ndarray) -> np.ndarray:
26      """Cosine similarity between every row of D and q, with 0 for zero denominators."""
27      dots = dot_scores(D, q)
28      qnorm = np.linalg.norm(q)
29      den = norms * qnorm
30      out = np.zeros_like(dots, dtype=np.float64)
31      np.divide(dots, den, out=out, where=den != 0.0)
32      np.clip(out, 0.0, 1.0, out=out)
33      return out
34
35
36  def boolean_scores(P: sparse.csr_matrix, q_ids: np.ndarray, mode: str) -> np.ndarray:
37      """OR/AND scores from a presence matrix and distinct query term ids."""
38      q_ids = np.asarray(q_ids, dtype=np.int64)
39      out = np.zeros(P.shape[0], dtype=np.float64)
40      if q_ids.size == 0:
41          return out
42
43      q = np.zeros(P.shape[1], dtype=np.float64)
44      q[q_ids] = 1.0
45      matched = np.rint(np.asarray(P @ q).ravel()).astype(np.int64)
46
47      if mode == "or":
48          has_match = matched > 0
49          out[has_match] = matched[has_match] / float(q_ids.size)
50          return out
51      if mode == "and":
52          return (matched == q_ids.size).astype(np.float64)
53      raise ValueError("Invalid boolean mode.")
```

**Line-by-line notes**

| Lines | Explanation |
|---|---|
| 1 | Lazy annotations. |
| 3 | NumPy. |
| 4 | SciPy sparse types (used for type hints). |
| 7–8 | `doc_norms` computes the L2 norm of each row. |
| 9 | `D.multiply(D)` is elementwise squaring of the sparse matrix; `sum(axis=1)` sums each row. |
| 10 | Convert the sparse column result to a dense 1-D array and take the square root. A row of all zeros gets norm 0. |
| 13–14 | `presence` converts a weighted matrix into a 0/1 matrix. |
| 15 | Copy so the original weights are not destroyed. |
| 16 | Replace every stored value with 1. The sparsity pattern (which documents contain which terms) is unchanged. |
| 20–22 | `dot_scores` computes `D @ q` and flattens the result. `q` is a dense vector of length `V`; the sparse×dense product is efficient. |
| 25–26 | `cosine_scores` computes cosine similarity per row. The docstring notes the zero-denominator policy. |
| 27 | Raw dot products. |
| 28 | Norm of the query vector. |
| 29 | Denominator for each document: its norm times the query norm. |
| 30 | Allocate an output array of zeros. |
| 31 | Divide only where the denominator is non-zero; rows with a zero norm keep 0. |
| 32 | Clip to `[0, 1]`. All weights are non-negative, so the true cosine is non-negative; clipping also absorbs tiny floating-point overshoots. |
| 33 | Return the scores. |
| 36–37 | `boolean_scores` implements OR/AND matching from the presence matrix. |
| 38 | Normalize the query term IDs to `int64`. |
| 39 | Allocate a zero score per document. |
| 40–41 | An empty query produces all zeros. |
| 43–44 | Build a dense 0/1 query vector with 1 at each distinct query term. |
| 45 | `P @ q` counts how many distinct query terms each document contains; `rint` guards against floating-point representation, and `astype(int64)` makes it an integer count. |
| 47–50 | OR mode: a document with at least one match gets `matched / number_of_query_terms`; others stay 0. |
| 51–52 | AND mode: a document gets 1 only if it contains **all** distinct query terms; otherwise 0. |
| 53 | Any other mode is a programming error. |

### 8.3 Formulas

For a document vector `d` and query vector `q`:

```text
dot(d, q)     = Σ_t d[t] * q[t]
||d||         = sqrt(Σ_t d[t]^2)
cosine(d, q)  = dot(d, q) / (||d|| * ||q||)
```

Boolean, with `Q` the set of distinct query terms:

```text
OR(d, Q)  = |{t ∈ Q : d[t] > 0}| / |Q|
AND(d, Q) = 1 if |{t ∈ Q : d[t] > 0}| = |Q| else 0
```

The OR score is a fraction in `(0, 1]`, not a raw count. The AND score is binary.

### 8.4 Numeric details

- All model weights are non-negative, so dot products and cosines are non-negative.
- `cosine_scores` clips to `[0, 1]`; a document with a zero norm gets 0, never NaN.
- `presence` preserves the sparsity pattern but replaces the values; it is used both
  for boolean scoring and for counting matched terms in every search mode.
- The kernels do not filter candidates; `Searcher.search` does that by keeping only
  scores `> 0`.

---

## 9. Feature 6 — Search engine (`app/search.py`)

### 9.1 What the feature does

`Searcher` turns a query string into a ranked list of documents:

1. Validate the requested model, function, boolean mode, and `top_k`.
2. Preprocess the query with the index's stored steps.
3. Map tokens to vocabulary IDs and count occurrences.
4. Build a query vector using the selected model's weighting.
5. Score every document with cosine, dot product, or boolean matching.
6. Count how many distinct query terms each document matches.
7. Keep documents with positive scores, apply a top-k threshold, and sort.
8. Return a JSON-ready dictionary with query tokens, unknown tokens, and results.

### 9.2 Line-by-line walkthrough

```python
# app/search.py
  1  from __future__ import annotations
  2
  3  from typing import Final
  4
  5  import numpy as np
  6
  7  from app import nlp
  8  from app.similarity import (
  9      boolean_scores,
 10      cosine_scores,
 11      doc_norms,
 12      dot_scores,
 13      presence,
 14  )
 15  from app.storage import LoadedIndex
 16
 17  MODELS: Final = ("F", "TF", "IDF", "TFIDF")
 18  FUNCTIONS: Final = ("cosine", "dot", "boolean")
 19  BOOLEAN_MODES: Final = ("or", "and")
 20  DEFAULT_TOP_K: Final = 10
 21  MAX_TOP_K: Final = 100
 22
 23  NO_VOCAB_MESSAGE: Final = (
 24      "No query term belongs to the vocabulary."
 25  )
 26
 27  NO_MATCH_MESSAGE: Final = "No documents match the query."
 28
 29
 30  class Searcher:
 31      def __init__(self, index: LoadedIndex):
 32          self.index = index
 33          self.doc_ids = index.doc_ids
 34          self.vocab = index.vocab
 35          self.idf = index.idf
 36          self.tables = index.tables
 37          self.steps = index.manifest.get("preprocessing", {}).get("steps", [])
 38          self.term_ids = {term: i for i, term in enumerate(self.vocab)}
 39          self.norms = {
 40              model: doc_norms(index.tables[model]["docs_terms"])
 41              for model in MODELS
 42          }
 43          self.presence = presence(index.tables["F"]["docs_terms"])
 44
 45      def search(
 46          self,
 47          query: str,
 48          model: str,
 49          function: str,
 50          top_k: int = DEFAULT_TOP_K,
 51          boolean_mode: str = "or",
 52      ) -> dict:
 53          if model not in MODELS:
 54              raise ValueError("Invalid model.")
 55          if function not in FUNCTIONS:
 56              raise ValueError("Invalid similarity function.")
 57          if boolean_mode not in BOOLEAN_MODES:
 58              raise ValueError("Invalid boolean mode.")
 59          if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
 60              raise ValueError(
 61                  f"Number of results must be between 1 and {MAX_TOP_K}."
 62              )
 63
 64          tokens = nlp.run_pipeline(query, self.steps)
 65          counts: dict[str, int] = {}
 66          unknown: list[str] = []
 67          unknown_seen: set[str] = set()
 68
 69          for token in tokens:
 70              term_id = self.term_ids.get(token)
 71              if term_id is None:
 72                  if token not in unknown_seen:
 73                      unknown_seen.add(token)
 74                      if len(unknown) < 20:
 75                          unknown.append(token)
 76                  continue
 77              counts[token] = counts.get(token, 0) + 1
 78
 79          query_terms = list(counts)
 80          common = {
 81              "model": model,
 82              "function": function,
 83              "boolean_mode": boolean_mode if function == "boolean" else None,
 84              "query_tokens": tokens,
 85              "query_terms": query_terms,
 86              "unknown_tokens": unknown,
 87          }
 88
 89          if not counts:
 90              common.update(
 91                  total_matches=0,
 92                  results=[],
 93                  message=NO_VOCAB_MESSAGE,
 94              )
 95              return common
 96
 97          cmax = max(counts.values())
 98          q_ids = np.fromiter(
 99              (self.term_ids[term] for term in query_terms),
100              dtype=np.int64,
101              count=len(query_terms),
102          )
103
104          if function == "boolean":
105              scores = boolean_scores(self.presence, q_ids, boolean_mode)
106          else:
107              q = np.zeros(len(self.vocab), dtype=np.float64)
108              for term, count in counts.items():
109                  term_id = self.term_ids[term]
110                  if model == "F":
111                      weight = float(count)
112                  elif model == "TF":
113                      weight = count / cmax
114                  elif model == "IDF":
115                      weight = float(self.idf[term_id])
116                  else:
117                      weight = (count / cmax) * float(self.idf[term_id])
118                  q[term_id] = weight
119
120              D = self.tables[model]["docs_terms"]
121              if function == "cosine":
122                  scores = cosine_scores(D, q, self.norms[model])
123              else:
124                  scores = dot_scores(D, q)
125
126          q_presence = np.zeros(len(self.vocab), dtype=np.float64)
127          q_presence[q_ids] = 1.0
128          matched = np.rint(
129              np.asarray(self.presence @ q_presence).ravel()
130          ).astype(np.int64)
131
132          candidates = np.flatnonzero(scores > 0.0)
133          total_matches = int(candidates.size)
134
135          if total_matches == 0:
136              common.update(
137                  total_matches=0,
138                  results=[],
139                  message=NO_MATCH_MESSAGE,
140              )
141              return common
142
143          if total_matches > top_k:
144              kth = total_matches - top_k
145              cut = np.argpartition(scores[candidates], kth)[kth]
146              threshold = scores[candidates[cut]]
147              candidates = candidates[scores[candidates] >= threshold]
148
149          order = np.lexsort((
150              candidates,
151              -matched[candidates],
152              -scores[candidates],
153          ))
154          selected = candidates[order[:top_k]]
155
156          results = [
157              {
158                  "rank": rank,
159                  "doc_id": self.doc_ids[int(doc_id)],
160                  "score": round(float(scores[int(doc_id)]), 6),
161                  "matched": int(matched[int(doc_id)]),
162              }
163              for rank, doc_id in enumerate(selected.tolist(), 1)
164          ]
165
166          common.update(
167              total_matches=total_matches,
168              results=results,
169              message=None,
170          )
171          return common
```

**Line-by-line notes**

| Lines | Explanation |
|---|---|
| 1 | Lazy annotations. |
| 3 | `Final` for constants. |
| 5 | NumPy. |
| 7 | `nlp.run_pipeline` preprocesses the query. |
| 8–14 | The numeric kernels and norm/presence builders. |
| 15 | `LoadedIndex` is the input type. |
| 17–21 | Canonical search options and limits. `DEFAULT_TOP_K = 10`, `MAX_TOP_K = 100`. |
| 23–25 | Message used when no query token is in the vocabulary. |
| 27 | Message used when there are vocabulary terms but no document scores above zero. |
| 30–31 | `Searcher` is constructed from a `LoadedIndex`. |
| 32–36 | Keep references to the index and its parts. |
| 37 | Read the preprocessing steps from the manifest. A missing/old manifest yields an empty list. |
| 38 | Build a term→ID dictionary for O(1) query lookups. |
| 39–42 | Precompute L2 norms for every model's `docs_terms` matrix. This is done once per `Searcher`, not per query. |
| 43 | Precompute the presence matrix from the raw-frequency model. Presence is model-independent. |
| 45–52 | `search` signature: query, model, function, top-k, boolean mode. |
| 53–54 | Reject unknown models. |
| 55–56 | Reject unknown functions. |
| 57–58 | Reject unknown boolean modes **even when the function is not boolean**; the API always sends a valid mode. |
| 59–62 | Validate `top_k`: must be an `int`, not a `bool` (because `bool` is a subclass of `int`), and within `[1, 100]`. |
| 64 | Preprocess the query with the index's steps. |
| 65–67 | `counts` maps known query terms to frequencies; `unknown` collects up to 20 distinct unknown tokens; `unknown_seen` deduplicates. |
| 69–77 | For each token: look it up; if unknown, record once and continue; otherwise increment its count. |
| 79 | `query_terms` is the list of distinct known terms in first-occurrence order. |
| 80–87 | Build the response fields shared by every outcome. `boolean_mode` is reported only for boolean queries; otherwise it is `null`. |
| 89–95 | If no query token is known, return an empty result with the vocabulary message. |
| 97 | `cmax` is the maximum query-term frequency, used to normalize query TF exactly like document TF. |
| 98–102 | Build an integer array of distinct query term IDs. |
| 104–105 | Boolean scoring uses the presence matrix and the distinct query IDs. |
| 106–118 | Otherwise build a dense query vector of length `V`: `F` uses raw counts; `TF` uses `count / cmax`; `IDF` uses the term's IDF; `TFIDF` uses `(count / cmax) * IDF`. |
| 120 | Select the model's document×term matrix. |
| 121–124 | Cosine uses the precomputed norms; dot product does not need them. |
| 126–127 | Build a dense 0/1 query presence vector from the distinct query IDs. |
| 128–130 | `presence @ q_presence` counts how many distinct query terms each document contains; round and convert to integers. |
| 132 | Candidates are documents with a positive score. This excludes documents with no matching weighted term. |
| 133 | `total_matches` is the number of candidates, not the number of returned results. |
| 135–141 | If no document scores above zero, return the no-match message. |
| 143–147 | If there are more candidates than `top_k`, use `argpartition` to find the k-th largest score without fully sorting. `kth = total - top_k` is the index of the k-th largest in ascending order. The threshold is that score; all candidates with `score >= threshold` are kept. This can keep more than `top_k` candidates when scores tie at the threshold. |
| 149–153 | Sort the retained candidates with `np.lexsort`. The **last** key is primary: `-scores` (highest score first), then `-matched` (more matched terms first), then `candidates` (lower document index first). |
| 154 | Take the first `top_k` after sorting. |
| 156–164 | Build result dictionaries: 1-based rank, the NEWID from `doc_ids`, the score rounded to 6 decimals, and the matched-term count. |
| 166–171 | Attach `total_matches`, `results`, and `message=None` to the common fields and return. |

### 9.3 Result shape

A successful response looks like:

```json
{
  "model": "TFIDF",
  "function": "cosine",
  "boolean_mode": null,
  "query_tokens": ["oil", "price", "rise"],
  "query_terms": ["oil", "price", "rise"],
  "unknown_tokens": ["xyz"],
  "total_matches": 42,
  "results": [
    {
      "rank": 1,
      "doc_id": "1234",
      "score": 0.812345,
      "matched": 3
    }
  ],
  "message": null
}
```

`app/main.py` adds a `snippet` field to each result using the loaded corpus.

### 9.4 Ranking subtleties

- **Score first, then matched terms.** A document with a slightly higher score wins
  even if another document matches more distinct query terms. `matched` is a
  tie-breaker, not the primary key.
- **Ties at the cutoff.** The `argpartition` threshold keeps every candidate whose
  score equals the k-th score. The final `lexsort` + slice still returns at most
  `top_k`, so the extra candidates only affect which documents are considered before
  the final sort.
- **Boolean OR is score-ranked too.** The score is the fraction of distinct query
  terms present, so a document matching 3 of 3 terms scores 1.0 and one matching 1 of
  3 scores 0.333.
- **Boolean AND returns only full matches.** Its score is 1.0 for documents containing
  all distinct query terms, 0 otherwise. Documents with 0 are filtered out.
- **Zero-IDF terms can affect `matched` without affecting the score.** A term that
  appears in every document has IDF 0, so it contributes nothing to an IDF/TFIDF
  query vector. It still counts in `matched`, and in boolean mode it still counts as
  a match. This is a consequence of reusing `q_ids` for both scoring and matching.
- **Unknown tokens are ignored for scoring** but reported (up to 20 distinct tokens)
  so the UI can explain why a query returned little.
- **`total_matches` can exceed the number of returned results.** It is the number of
  documents with positive scores before the top-k cut.

### 9.5 Why precompute norms and presence?

`Searcher` is created when an index is loaded or generated (`_set_index` in
`main.py`). Computing 21,578 row norms for four models and one presence matrix once
per index is much cheaper than doing it on every query. The cost is memory: the norms
are four dense arrays of 21,578 floats (small), and the presence matrix has the same
sparsity pattern as the raw-frequency matrix (larger, but still sparse).

## 10. Feature 7 — Authentication, users, and sessions (`app/auth.py`)

### 10.1 What the feature does

`auth.py` is a self-contained authentication subsystem with no database and no
third-party auth library:

- A JSON user store with scrypt password hashes.
- A CLI to create, disable, delete, and inspect users.
- In-memory sessions whose cookie value is `token.signature`, where the signature is
  an HMAC-SHA256 of the token using `REUTERS_IR_SECRET`.
- Absolute 8-hour expiry, no sliding renewal.
- Role and account status re-read from the user store on every request.
- Session revocation through a per-user `session_version` and tombstones for deleted
  users.
- Login rate limiting per username and per client address.

### 10.2 User store schema

`data/auth/users.json` is a JSON object keyed by username:

```json
{
  "alice": {
    "role": "admin",
    "password_hash": "scrypt$16384$8$1$<salt-hex>$<hash-hex>",
    "session_version": 3,
    "disabled": false,
    "deleted": false
  }
}
```

- `role` is `admin` or `user`.
- `password_hash` is a self-describing scrypt string.
- `session_version` is incremented whenever sessions must be invalidated.
- `disabled` blocks login and invalidates existing sessions.
- `deleted` is a tombstone: the username can be reused later, but old tokens cannot be
  replayed because the new record gets a fresh `session_version`.

### 10.3 Line-by-line walkthrough

```python
# app/auth.py
  1  from __future__ import annotations
  2
  3  import argparse
  4  import getpass
  5  import hashlib
  6  import hmac
  7  import json
  8  import os
  9  import secrets
 10  import sys
 11  import threading
 12  import time
 13  from pathlib import Path
 14  from typing import Final
 15
 16  ROOT: Final[Path] = Path(__file__).resolve().parents[1]
 17  USERS_PATH: Final[Path] = ROOT / "data" / "auth" / "users.json"
 18  ROLES: Final = ("admin", "user")
 19
 20  SESSION_COOKIE: Final = "reuters_ir_session"
 21  SESSION_TTL: Final = 8 * 60 * 60
 22  COOKIE_SECURE: Final = (
 23      os.environ.get("REUTERS_IR_COOKIE_SECURE", "1") != "0"
 24  )
 25
 26  _SCRYPT_N: Final = 2**14
 27  _SCRYPT_R: Final = 8
 28  _SCRYPT_P: Final = 1
 29  _SCRYPT_DKLEN: Final = 32
 30
 31  RATE_LIMIT: Final = 5
 32  RATE_WINDOW: Final = 60.0
 33
 34  _SECRET = os.environ.get("REUTERS_IR_SECRET")
 35  if not _SECRET or len(_SECRET) < 32:
 36      raise RuntimeError(
 37          "REUTERS_IR_SECRET must be set to at least 32 characters. "
 38          "Set this environment variable before starting the application, "
 39          "for example: export REUTERS_IR_SECRET=\"$(python -c "
 40          "'import secrets; print(secrets.token_urlsafe(32))')\"."
 41      )
 42  SECRET: Final = _SECRET
 43
 44  _USERS_LOCK = threading.RLock()
 45  _SESSIONS_LOCK = threading.Lock()
 46  _RATE_LOCK = threading.Lock()
 47  _SESSIONS: dict[str, dict] = {}
 48  _FAILURES: dict[str, list[float]] = {}
 49  _ADDRESS_FAILURES: dict[str, list[float]] = {}
 50
 51  # The cache key is (mtime_ns, size). A missing file is cached under None.
 52  _USERS_CACHE: tuple[tuple[int, int] | None, dict] | None = None
 53
 54  _DUMMY_SALT = b"\x00" * 16
 55  _DUMMY_HASH = (
 56      f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_DUMMY_SALT.hex()}$"
 57      + hashlib.scrypt(
 58          b"dummy-password-value",
 59          salt=_DUMMY_SALT,
 60          n=_SCRYPT_N,
 61          r=_SCRYPT_R,
 62          p=_SCRYPT_P,
 63          dklen=_SCRYPT_DKLEN,
 64      ).hex()
 65  )
 66
 67
 68  def hash_password(password: str) -> str:
 69      """Hash a password with scrypt and a fresh 16-byte salt."""
 70      if not isinstance(password, str) or len(password) < 12:
 71          raise ValueError("Password must be at least 12 characters long.")
 72      salt = secrets.token_bytes(16)
 73      digest = hashlib.scrypt(
 74          password.encode("utf-8"),
 75          salt=salt,
 76          n=_SCRYPT_N,
 77          r=_SCRYPT_R,
 78          p=_SCRYPT_P,
 79          dklen=_SCRYPT_DKLEN,
 80      )
 81      return (
 82          f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}$"
 83          f"{salt.hex()}${digest.hex()}"
 84      )
 85
 86
 87  def verify_password(password: str, stored: str) -> bool:
 88      """Verify a password against a stored scrypt value; never raise."""
 89      try:
 90          parts = stored.split("$")
 91          if len(parts) != 6 or parts[0] != "scrypt":
 92              return False
 93          n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
 94          salt = bytes.fromhex(parts[4])
 95          expected = bytes.fromhex(parts[5])
 96          if len(expected) != _SCRYPT_DKLEN:
 97              return False
 98          digest = hashlib.scrypt(
 99              password.encode("utf-8"),
100              salt=salt,
101              n=n,
102              r=r,
103              p=p,
104              dklen=len(expected),
105          )
106          return hmac.compare_digest(digest, expected)
107      except Exception:
108          return False
109
110
111  def _users_file_key() -> tuple[int, int] | None:
112      try:
113          stat = USERS_PATH.stat()
114      except FileNotFoundError:
115          return None
116      return (stat.st_mtime_ns, stat.st_size)
117
118
119  def invalidate_users_cache() -> None:
120      """Drop the cached user store. Intended for tests and file watchers."""
121      global _USERS_CACHE
122      with _USERS_LOCK:
123          _USERS_CACHE = None
124
125
126  def load_users(*, use_cache: bool = True) -> dict:
127      """Load the user store, caching it by (mtime_ns, size).
128
129      A missing file means no users and is cached under the ``None`` key.
130      """
131      global _USERS_CACHE
132      with _USERS_LOCK:
133          key = _users_file_key()
134          if use_cache and _USERS_CACHE is not None and _USERS_CACHE[0] == key:
135              return _USERS_CACHE[1]
136
137          try:
138              raw = USERS_PATH.read_text(encoding="utf-8")
139          except FileNotFoundError:
140              data: dict = {}
141          else:
142              parsed = json.loads(raw)
143              if not isinstance(parsed, dict):
144                  raise ValueError("The user file is invalid.")
145              data = parsed
146
147          _USERS_CACHE = (key, data)
148          return data
149
150
151  def save_users(users: dict) -> None:
152      """Write the user store atomically to disk and refresh the cache."""
153      global _USERS_CACHE
154      with _USERS_LOCK:
155          USERS_PATH.parent.mkdir(parents=True, exist_ok=True)
156          temp = USERS_PATH.with_name(
157              f".{USERS_PATH.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
158          )
159          try:
160              temp.write_text(
161                  json.dumps(users, ensure_ascii=False, indent=2, sort_keys=True)
162                  + "\n",
163                  encoding="utf-8",
164              )
165              try:
166                  os.chmod(temp, 0o600)
167              except OSError:
168                  pass
169              os.replace(temp, USERS_PATH)
170              _USERS_CACHE = (_users_file_key(), users)
171          finally:
172              temp.unlink(missing_ok=True)
173
174
175  def _validate_username(username: str) -> None:
176      if not isinstance(username, str) or not 3 <= len(username) <= 32:
177          raise ValueError("Username must be between 3 and 32 characters.")
178      if not all(
179          c.isascii() and (c.isalnum() or c in "._-") for c in username
180      ):
181          raise ValueError(
182              "Username may contain only letters, digits, dots, dashes, "
183              "and underscores."
184          )
185
186
187  def _session_version(entry: dict) -> int:
188      value = entry.get("session_version", 0)
189      if isinstance(value, int) and not isinstance(value, bool):
190          return value
191      return 0
192
193
194  def _is_active(entry: object) -> bool:
195      return (
196          isinstance(entry, dict)
197          and not entry.get("deleted", False)
198          and not entry.get("disabled", False)
199          and entry.get("role") in ROLES
200      )
201
202
203  def _purge_user_sessions(username: str) -> None:
204      with _SESSIONS_LOCK:
205          tokens = [
206              token
207              for token, session in _SESSIONS.items()
208              if session.get("username") == username
209          ]
210          for token in tokens:
211              _SESSIONS.pop(token, None)
212
213
214  def create_user(username: str, password: str, role: str) -> None:
215      """Create a user, raising ValueError for invalid input or duplicates.
216
217      A deleted username may be reused; the new record gets a fresh session
218      version so tokens issued to the old account cannot be replayed.
219      """
220      _validate_username(username)
221      if role not in ROLES:
222          raise ValueError("Role must be 'admin' or 'user'.")
223      with _USERS_LOCK:
224          users = load_users(use_cache=False)
225          existing = users.get(username)
226          if isinstance(existing, dict) and not existing.get("deleted", False):
227              raise ValueError("Username already exists.")
228          previous = _session_version(existing) if isinstance(existing, dict) else 0
229          users[username] = {
230              "role": role,
231              "password_hash": hash_password(password),
232              "session_version": previous + 1,
233              "disabled": False,
234              "deleted": False,
235          }
236          save_users(users)
237
238
239  def authenticate(username: str, password: str) -> str | None:
240      """Return the role for valid credentials, otherwise None."""
241      users = load_users()
242      entry = users.get(username)
243      if isinstance(entry, dict) and isinstance(entry.get("password_hash"), str):
244          stored = entry["password_hash"]
245      else:
246          stored = _DUMMY_HASH
247
248      valid = verify_password(password, stored)
249      if not _is_active(entry) or not valid:
250          return None
251      return entry["role"]
252
253
254  def _update_user(username: str, update, *, bump: bool = True) -> dict:
255      with _USERS_LOCK:
256          users = load_users(use_cache=False)
257          entry = users.get(username)
258          if not _is_active(entry):
259              raise KeyError(username)
260          update(entry)
261          if bump:
262              entry["session_version"] = _session_version(entry) + 1
263          save_users(users)
264          updated = dict(entry)
265      if bump:
266          _purge_user_sessions(username)
267      return updated
268
269
270  def set_password(username: str, password: str) -> None:
271      """Set a user's password and invalidate every existing session."""
272      password_hash = hash_password(password)
273
274      def update(entry: dict) -> None:
275          entry["password_hash"] = password_hash
276
277      _update_user(username, update)
278
279
280  def set_role(username: str, role: str, *, revoke_sessions: bool = False) -> None:
281      """Change a user's role; the new role applies to existing sessions.
282
283      By default, changing a role does not invalidate sessions: authorization is
284      re-read from the store on every request, so a promotion applies immediately
285      and a demotion returns 403. Pass ``revoke_sessions=True`` to force a
286      re-login as well.
287      """
288      if role not in ROLES:
289          raise ValueError("Role must be 'admin' or 'user'.")
290
291      def update(entry: dict) -> None:
292          entry["role"] = role
293
294      _update_user(username, update, bump=revoke_sessions)
295
296
297  def disable_user(username: str) -> None:
298      """Disable a user and invalidate every existing session."""
299
300      def update(entry: dict) -> None:
301          entry["disabled"] = True
302
303      _update_user(username, update)
304
305
306  def enable_user(username: str) -> None:
307      """Enable a user and invalidate every existing session."""
308
309      def update(entry: dict) -> None:
310          entry["disabled"] = False
311
312      _update_user(username, update)
313
314
315  def logout_everywhere(username: str) -> None:
316      """Invalidate every session for a user without changing credentials."""
317
318      def update(entry: dict) -> None:
319          return None
320
321      _update_user(username, update)
322
323
324  def delete_user(username: str) -> None:
325      """Delete a user, keeping a tombstone that revokes all old sessions."""
326      with _USERS_LOCK:
327          users = load_users(use_cache=False)
328          entry = users.get(username)
329          if not isinstance(entry, dict) or entry.get("deleted", False):
330              raise KeyError(username)
331          users[username] = {
332              "role": "user",
333              "session_version": _session_version(entry) + 1,
334              "disabled": True,
335              "deleted": True,
336          }
337          save_users(users)
338      _purge_user_sessions(username)
339
340
341  def _sign(token: str) -> str:
342      return hmac.new(
343          SECRET.encode("utf-8"), token.encode("utf-8"), hashlib.sha256
344      ).hexdigest()
345
346
347  def create_session(username: str) -> str | None:
348      """Create an absolute-expiry session for an active user."""
349      users = load_users()
350      entry = users.get(username)
351      if not _is_active(entry):
352          return None
353      token = secrets.token_urlsafe(32)
354      now = time.time()
355      with _SESSIONS_LOCK:
356          _SESSIONS[token] = {
357              "username": username,
358              "session_version": _session_version(entry),
359              "expires": now + SESSION_TTL,
360          }
361      return f"{token}.{_sign(token)}"
362
363
364  def _token_from_cookie(cookie_value: str | None) -> str | None:
365      """Verify the signature in constant time, then return the token."""
366      if not isinstance(cookie_value, str):
367          return None
368      parts = cookie_value.split(".")
369      if len(parts) != 2 or not parts[0] or not parts[1]:
370          return None
371      token, signature = parts
372      if not hmac.compare_digest(_sign(token), signature):
373          return None
374      return token
375
376
377  def get_session(cookie_value: str | None) -> dict | None:
378      """Return the current user for a valid session, or None.
379
380      The role and session version come from the user store on every call. The
381      absolute expiry is set at login and is never extended here.
382      """
383      token = _token_from_cookie(cookie_value)
384      if token is None:
385          return None
386
387      now = time.time()
388      with _SESSIONS_LOCK:
389          session = _SESSIONS.get(token)
390          if session is None:
391              return None
392          if session["expires"] <= now:
393              _SESSIONS.pop(token, None)
394              return None
395          username = session["username"]
396          version = session["session_version"]
397          expires = session["expires"]
398
399      entry = load_users().get(username)
400      if (
401          not _is_active(entry)
402          or _session_version(entry) != version
403      ):
404          with _SESSIONS_LOCK:
405              _SESSIONS.pop(token, None)
406          return None
407
408      return {
409          "username": username,
410          "role": entry["role"],
411          "session_version": version,
412          "expires": expires,
413      }
414
415
416  def destroy_session(cookie_value: str | None) -> None:
417      token = _token_from_cookie(cookie_value)
418      if token is None:
419          return
420      with _SESSIONS_LOCK:
421          _SESSIONS.pop(token, None)
422
423
424  def _recent_failures(
425      failures: dict[str, list[float]], key: str, now: float
426  ) -> list[float]:
427      attempts = [t for t in failures.get(key, ()) if now - t < RATE_WINDOW]
428      if attempts:
429          failures[key] = attempts
430      else:
431          failures.pop(key, None)
432      return attempts
433
434
435  def _prune_failures(failures: dict[str, list[float]], now: float) -> None:
436      """Drop keys whose whole window has expired so the dict stays bounded."""
437      expired = [
438          key
439          for key, attempts in failures.items()
440          if not any(now - t < RATE_WINDOW for t in attempts)
441      ]
442      for key in expired:
443          failures.pop(key, None)
444
445
446  def is_rate_limited(username: str, address: str) -> bool:
447      """Return True when the username or the client address is locked out."""
448      now = time.time()
449      with _RATE_LOCK:
450          _prune_failures(_FAILURES, now)
451          _prune_failures(_ADDRESS_FAILURES, now)
452          return (
453              len(_recent_failures(_FAILURES, username, now)) >= RATE_LIMIT
454              or len(_recent_failures(_ADDRESS_FAILURES, address, now))
455              >= RATE_LIMIT
456          )
457
458
459  def record_failure(username: str, address: str) -> None:
460      """Record one failed login against both the username and the address."""
461      now = time.time()
462      with _RATE_LOCK:
463          _prune_failures(_FAILURES, now)
464          _prune_failures(_ADDRESS_FAILURES, now)
465          attempts = _recent_failures(_FAILURES, username, now)
466          attempts.append(now)
467          _FAILURES[username] = attempts
468          attempts = _recent_failures(_ADDRESS_FAILURES, address, now)
469          attempts.append(now)
470          _ADDRESS_FAILURES[address] = attempts
471
472
473  def clear_failures(username: str, address: str) -> None:
474      """Forget the failures for a username and an address after a success."""
475      with _RATE_LOCK:
476          _FAILURES.pop(username, None)
477          _ADDRESS_FAILURES.pop(address, None)
478
479
480  def _cli(argv: list[str] | None = None) -> int:
481      parser = argparse.ArgumentParser(description="Manage Reuters IR users.")
482      sub = parser.add_subparsers(dest="command", required=True)
483
484      create = sub.add_parser("create-user", help="Create a user.")
485      create.add_argument("username")
486      create.add_argument("--role", required=True, choices=ROLES)
487
488      role = sub.add_parser("set-role", help="Change a user's role.")
489      role.add_argument("username")
490      role.add_argument("--role", required=True, choices=ROLES)
491
492      password = sub.add_parser("set-password", help="Change a user's password.")
493      password.add_argument("username")
494
495      for name, help_text in (
496          ("disable-user", "Disable a user."),
497          ("enable-user", "Enable a user."),
498          ("delete-user", "Delete a user."),
499          ("logout-everywhere", "Invalidate every session for a user."),
500      ):
501          command = sub.add_parser(name, help=help_text)
502          command.add_argument("username")
503
504      sub.add_parser("list-users", help="List users.")
505
506      args = parser.parse_args(argv)
507
508      try:
509          if args.command == "create-user":
510              password = getpass.getpass("Password: ")
511              confirmation = getpass.getpass("Confirm password: ")
512              if password != confirmation:
513                  raise ValueError("Passwords do not match.")
514              create_user(args.username, password, args.role)
515              print(
516                  f'User "{args.username}" created with role "{args.role}".'
517              )
518              return 0
519
520          if args.command == "set-role":
521              set_role(args.username, args.role)
522              print(f'Role for "{args.username}" set to "{args.role}".')
523              return 0
524
525          if args.command == "set-password":
526              password = getpass.getpass("Password: ")
527              confirmation = getpass.getpass("Confirm password: ")
528              if password != confirmation:
529                  raise ValueError("Passwords do not match.")
530              set_password(args.username, password)
531              print(f'Password for "{args.username}" changed.')
532              return 0
533
534          if args.command == "disable-user":
535              disable_user(args.username)
536              print(f'User "{args.username}" disabled.')
537              return 0
538
539          if args.command == "enable-user":
540              enable_user(args.username)
541              print(f'User "{args.username}" enabled.')
542              return 0
543
544          if args.command == "delete-user":
545              delete_user(args.username)
546              print(f'User "{args.username}" deleted.')
547              return 0
548
549          if args.command == "logout-everywhere":
550              logout_everywhere(args.username)
551              print(f'All sessions for "{args.username}" invalidated.')
552              return 0
553
554          users = load_users()
555          if not users:
556              print("No users found.")
557              return 0
558          for username in sorted(users):
559              entry = users[username]
560              if not isinstance(entry, dict) or entry.get("deleted", False):
561                  continue
562              role = entry.get("role", "?")
563              print(f"{username}\t{role}")
564          return 0
565      except Exception as exc:
566          print(f"Error: {exc}", file=sys.stderr)
567          return 1
568
569
570  if __name__ == "__main__":
571      raise SystemExit(_cli())
```

**Line-by-line notes**

| Lines | Explanation |
|---|---|
| 1 | Lazy annotations. |
| 3–5 | `argparse` for the CLI, `getpass` for hidden password prompts, `hashlib` for scrypt and SHA-256. |
| 6 | `hmac` for constant-time signature comparison and session signing. |
| 7–8 | JSON serialization and OS file operations. |
| 9 | `secrets` for salts, tokens, and temp-file suffixes. |
| 10 | `sys` for CLI error output. |
| 11 | `threading` locks around the user store, sessions, and rate-limit dictionaries. |
| 12 | `time` for expiry and rate-limit windows. |
| 13–14 | `Path` and `Final`. |
| 16 | Repository root. |
| 17 | Default user-store path. Tests monkeypatch this attribute. |
| 18 | The only valid roles. |
| 20 | Cookie name. |
| 21 | Absolute session lifetime: 8 hours. |
| 22–24 | `Secure` is enabled unless the env var is exactly `"0"`. The value is read once at import, so changing the env requires a restart. |
| 26–29 | scrypt cost parameters: `N=16384`, `r=8`, `p=1`, 32-byte output. These are deliberately expensive for attackers and acceptable for interactive logins. |
| 31–32 | At most 5 failures per 60 seconds. |
| 34–42 | **Import-time requirement**: `REUTERS_IR_SECRET` must exist and be at least 32 characters, or the module raises `RuntimeError`. This is why the server and CLI refuse to start without it. |
| 44 | `RLock` for the user store; reentrant because `load_users`/`save_users` can be called while already holding it. |
| 45 | Lock for the in-memory session dictionary. |
| 46 | Lock for both rate-limit dictionaries. |
| 47 | Session map: token → `{username, session_version, expires}`. This is process-local; a restart loses all sessions. |
| 48 | Failed attempts per username. |
| 49 | Failed attempts per client address. |
| 51–52 | User-store cache keyed by file `(mtime_ns, size)`. `None` means the file was missing. |
| 54–65 | A dummy salt and dummy scrypt hash. It is used when the username does not exist, so `authenticate` performs the same expensive scrypt work and does not reveal account existence through timing. |
| 68–71 | `hash_password` enforces a minimum length of 12 and a string type. |
| 72 | A fresh 16-byte random salt per password. |
| 73–80 | scrypt over the UTF-8 password with the configured parameters. |
| 81–84 | Return a self-describing string: `scrypt$N$r$p$salt_hex$hash_hex`. Storing the parameters allows future parameter changes without breaking old hashes. |
| 87–89 | `verify_password` never raises; malformed stored values simply fail. |
| 90 | Split the stored format. |
| 91–92 | Require exactly six parts and the `scrypt` prefix. |
| 93 | Parse the cost parameters from the stored value (not from the current constants), so old hashes remain verifiable. |
| 94–95 | Decode salt and expected hash from hex. |
| 96–97 | Require the expected hash length to match the current output length. |
| 98–105 | Recompute scrypt with the stored salt and parameters. |
| 106 | `hmac.compare_digest` compares in constant time, avoiding a timing side channel. |
| 107–108 | Any parsing/decoding error is a failed verification, not an exception. |
| 111–116 | `_users_file_key` returns `(mtime_ns, size)` or `None` if the file does not exist. |
| 119–123 | `invalidate_users_cache` clears the cache under the lock. Tests use it after pointing `USERS_PATH` at a temp file. |
| 126–135 | `load_users` checks the cache first. If the file key matches, it returns the cached dictionary. |
| 137–140 | A missing file means an empty user store; this is cached under the `None` key. |
| 141–145 | Otherwise parse JSON and require a top-level object. |
| 147–148 | Cache and return the data. |
| 151–158 | `save_users` creates the parent directory and a unique temp file in the same directory. |
| 160–164 | Serialize with stable key order and a trailing newline. |
| 165–168 | Try to set mode `0600`; on platforms where `chmod` fails, continue. |
| 169 | `os.replace` atomically moves the temp file over the real file. |
| 170 | Update the cache with the new file key and data. |
| 171–172 | Always remove the temp file if it still exists. |
| 175–184 | Usernames must be 3–32 characters and contain only ASCII letters, digits, `.`, `_`, or `-`. |
| 187–191 | `_session_version` returns an integer version, treating booleans and malformed values as 0. |
| 194–200 | `_is_active` requires a dict, not deleted, not disabled, and a valid role. |
| 203–211 | `_purge_user_sessions` removes every in-memory session for a username. |
| 214–222 | `create_user` validates the username and role. |
| 223–227 | Under the lock, reload from disk (no cache), and reject an existing non-deleted user. A deleted username may be reused. |
| 228 | Preserve the previous session version so the new account starts at `previous + 1`. |
| 229–235 | Write the new record with a fresh hash and active flags. |
| 236 | Save atomically. |
| 239–247 | `authenticate` looks up the user; if absent or malformed, it verifies against the dummy hash instead. |
| 248 | Always perform the scrypt verification. |
| 249–250 | Reject inactive accounts or invalid passwords. Both return `None`, so callers cannot distinguish "no such user" from "wrong password". |
| 251 | Return the role on success. |
| 254–259 | `_update_user` reloads, requires an active user, and raises `KeyError` otherwise. |
| 260 | Apply the caller's mutation. |
| 261–262 | Optionally increment `session_version`. |
| 263 | Save. |
| 264 | Copy the entry for return. |
| 265–266 | If the version was bumped, purge all in-memory sessions for the user. |
| 267 | Return the updated copy. |
| 270–277 | `set_password` hashes once, replaces the hash, and bumps/purges by default. |
| 280–294 | `set_role` validates the role and updates it. By default it does **not** bump the version, because `get_session` re-reads the role on every request. `revoke_sessions=True` forces a re-login. |
| 297–303 | `disable_user` sets `disabled=True`, bumps the version, and purges sessions. |
| 306–312 | `enable_user` clears `disabled`, bumps the version, and purges sessions. |
| 315–321 | `logout_everywhere` performs no data change but bumps the version and purges sessions. |
| 324–338 | `delete_user` replaces the record with a tombstone: role `user`, incremented version, disabled, deleted. The password hash is removed. Old tokens fail because the version changed and the account is inactive. |
| 341–344 | `_sign` is HMAC-SHA256 over the token using the server secret. |
| 347–352 | `create_session` requires an active user. |
| 353 | A 32-byte URL-safe random token. |
| 354–360 | Store the username, current session version, and absolute expiry. |
| 361 | Return `token.signature` as the cookie value. The server can verify the signature without a session lookup, but still requires the token to be in `_SESSIONS`. |
| 364–370 | `_token_from_cookie` requires exactly two non-empty parts. |
| 371–373 | Recompute the signature and compare in constant time. A tampered cookie is rejected. |
| 374 | Return the token. |
| 377–385 | `get_session` first verifies the cookie signature. |
| 387–397 | Under the session lock, look up the token, reject missing/expired sessions, and copy the fields. Expired tokens are removed. |
| 399 | Re-read the user store. This is what makes role changes immediate. |
| 400–406 | Reject the session if the user is no longer active or the stored `session_version` differs; remove the token. |
| 408–413 | Return the current role, version, and expiry. The expiry is the original absolute time; it is never extended. |
| 416–421 | `destroy_session` verifies the cookie and removes the token, if present. |
| 424–432 | `_recent_failures` filters attempts to the last 60 seconds, updates or removes the key, and returns the list. |
| 435–443 | `_prune_failures` removes keys with no attempts inside the window, keeping the dictionaries bounded. |
| 446–456 | `is_rate_limited` prunes, then checks both the username and the address. Either one reaching 5 failures blocks the login. |
| 459–470 | `record_failure` prunes, appends the current time to both the username and address histories, and stores them. |
| 473–477 | `clear_failures` removes both keys after a successful login. |
| 480–482 | `_cli` builds an `argparse` parser with required subcommands. |
| 484–486 | `create-user <username> --role admin|user`. |
| 488–490 | `set-role <username> --role admin|user`. |
| 492–493 | `set-password <username>`. |
| 495–502 | `disable-user`, `enable-user`, `delete-user`, and `logout-everywhere` all take a username. |
| 504 | `list-users` takes no arguments. |
| 506 | Parse the arguments. |
| 508 | Begin error handling; all failures print to stderr and return exit code 1. |
| 509–518 | `create-user` prompts twice, checks equality, calls `create_user`, prints a confirmation, returns 0. |
| 520–523 | `set-role` updates the role and prints a confirmation. |
| 525–532 | `set-password` prompts twice and updates the password. |
| 534–552 | The four session/account commands call their helpers and print confirmations. |
| 554–564 | `list-users` prints non-deleted users sorted by username as `username<TAB>role`. Deleted tombstones are skipped. |
| 565–567 | Any exception prints `Error: ...` to stderr and returns 1. |
| 570–571 | `python -m app.auth` runs the CLI and exits with its return code. |

### 10.4 Session lifecycle

```text
POST /api/auth/login
  │
  ├─ auth.is_rate_limited(username, ip) ──► 429 if locked
  ├─ auth.authenticate(username, password)
  │     ├─ load_users()
  │     ├─ verify_password(scrypt, constant-time)
  │     └─ return role or None
  ├─ auth.clear_failures(username, ip) on success
  ├─ auth.create_session(username)
  │     ├─ generate 32-byte token
  │     ├─ store {username, session_version, expires=now+8h}
  │     └─ return token.HMAC(token)
  └─ Set-Cookie: reuters_ir_session=token.signature; HttpOnly; SameSite=Strict; Secure
```

Every protected request:

```text
Cookie → _token_from_cookie (HMAC check)
       → _SESSIONS lookup (token exists, not expired)
       → load_users() (account active? session_version matches?)
       → current role from the store
```

This design means:

- **Role changes apply immediately** without re-login (the role is read from the store).
- **Password changes, disable, delete, and logout-everywhere revoke sessions** because
  the version changes or the account becomes inactive.
- **Sessions do not survive a restart** because `_SESSIONS` is in memory.
- **The cookie signature alone is not enough**; the token must also be in `_SESSIONS`.
  An attacker cannot mint a valid session by knowing the secret unless they can also
  insert into the process's memory.

### 10.5 Password hashing details

- Algorithm: scrypt with `N=2^14`, `r=8`, `p=1`, 32-byte output.
- Salt: 16 random bytes per password.
- Storage format: `scrypt$N$r$p$salt_hex$hash_hex`.
- Verification parses the parameters from the stored value, so changing the constants
  does not invalidate old hashes.
- Comparison uses `hmac.compare_digest`.
- The dummy hash ensures missing users take the same code path and roughly the same
  time as wrong passwords.

### 10.6 Rate limiting

- 5 failures per 60 seconds.
- Counted separately per username and per client address.
- A success clears both counters for that username/address pair.
- The dictionaries are pruned on every check/record so they do not grow without bound.
- The address is the socket peer unless the peer is a trusted proxy; see
  `_client_ip` in `main.py`.
- Rate-limit state is in memory and resets on restart.

### 10.7 CLI examples

```bash
# create
.venv/bin/python -m app.auth create-user alice --role admin

# reset a password
.venv/bin/python -m app.auth set-password alice

# promote/demote
.venv/bin/python -m app.auth set-role bob --role admin

# revoke all sessions without changing the password
.venv/bin/python -m app.auth logout-everywhere bob

# disable / enable / delete
.venv/bin/python -m app.auth disable-user bob
.venv/bin/python -m app.auth enable-user bob
.venv/bin/python -m app.auth delete-user bob

# inspect
.venv/bin/python -m app.auth list-users
```

`getpass` reads from the terminal when available. In a non-interactive shell it falls
back to stdin (with a warning), so two lines of input can be piped for scripting:

```bash
printf 'Password123!\nPassword123!\n' | \
  REUTERS_IR_SECRET=... .venv/bin/python -m app.auth create-user alice --role admin
```

### 10.8 Security properties and caveats

**Properties**

- Passwords are never stored in plaintext.
- Hashes are salted and use a memory-hard KDF.
- Verification and signature checks are constant-time.
- Missing users and wrong passwords are indistinguishable through the API.
- Cookies are `HttpOnly`, `SameSite=Strict`, and `Secure` by default.
- Session tokens are random and signed; tampering is rejected.
- Absolute expiry prevents indefinite session extension.
- Revocation is immediate for password changes, disable, delete, and explicit
  logout-everywhere.
- Rate limiting slows online password guessing.
- User-store writes are atomic and permission-restricted.

**Caveats**

- Sessions are process-local: multiple workers would not share them, and restarts log
  everyone out. Run one worker.
- There is no CSRF token. `SameSite=Strict` plus JSON-only POSTs mitigates classic
  CSRF, but it is not a complete defense against every cross-site scenario.
- There is no account lockout persistence, MFA, password history, or audit log beyond
  the application log.
- The secret is a single symmetric key; rotating it invalidates every session.
- `REUTERS_IR_COOKIE_SECURE=0` weakens cookie transport security and should only be
  used for local HTTP development.
- The CLI has no "change my own password" flow for end users; only an administrator
  with shell access can reset passwords.

## 11. Feature 8 — HTTP API and middleware (`app/main.py`)

### 11.1 What the file does

`app/main.py` wires the whole application together:

- Creates the FastAPI app and its lifespan.
- Defines security middleware, body-size limiting, and proxy-aware client IPs.
- Defines authentication dependencies and role gates.
- Exposes the admin, search, login, health, dataset, index, table, grid, and search
  routes.
- Owns the in-process `STATE` dictionary.
- Runs index generation as a background task and reports progress.

### 11.2 Route table

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/login` | public | Login page; redirects already-signed-in users |
| POST | `/api/auth/login` | public | Authenticate and set the session cookie |
| POST | `/api/auth/logout` | public (cookie optional) | Destroy the session and clear the cookie |
| GET | `/api/auth/me` | any session | Current username and role |
| GET | `/` | admin page | Admin workbench |
| GET | `/search` | any session | Search workbench |
| GET | `/health` | public | `{"status":"ok"}` |
| GET | `/api/state` | any session | Loaded corpus/index summary |
| POST | `/api/dataset/load` | admin | Parse the SGM corpus into memory |
| POST | `/api/dataset/clear` | admin | Drop the in-memory corpus and jobs |
| POST | `/api/index/generate` | admin | Start a background index build |
| GET | `/api/jobs/{job_id}` | admin | Poll a generation job |
| GET | `/api/tables` | admin | Metadata for all 12 tables |
| GET | `/api/tables/{model}/{representation}` | admin | Paginated entries of one table |
| GET | `/api/grid/{model}/{representation}` | admin | Rectangular block for the grid view |
| GET | `/api/search/options` | any session | Models, functions, modes, top-k limits |
| POST | `/api/search` | any session | Run a query and return ranked results |

### 11.3 Imports and module constants (lines 1–46)

```python
# app/main.py
 1  import ipaddress
 2  import logging
 3  import os
 4  import re
 5  import unicodedata
 6  import uuid
 7  from contextlib import asynccontextmanager
 8  from functools import lru_cache
 9  from pathlib import Path
10  from typing import Literal
11  from urllib.parse import quote
12
13  import numpy as np
14  from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
15  from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
16  from fastapi.staticfiles import StaticFiles
17  from pydantic import BaseModel, Field, field_validator
18
19  from app import auth, indexing, ingestion, nlp, storage
20  from app.search import Searcher
21
22  ROOT = Path(__file__).resolve().parents[1]
23  TEMPLATE = ROOT / "app" / "templates" / "admin.html"
24  CLIENT_TEMPLATE = ROOT / "app" / "templates" / "client.html"
25  LOGIN_TEMPLATE = ROOT / "app" / "templates" / "login.html"
26  STATIC_DIR = ROOT / "app" / "static"
27  MAX_PAGE = 200
28  MAX_BODY_BYTES = 8 * 1024
29  HSTS_MAX_AGE = 31_536_000
30  MAX_LOG_VALUE = 80
31
32  logger = logging.getLogger("reuters_ir.auth")
33
34  SECURITY_HEADERS = {
35      "X-Content-Type-Options": "nosniff",
36      "X-Frame-Options": "DENY",
37      "Referrer-Policy": "same-origin",
38      "Content-Security-Policy": (
39          "default-src 'self'; style-src 'self' 'unsafe-inline'; "
40          "script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
41          "connect-src 'self'"
42      ),
43  }
44
45  STATE: dict = {"docs": None, "index": None, "searcher": None, "index_error": None, "jobs": {}}
```

| Lines | Explanation |
|---|---|
| 1 | `ipaddress` parses/validates IPs and CIDRs for trusted-proxy handling. |
| 2 | `logging` configures the application logger. |
| 3 | `os` reads the environment variables. |
| 4 | `re` compiles username/control-character validation patterns. |
| 5 | `unicodedata` detects Unicode control characters in passwords. |
| 6 | `uuid` creates generation job IDs. |
| 7 | `asynccontextmanager` defines the FastAPI lifespan. |
| 8 | `lru_cache` caches parsed trusted-proxy networks. |
| 9 | `Path` locates templates and static files. |
| 10 | `Literal` constrains model/function/mode fields. |
| 11 | `quote` safely encodes the `next` path in the login redirect. |
| 13 | NumPy is used by the table and grid endpoints. |
| 14–16 | FastAPI/Starlette primitives: dependencies, background tasks, requests, responses, static files. |
| 17 | Pydantic models and validators. |
| 19 | The application modules. |
| 20 | `Searcher` is the query engine. |
| 22 | Repository root. |
| 23–25 | Absolute paths to the three templates. They are read as text and served verbatim; there is no Jinja rendering. |
| 26 | Static directory for the favicon. |
| 27 | Maximum page size for the table-entry API. |
| 28 | Maximum request body: 8 KiB. |
| 29 | HSTS max-age: one year (31,536,000 seconds). |
| 30 | Maximum length of an untrusted value in a log line. |
| 32 | Logger name; the `reuters_ir` hierarchy is configured below. |
| 34–43 | Security headers applied to every response. The CSP allows inline styles and scripts because the templates are self-contained; images may come from the same origin or `data:`; connections are same-origin. |
| 45 | The single in-process state dictionary. `docs` is the parsed corpus, `index` is a `LoadedIndex`, `searcher` is a `Searcher`, `index_error` is a startup/load error string, and `jobs` maps job IDs to progress dictionaries. |

### 11.4 Logging helpers (lines 48–72)

```python
48  def configure_logging() -> None:
49      """Configure INFO logging once, with a real handler and formatter."""
50      root = logging.getLogger()
51      root.setLevel(logging.INFO)
52      configured = any(
53          getattr(handler, "_reuters_ir", False) for handler in root.handlers
54      )
55      if not configured:
56          handler = logging.StreamHandler()
57          handler.setFormatter(
58              logging.Formatter(
59                  "%(asctime)s %(levelname)s %(name)s: %(message)s"
60              )
61          )
62          handler._reuters_ir = True
63          root.addHandler(handler)
64      logging.getLogger("reuters_ir").setLevel(logging.INFO)
65
66
67  def _log_value(value: object) -> str:
68      """Represent an untrusted value so newlines cannot forge log lines."""
69      text = repr(value)
70      if len(text) > MAX_LOG_VALUE:
71          text = text[:MAX_LOG_VALUE] + "..."
72      return text
```

- `configure_logging` is idempotent: it marks its own handler with `_reuters_ir` and
  only adds one if none exists. This matters because Uvicorn's reloader and the
  application lifespan can both run in one process.
- `_log_value` is a helper for safe logging: `repr` escapes newlines and other control
  characters, and the length is capped. It is defined but not used in the current
  routes; the login logs interpolate usernames directly, so this is a latent utility
  rather than an active defense.

### 11.5 Proxy-aware client IPs (lines 75–165)

```python
75  def _parse_networks(raw: str) -> tuple:
76      networks = []
77      for item in raw.split(","):
78          item = item.strip()
79          if not item:
80              continue
81          try:
82              networks.append(ipaddress.ip_network(item, strict=False))
83          except ValueError as exc:
84              raise RuntimeError(
85                  "REUTERS_IR_TRUSTED_PROXIES contains an invalid address "
86                  f"or network: {item!r}"
87              ) from exc
88      return tuple(networks)
89
90
91  @lru_cache(maxsize=8)
92  def _trusted_networks(raw: str) -> tuple:
93      return _parse_networks(raw)
94
95
96  def _configured_trusted_proxies() -> tuple:
97      return _trusted_networks(
98          os.environ.get("REUTERS_IR_TRUSTED_PROXIES", "")
99      )
100
101
102  def _as_ip(address: str):
103      try:
104          parsed = ipaddress.ip_address(address)
105      except ValueError:
106          return None
107      if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped:
108          return parsed.ipv4_mapped
109      return parsed
110
111
112  def _is_trusted_proxy(address: str) -> bool:
113      parsed = _as_ip(address)
114      if parsed is None:
115          return False
116      return any(parsed in network for network in _configured_trusted_proxies())
117
118
119  def _parse_forwarded_for(value: str) -> list[str] | None:
120      """Parse an X-Forwarded-For chain, rejecting malformed entries."""
121      hops = []
122      for part in value.split(","):
123          text = part.strip()
124          if not text:
125              continue
126          if text.startswith("["):
127              end = text.find("]")
128              if end == -1:
129                  return None
130              text = text[1:end]
131          elif text.count(":") == 1:
132              host, port = text.rsplit(":", 1)
133              if port.isdigit():
134                  text = host
135          if _as_ip(text) is None:
136              return None
137          hops.append(text)
138      return hops
139
140
141  def _client_ip(request: Request) -> str:
142      """Return the socket peer, or the forwarded client from a trusted proxy.
143
144      X-Forwarded-For is ignored unless the socket peer is in
145      REUTERS_IR_TRUSTED_PROXIES. The chain is then walked right to left and the
146      first address that is not itself a trusted proxy is the client.
147      """
148      peer = request.client.host if request.client else "unknown"
149      if not _is_trusted_proxy(peer):
150          return peer
151      hops = _parse_forwarded_for(request.headers.get("x-forwarded-for", ""))
152      if not hops:
153          return peer
154      for hop in reversed(hops):
155          if not _is_trusted_proxy(hop):
156              return hop
157      return hops[0]
158
159
160  def _hsts_required(request: Request) -> bool:
161      return (
162          request.url.scheme == "https"
163          or os.environ.get("REUTERS_IR_COOKIE_SECURE") == "1"
164      )
```

| Lines | Explanation |
|---|---|
| 75–88 | Parse a comma-separated list of IPs/CIDRs. `strict=False` allows host addresses such as `10.0.0.1` to become `/32` networks. Invalid entries raise `RuntimeError` with the offending value. |
| 91–93 | Cache parsed networks by the raw string. `maxsize=8` is plenty for a handful of configuration values. |
| 96–99 | Read `REUTERS_IR_TRUSTED_PROXIES` (empty by default) and parse it. Because of the cache, changing the env requires a restart. |
| 102–109 | Parse an IP. IPv4-mapped IPv6 addresses (for example `::ffff:127.0.0.1`) are normalized to IPv4, so trust checks work consistently. Invalid addresses return `None`. |
| 112–116 | An address is trusted if it belongs to any configured network. With the default empty list, nothing is trusted. |
| 119–138 | Parse `X-Forwarded-For`. Supports `[IPv6]:port`, `host:port`, and plain addresses. Any malformed entry invalidates the whole chain (`None`), which prevents an attacker from smuggling a fake client address through a partially trusted proxy. |
| 141–157 | Determine the client IP. The socket peer is used unless it is a trusted proxy. For a trusted proxy, parse the forwarded chain and walk it right-to-left, returning the first address that is not itself a trusted proxy. If every hop is trusted, return the leftmost. |
| 160–164 | HSTS is sent when the request is HTTPS or when secure cookies are enabled (`REUTERS_IR_COOKIE_SECURE` unset or `"1"`). This is a conservative signal that the deployment is expected to be HTTPS. |

**Why this matters:** login rate limiting and audit logs use `_client_ip`. If the app
is behind Nginx/Traefik/Cloudflare, configure `REUTERS_IR_TRUSTED_PROXIES` with the
proxy addresses; otherwise every request appears to come from the proxy and one user
can rate-limit everyone.

### 11.6 Body-size middleware (lines 167–211)

```python
167  class BodySizeLimitMiddleware:
168      """Return 413 for any request body above ``max_body_size`` bytes."""
169
170      def __init__(self, app, max_body_size: int = MAX_BODY_BYTES) -> None:
171          self.app = app
172          self.max_body_size = max_body_size
173
174      async def __call__(self, scope, receive, send) -> None:
175          if scope["type"] != "http":
176              await self.app(scope, receive, send)
177              return
178
179          body = bytearray()
180          while True:
181              message = await receive()
182              if message["type"] == "http.disconnect":
183                  return
184              if message["type"] != "http.request":
185                  continue
186              body.extend(message.get("body", b""))
187              if len(body) > self.max_body_size:
188                  response = JSONResponse(
189                      {"detail": "Request body too large."}, status_code=413
190                  )
191                  await response(scope, receive, send)
192                  return
193              if not message.get("more_body", False):
194                  break
195
196          payload = bytes(body)
197          pending = payload
198
199          async def replay():
200              nonlocal pending
201              if pending is not None:
202                  message = {
203                      "type": "http.request",
204                      "body": pending,
205                      "more_body": False,
206                  }
207                  pending = None
208                  return message
209              return await receive()
210
211          await self.app(scope, replay, send)
```

- Non-HTTP scopes (WebSocket, lifespan) pass through untouched.
- The middleware reads the **entire** body into memory up to 8 KiB. This is safe
  because the limit is small; it is not a streaming proxy.
- If the body exceeds the limit, it returns a JSON `413` immediately. The rest of the
  body is not read.
- After a successful read, it replaces `receive` with a `replay` function that returns
  the buffered body once, then delegates to the original `receive`. This is how the
  downstream FastAPI/Pydantic code can still read the body after the middleware has
  consumed it.
- A client disconnect during the read simply returns without calling the app.

### 11.7 Authentication dependencies (lines 214–254)

```python
214  def current_user(request: Request) -> dict:
215      """Return the session for API routes, or raise the API 401."""
216      session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
217      if session is None:
218          raise HTTPException(401, "Authentication required.")
219      return session
220
221
222  def current_page_user(request: Request) -> dict:
223      """Return the session for HTML pages, or redirect to the login page."""
224      session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
225      if session is None:
226          next_path = quote(request.url.path, safe="/")
227          raise HTTPException(303, headers={"Location": f"/login?next={next_path}"})
228      return session
229
230
231  def require_admin(
232      request: Request, user: dict = Depends(current_user)
233  ) -> dict:
234      """Allow only administrators on API routes."""
235      if user["role"] != "admin":
236          logger.warning(
237              "Administrator access denied (403) for %s from %s on %s",
238              user["username"], _client_ip(request), request.url.path,
239          )
240          raise HTTPException(403, "Administrator access required.")
241      return user
242
243
244  def require_page_admin(
245      request: Request, user: dict = Depends(current_page_user)
246  ) -> dict:
247      """Allow only administrators on HTML pages."""
248      if user["role"] != "admin":
249          logger.warning(
250              "Administrator access denied (redirect) for %s from %s on %s",
251              user["username"], _client_ip(request), request.url.path,
252          )
253          raise HTTPException(303, headers={"Location": "/search"})
254      return user
```

| Lines | Explanation |
|---|---|
| 214–219 | API dependency: read the cookie, validate the session, or raise `401`. |
| 222–228 | Page dependency: if there is no session, redirect (`303`) to `/login?next=<current path>`. The path is URL-encoded with `safe="/"`, so slashes remain path separators. |
| 231–241 | API admin gate: the role comes from `get_session`, which re-reads the user store. A demotion applies on the next request. A denial is logged with username, client IP, and path, then `403`. |
| 244–254 | Page admin gate: a non-admin is redirected to `/search` with `303` rather than shown a 403 page. |

### 11.8 State, searcher, and lifespan (lines 257–279)

```python
257  def _set_index(index) -> None:
258      """Keep the index and its searcher in sync."""
259      searcher = Searcher(index) if index is not None else None
260      STATE["index"] = index
261      STATE["searcher"] = searcher
262
263
264  @asynccontextmanager
265  async def lifespan(app: FastAPI):
266      configure_logging()
267      try:
268          _set_index(storage.load_index())
269      except FileNotFoundError:
270          pass
271      except Exception as exc:  # unreadable index: start without it and report why
272          STATE["index_error"] = str(exc)
273      yield
274
275
276  app = FastAPI(title="Reuters IR — Admin", lifespan=lifespan)
277  app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
278  app.add_middleware(BodySizeLimitMiddleware, max_body_size=MAX_BODY_BYTES)
```

- `_set_index` is the single place that keeps `STATE["index"]` and
  `STATE["searcher"]` consistent. It is called at startup and after generation.
- `lifespan` runs once when the server starts. It configures logging, then tries to
  load `data/indexes`.
  - `FileNotFoundError` is normal on a fresh checkout: the app starts without an index.
  - Any other exception (format/version mismatch, corrupt files, shape error) is stored
    in `STATE["index_error"]` and the app still starts, so the admin page can explain
    the problem.
- The app mounts `/static` for the favicon and installs the body-size middleware.
- The title says "Admin", but the same app serves the search and login pages.

### 11.9 Security headers and JSON-only middleware (lines 281–311)

```python
281  def _with_security_headers(response, request: Request | None = None):
282      for name, value in SECURITY_HEADERS.items():
283          response.headers[name] = value
284      if request is not None and _hsts_required(request):
285          response.headers["Strict-Transport-Security"] = (
286              f"max-age={HSTS_MAX_AGE}; includeSubDomains"
287          )
288      return response
289
290
291  @app.middleware("http")
292  async def security_middleware(request: Request, call_next):
293      if request.method == "POST":
294          content_type = request.headers.get("content-type", "")
295          media_type = content_type.split(";", 1)[0].strip().lower()
296          if media_type != "application/json":
297              return _with_security_headers(
298                  JSONResponse(
299                      status_code=415,
300                      content={
301                          "detail": (
302                              "Unsupported content type. "
303                              "Use application/json."
304                          )
305                      },
306                  ),
307                  request,
308              )
309      response = await call_next(request)
310      return _with_security_headers(response, request)
```

- Every response gets `X-Content-Type-Options`, `X-Frame-Options`,
  `Referrer-Policy`, and the CSP.
- HSTS is added only when the request is HTTPS or secure cookies are enabled.
- **Every POST must declare `Content-Type: application/json`**, even a bodyless POST
  such as `/api/dataset/load`. The check uses only the media type before `;`, so
  `application/json; charset=utf-8` is accepted. Anything else (including
  `application/x-www-form-urlencoded` and `multipart/form-data`) gets `415`.
- This is why the admin page's Load corpus call must send the JSON header, and why the
  test client uses `json=...` for every POST.
- The middleware runs before authentication, so an unauthenticated POST with the wrong
  content type gets `415`, not `401`.

### 11.10 Pydantic request models (lines 313–351)

```python
313  USERNAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
314  CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
315
316
317  class LoginRequest(BaseModel):
318      username: str = Field(min_length=1, max_length=64)
319      password: str = Field(min_length=1, max_length=256)
320
321      @field_validator("username")
322      @classmethod
323      def validate_username(cls, value: str) -> str:
324          if USERNAME_RE.fullmatch(value) is None:
325              raise ValueError(
326                  "Username may contain only letters, digits, dots, dashes, "
327                  "and underscores."
328              )
329          return value
330
331      @field_validator("password")
332      @classmethod
333      def reject_control_characters(cls, value: str) -> str:
334          if CONTROL_RE.search(value) is not None or any(
335              unicodedata.category(char) == "Cc" for char in value
336          ):
337              raise ValueError("Password must not contain control characters.")
338          return value
339
340
341  class GenerateRequest(BaseModel):
342      steps: list[str] = Field(default_factory=list)
343
344
345  class SearchRequest(BaseModel):
346      query: str = Field(min_length=1, max_length=500)
347      model: Literal["F", "TF", "IDF", "TFIDF"]
348      function: Literal["cosine", "dot", "boolean"]
349      boolean_mode: Literal["or", "and"] = "or"
350      top_k: int = Field(default=10, ge=1, le=100)
```

| Lines | Explanation |
|---|---|
| 313 | Login usernames are 1–64 characters of ASCII letters, digits, dot, dash, underscore. This is intentionally looser than the user-store rule (3–32) so validation errors are consistent and the store remains authoritative. |
| 314 | Control characters: C0 (`\x00-\x1f`), DEL (`\x7f`), and C1 (`\x80-\x9f`). |
| 317–319 | Login body: username 1–64, password 1–256. |
| 321–329 | Username validator: full-match the regex. |
| 331–338 | Password validator: reject ASCII control characters and any Unicode `Cc` category character. This blocks log injection and weird newline behavior without restricting normal Unicode passwords. |
| 341–342 | Generation body: a list of stage keys. An empty list is legal (it produces raw-token indexes). |
| 345–350 | Search body: query 1–500 characters, constrained model/function/mode, and `top_k` 1–100. The `Literal` lists are duplicated in `search.py`, `storage.py`, and the templates. |

### 11.11 Auth routes (lines 353–423)

```python
353  @app.get("/login", response_class=HTMLResponse)
354  def login_page(request: Request):
355      session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
356      if session is not None:
357          target = "/" if session["role"] == "admin" else "/search"
358          return RedirectResponse(target, status_code=303)
359      return HTMLResponse(LOGIN_TEMPLATE.read_text(encoding="utf-8"))
360
361
362  @app.post("/api/auth/login")
363  def login(req: LoginRequest, request: Request):
364      ip = _client_ip(request)
365      if auth.is_rate_limited(req.username, ip):
366          logger.warning(
367              "Login blocked (429) for %s from %s", req.username, ip,
368          )
369          raise HTTPException(
370              429, "Too many attempts. Try again in a minute."
371          )
372
373      role = auth.authenticate(req.username, req.password)
374      if role is None:
375          auth.record_failure(req.username, ip)
376          logger.warning("Failed login for %s from %s", req.username, ip)
377          raise HTTPException(401, "Incorrect username or password.")
378
379      auth.clear_failures(req.username, ip)
380      cookie = auth.create_session(req.username)
381      if cookie is None:
382          raise HTTPException(401, "Incorrect username or password.")
383      logger.info(
384          "Successful login for %s (%s) from %s", req.username, role, ip,
385      )
386      response = JSONResponse({"username": req.username, "role": role})
387      response.set_cookie(
388          auth.SESSION_COOKIE,
389          cookie,
390          max_age=auth.SESSION_TTL,
391          path="/",
392          httponly=True,
393          samesite="strict",
394          secure=auth.COOKIE_SECURE,
395      )
396      return response
397
398
399  @app.post("/api/auth/logout")
400  def logout(request: Request):
401      cookie = request.cookies.get(auth.SESSION_COOKIE)
402      session = auth.get_session(cookie)
403      auth.destroy_session(cookie)
404      logger.info(
405          "Logout for %s from %s",
406          session["username"] if session else "no session",
407          _client_ip(request),
408      )
409      response = JSONResponse({"status": "ok"})
410      response.delete_cookie(
411          auth.SESSION_COOKIE,
412          path="/",
413          secure=auth.COOKIE_SECURE,
414          httponly=True,
415          samesite="strict",
416      )
417      return response
418
419
420  @app.get("/api/auth/me")
421  def me(user: dict = Depends(current_user)):
422      return {"username": user["username"], "role": user["role"]}
```

| Lines | Explanation |
|---|---|
| 353–359 | `GET /login` checks for an existing session. Signed-in users are redirected to `/` (admin) or `/search` (user) with `303`. Everyone else gets the raw login HTML. |
| 362–371 | `POST /api/auth/login` computes the client IP and checks the rate limiter **before** verifying credentials. A blocked attempt returns `429` and is logged. |
| 373–377 | `auth.authenticate` returns the role or `None`. On failure, record the failure against both username and IP, log a warning, and return a generic `401` (no user-existence leak). |
| 379 | On success, clear the failure counters for that username/IP. |
| 380–382 | Create the session. `None` means the account became inactive between authentication and session creation; return the same generic `401`. |
| 383–385 | Log the success with username, role, and IP. |
| 386–395 | Return `{username, role}` and set the cookie with `max_age=8h`, `path=/`, `HttpOnly`, `SameSite=Strict`, and `Secure` per configuration. |
| 399–417 | `POST /api/auth/logout` reads the session for logging, destroys it, logs, and deletes the cookie with the same attributes. It succeeds even without a valid session. |
| 420–422 | `GET /api/auth/me` returns the current username and role from the session (which re-reads the role from the store). |

### 11.12 Page, health, and state routes (lines 425–451)

```python
425  @app.get("/", response_class=HTMLResponse)
426  def admin_page(user: dict = Depends(require_page_admin)):
427      return TEMPLATE.read_text(encoding="utf-8")
428
429
430  @app.get("/search", response_class=HTMLResponse)
431  def search_page(user: dict = Depends(current_page_user)):
432      return CLIENT_TEMPLATE.read_text(encoding="utf-8")
433
434
435  @app.get("/health")
436  def health():
437      return {"status": "ok"}
438
439
440  @app.get("/api/state")
441  def state(user: dict = Depends(current_user)):
442      idx = STATE["index"]
443      return {
444          "loaded_documents": len(STATE["docs"]["documents"]) if STATE["docs"] else 0,
445          "index_ready": idx is not None,
446          "index_error": STATE["index_error"],
447          "document_count": len(idx.doc_ids) if idx else 0,
448          "vocabulary_size": len(idx.vocab) if idx else 0,
449          "steps": idx.manifest.get("preprocessing", {}).get("steps", []) if idx else [],
450      }
```

- `/` reads and returns `admin.html`; the admin dependency redirects non-admins to
  `/search` or `/login`.
- `/search` returns `client.html` for any signed-in user.
- `/health` is the only public JSON endpoint (besides login).
- `/api/state` reports:
  - `loaded_documents`: how many documents are in memory (0 after a restart until the
    corpus is loaded),
  - `index_ready`: whether an index is loaded,
  - `index_error`: the startup error string, if any,
  - `document_count` / `vocabulary_size`: from the loaded index,
  - `steps`: the preprocessing steps recorded in the manifest.

The distinction between `loaded_documents` and `document_count` is important: the index
can be loaded from disk while the corpus is not, which is exactly the state after a
restart. Search works in that state, but snippets are empty until the corpus is loaded.

### 11.13 Dataset routes (lines 453–473)

```python
453  @app.post("/api/dataset/load")
454  def load_dataset(user: dict = Depends(require_admin)):
455      try:
456          docs = ingestion.load_documents()
457      except (FileNotFoundError, ValueError) as exc:
458          raise HTTPException(422, str(exc)) from exc
459      STATE["docs"] = docs
460      return {
461          "files": docs["files"],
462          "documents": len(docs["documents"]),
463          "duplicates": docs["duplicates"],
464          "empty_text": docs["empty_text"],
465      }
466
467
468  @app.post("/api/dataset/clear")
469  def clear_dataset(user: dict = Depends(require_admin)):
470      STATE["docs"] = None
471      STATE["jobs"] = {}
472      return {"status": "ok"}
```

- Loading is synchronous in the request thread. Parsing 22 files / 21,578 documents
  takes a moment but is not a background job.
- A missing source directory or invalid input becomes `422` with the exception text.
- The response is a summary, not the documents themselves.
- Clearing drops the corpus and all job records but **not** the loaded index. Search
  continues to work; snippets stop being available.
- Both routes are admin-only and require the JSON content type (the middleware rule),
  even though `clear` has no body.

### 11.14 Index generation (lines 475–527)

```python
475  @app.post("/api/index/generate")
476  def generate(req: GenerateRequest, bg: BackgroundTasks,
477               user: dict = Depends(require_admin)):
478      if STATE["docs"] is None:
479          raise HTTPException(409, "Load the corpus first.")
480      if any(j["status"] in ("queued", "running") for j in STATE["jobs"].values()):
481          raise HTTPException(409, "A generation is already running.")
482      unknown = [s for s in req.steps if s not in nlp.STAGES]
483      if unknown:
484          raise HTTPException(400, f"Unknown step: {', '.join(unknown)}")
485
486      job_id = uuid.uuid4().hex
487      total = len(STATE["docs"]["documents"])
488      STATE["jobs"][job_id] = {"status": "queued", "stage": "Queued",
489                               "done": 0, "total": total}
490      bg.add_task(_generate, job_id, list(req.steps))
491      return {"job_id": job_id}
492
493
494  def _generate(job_id: str, steps: list[str]) -> None:
495      job = STATE["jobs"][job_id]
496      try:
497          documents = STATE["docs"]["documents"]
498          job.update(status="running", stage="NLP pipeline")
499          token_lists = {}
500          for i, (doc_id, text) in enumerate(documents.items(), 1):
501              token_lists[doc_id] = nlp.run_pipeline(text, steps)
502              if i % 500 == 0 or i == len(documents):
503                  job["done"] = i
504
505          job.update(stage="Building the 12 tables")
506          doc_ids, vocab, idf, tables = indexing.build_tables(token_lists)
507
508          job.update(stage="Saving to disk")
509          storage.save_index(tables, doc_ids, vocab, idf, steps=steps)
510
511          _set_index(storage.LoadedIndex(
512              manifest={"preprocessing": {"steps": steps}},
513              doc_ids=doc_ids, vocab=vocab, idf=idf, tables=tables,
514          ))
515          STATE["index_error"] = None
516          job.update(status="done", stage="Done", done=len(documents),
517                     document_count=len(doc_ids), vocabulary_size=len(vocab))
518      except Exception as exc:
519          job.update(status="failed", stage="Failed", error=str(exc))
520
521
522  @app.get("/api/jobs/{job_id}")
523  def job_status(job_id: str, user: dict = Depends(require_admin)):
524      job = STATE["jobs"].get(job_id)
525      if job is None:
526          raise HTTPException(404, "Unknown job.")
527      return job
```

| Lines | Explanation |
|---|---|
| 478–479 | Generation requires an in-memory corpus. After a restart, the index may be loaded but the corpus is not, so this returns `409`. |
| 480–481 | Only one generation at a time. The check scans all jobs for `queued`/`running`. |
| 482–484 | Validate every requested step against `nlp.STAGES`; unknown keys are a `400`. |
| 486 | A random 32-hex-character job ID. |
| 487–489 | Create the job record with `status="queued"`, `stage="Queued"`, `done=0`, `total=<documents>`. |
| 490 | Schedule `_generate` as a FastAPI background task. The response returns immediately. |
| 494–495 | The background function reads its job record. |
| 497 | Snapshot the document mapping. |
| 498 | Mark running and set the stage to `"NLP pipeline"`. The admin UI's progress line checks `stage.startsWith("NLP")`, so this prefix is a contract. |
| 499–503 | Preprocess each document, storing token lists in corpus order. Every 500 documents (and at the end), update `done` for the progress bar. |
| 505 | Stage `"Building the 12 tables"` (4 models × 3 representations). |
| 506 | Build all matrices, vocab, IDF, and document IDs. |
| 508 | Stage `"Saving to disk"`. |
| 509 | Write the index with the chosen steps. |
| 511–514 | Replace the in-memory index and searcher with the freshly built one. The manifest is minimal here because the on-disk manifest is not re-read; it only needs the steps for query preprocessing. |
| 515 | Clear any previous index error. |
| 516–517 | Mark done with final counts. |
| 518–519 | Any exception marks the job failed and stores the error string. The job remains in `STATE["jobs"]` for the UI to display. |
| 522–527 | `GET /api/jobs/{job_id}` returns the job dict or `404`. The UI polls this every 500 ms. |

**Job state machine**

```text
queued ──► running ──► done
                │
                └────► failed
```

The job dictionary is mutated in place. Because it is a plain dict shared with the
request thread, the UI sees progress without any locking. This is safe enough under
CPython's GIL for these simple updates, but it is not a durable job queue: jobs vanish
on restart, and a second worker would not see them.

### 11.15 Table and grid routes (lines 530–625)

```python
530  def _require_index():
531      if STATE["index"] is None:
532          raise HTTPException(404, "No index has been generated.")
533      return STATE["index"]
534
535
536  def _parts(index, model: str, rep: str):
537      """Return (indptr, indices, data, row_labels, col_labels) for one table."""
538      reps = index.tables[model]
539      if rep == "inverted":
540          p = reps[rep]
541          return p.indptr, p.doc_index, p.weights, index.vocab, index.doc_ids
542      m = reps[rep]
543      if rep == "docs_terms":
544          return m.indptr, m.indices, m.data, index.doc_ids, index.vocab
545      return m.indptr, m.indices, m.data, index.vocab, index.doc_ids
546
547
548  @app.get("/api/tables")
549  def list_tables(user: dict = Depends(require_admin)):
550      index = _require_index()
551      out = []
552      for model in storage.MODELS:
553          for rep in storage.REPRESENTATIONS:
554              indptr, indices, data, rows, cols = _parts(index, model, rep)
555              out.append({
556                  "model": model,
557                  "representation": rep,
558                  "rows": len(rows),
559                  "cols": len(cols),
560                  "nnz": int(indptr[-1]),
561                  "bytes": int(indptr.nbytes + indices.nbytes + data.nbytes),
562              })
563      return out
564
565
566  @app.get("/api/tables/{model}/{representation}")
567  def table_page(model: str, representation: str, offset: int = 0, limit: int = 100,
568                 user: dict = Depends(require_admin)):
569      index = _require_index()
570      if model not in storage.MODELS or representation not in storage.REPRESENTATIONS:
571          raise HTTPException(404, "Unknown table.")
572      limit = max(1, min(limit, MAX_PAGE))
573      offset = max(0, offset)
574
575      indptr, indices, data, rows, cols = _parts(index, model, representation)
576      total = int(indptr[-1])
577      start = min(offset, total)
578      end = min(start + limit, total)
579
580      # Row of each entry: the last row whose start offset is <= the entry position.
581      positions = np.arange(start, end)
582      row_pos = np.searchsorted(indptr, positions, side="right") - 1
583      items = [
584          {"row": rows[r], "col": cols[c], "weight": w}
585          for r, c, w in zip(row_pos.tolist(), indices[start:end].tolist(), data[start:end].tolist())
586      ]
587      return {"total": total, "offset": start, "items": items}
588
589
590  GRID_REPS = ("docs_terms", "terms_docs")
591
592
593  @app.get("/api/grid/{model}/{representation}")
594  def table_grid(model: str, representation: str,
595                 row_offset: int = 0, row_count: int = 25,
596                 col_offset: int = 0, col_count: int = 12,
597                 user: dict = Depends(require_admin)):
598      index = _require_index()
599      if model not in storage.MODELS or representation not in GRID_REPS:
600          raise HTTPException(404, "Unknown matrix.")
601
602      m = index.tables[model][representation]
603      n_rows, n_cols = m.shape
604      row_count = max(1, min(row_count, 50))
605      col_count = max(1, min(col_count, 30))
606      row_offset = min(max(0, row_offset), max(0, n_rows - 1))
607      col_offset = min(max(0, col_offset), max(0, n_cols - 1))
608
609      block = m[row_offset:row_offset + row_count, col_offset:col_offset + col_count].toarray()
610      if representation == "docs_terms":
611          row_labels, col_labels = index.doc_ids, index.vocab
612      else:
613          row_labels, col_labels = index.vocab, index.doc_ids
614
615      return {
616          "rows": n_rows,
617          "cols": n_cols,
618          "row_offset": row_offset,
619          "col_offset": col_offset,
620          "row_labels": list(row_labels[row_offset:row_offset + row_count]),
621          "col_labels": list(col_labels[col_offset:col_offset + col_count]),
622          "values": block.tolist(),
623      }
```

**`_parts`** is the adapter that makes the three representations look alike:

| Representation | indptr | indices | data | rows | cols |
|---|---|---|---|---|---|
| `docs_terms` | CSR row offsets | term IDs | weights | `doc_ids` | `vocab` |
| `terms_docs` | CSR row offsets | doc IDs | weights | `vocab` | `doc_ids` |
| `inverted` | postings offsets | doc IDs | weights | `vocab` | `doc_ids` |

**`GET /api/tables`** returns metadata for all 12 tables:

```json
[
  {"model": "F", "representation": "docs_terms", "rows": 21578, "cols": 32650,
   "nnz": 1103234, "bytes": 13325124},
  ...
]
```

`nnz` is `indptr[-1]`, the number of stored entries. `bytes` is the sum of the three
array sizes.

**`GET /api/tables/{model}/{representation}`** paginates **entries**, not rows:

- `offset` is clamped to `>= 0`.
- `limit` is clamped to `[1, 200]` (`MAX_PAGE`).
- `total` is the number of stored entries.
- `row_pos` is recovered from the CSR `indptr` by binary search: for each entry
  position, the row is the last row whose start offset is `<=` that position.
- Each item is `{row, col, weight}` with labels substituted from `rows`/`cols`.
- The response includes `total` and the effective `offset` (which may be clamped).

**`GET /api/grid/{model}/{representation}`** returns a rectangular block:

- Only `docs_terms` and `terms_docs` are supported (`GRID_REPS`); `inverted` is a list,
  not a matrix, and returns `404`.
- `row_count` is clamped to `[1, 50]`; `col_count` to `[1, 30]`.
- Offsets are clamped so they cannot exceed the last row/column.
- The slice is converted to a dense 2-D list with `.toarray()`. The block is small
  (at most 50 × 30), so this is safe.
- Labels depend on the representation: for `docs_terms`, rows are document IDs and
  columns are terms; for `terms_docs`, the reverse.
- The response includes the full matrix dimensions, the effective offsets, the labels
  for the block, and the values.

### 11.16 Search options and query route (lines 627–664)

```python
627  @app.get("/api/search/options")
628  def search_options(user: dict = Depends(current_user)):
629      return {
630          "models": ["F", "TF", "IDF", "TFIDF"],
631          "functions": ["cosine", "dot", "boolean"],
632          "boolean_modes": ["or", "and"],
633          "default_top_k": 10,
634          "max_top_k": 100,
635      }
636
637
638  @app.post("/api/search")
639  def search_documents(req: SearchRequest, user: dict = Depends(current_user)):
640      index = STATE["index"]
641      if index is None:
642          raise HTTPException(
643              503,
644              "No index loaded. Generate the index from the administration page.",
645          )
646
647      searcher = STATE["searcher"]
648      if searcher is None:
649          searcher = Searcher(index)
650          STATE["searcher"] = searcher
651
652      try:
653          result = searcher.search(
654              req.query, req.model, req.function, req.top_k, req.boolean_mode,
655          )
656      except ValueError as exc:
657          raise HTTPException(400, str(exc)) from exc
658
659      documents = STATE["docs"]["documents"] if STATE["docs"] else None
660      for item in result["results"]:
661          raw = documents.get(item["doc_id"]) if documents is not None else None
662          item["snippet"] = nlp.tag_clean(raw)[:240] if raw is not None else ""
663
664      return result
```

- `/api/search/options` returns the hardcoded option lists used by the search UI. If
  you add a model or function, update this route, `SearchRequest`, `search.py`,
  `storage.py`, and the templates.
- `/api/search` requires an index; otherwise `503` with a clear message.
- `STATE["searcher"]` is normally created by `_set_index`; the lazy fallback handles a
  missing searcher (for example after a code reload) without crashing.
- `Searcher.search` validates its inputs again and raises `ValueError` for bad
  combinations; the route maps that to `400`.
- Snippets are built from the **in-memory corpus**, not from disk:
  - If the corpus is loaded, `nlp.tag_clean(raw)[:240]` strips tags/entities and keeps
    the first 240 characters.
  - If the corpus is not loaded (for example after a restart), every snippet is `""`.
- The route returns the `Searcher` result plus the `snippet` fields. It does not add
  the full document text.

### 11.17 HTTP status codes used by the app

| Status | When |
|---|---|
| 200 | Successful GET/POST |
| 303 | Page redirects: unauthenticated page → `/login`, non-admin page → `/search`, signed-in login page → home |
| 400 | Unknown generation step, invalid search parameters surfaced as `ValueError` |
| 401 | Missing/invalid session on an API route; wrong credentials |
| 403 | Authenticated non-admin on an admin API |
| 404 | Unknown job, unknown table/matrix, missing index for table routes |
| 409 | Generate without a loaded corpus, or a generation already running |
| 413 | Request body over 8 KiB |
| 415 | POST without `Content-Type: application/json` |
| 422 | Pydantic validation error, or corpus load failure (`FileNotFoundError`/`ValueError`) |
| 429 | Login rate limit exceeded |
| 503 | Search with no index loaded |

### 11.18 Example requests

Login and keep the cookie:

```bash
curl -s -c /tmp/cookies.txt \
  -H 'Content-Type: application/json' \
  -d '{"username":"alice","password":"your-password"}' \
  http://127.0.0.1:8000/api/auth/login
```

State:

```bash
curl -s -b /tmp/cookies.txt http://127.0.0.1:8000/api/state
```

Load the corpus (note the JSON header, even with an empty body):

```bash
curl -s -b /tmp/cookies.txt \
  -H 'Content-Type: application/json' -d '{}' \
  http://127.0.0.1:8000/api/dataset/load
```

Generate an index with a subset of steps:

```bash
curl -s -b /tmp/cookies.txt \
  -H 'Content-Type: application/json' \
  -d '{"steps":["tag_clean","normalize","stopwords","stem"]}' \
  http://127.0.0.1:8000/api/index/generate
# {"job_id":"..."}
```

Poll:

```bash
curl -s -b /tmp/cookies.txt http://127.0.0.1:8000/api/jobs/<job_id>
```

Search:

```bash
curl -s -b /tmp/cookies.txt \
  -H 'Content-Type: application/json' \
  -d '{"query":"oil prices","model":"TFIDF","function":"cosine","top_k":10}' \
  http://127.0.0.1:8000/api/search
```

## 12. Feature 9 — Admin UI (`app/templates/admin.html`)

### 12.1 What the page does

The admin workbench is a single HTML file with inline CSS and JavaScript. It has two
main areas:

- **Sidebar**: load the corpus, configure/reorder preprocessing steps, generate the
  index, watch progress, and see index statistics.
- **Editor**: browse the 12 index tables. Matrix representations (`docs_terms`,
  `terms_docs`) use a paginated 2-D grid; `inverted` uses a paginated entry list.

There is no framework and no build step. The page calls the `/api/*` routes with
`fetch`, renders HTML strings, and uses `textContent`/`esc` for untrusted values.

### 12.2 Design system (lines 11–170)

The CSS is a small VS Code "Dark Modern" imitation. The key idea is a three-row page
grid:

```css
body {
  display: grid;
  grid-template-rows: 35px 1fr 22px;   /* title bar, workbench, status bar */
  min-height: 100vh;
}
```

- `:root` defines the palette: editor background `#1f1f1f`, chrome `#181818`, raised
  surfaces `#202020`, borders `#2b2b2b`, input `#313131`, text `#cccccc`, muted
  `#9d9d9d`, accent `#0078d4`, success `#73c991`, error `#f14c4c`, numbers `#b5cea8`,
  identifiers `#9cdcfe`.
- `.workbench` is a two-column grid: a fixed 280px sidebar and a flexible editor.
- `.editor` is a five-row grid: tab bar, toolbar, table area, legend, message.
- `.tablewrap` is the only scrolling region for the table, which keeps the title bar,
  toolbar, and status bar fixed.
- `thead th` is sticky at the top; `tbody th` is sticky at the left; the top-left
  corner cell is sticky in both directions with a higher `z-index`. This is what makes
  a large matrix readable while scrolling.
- `td.zero` is dim gray; `td.nz` uses the numeric color. The legend explains that zero
  cells are grayed out.
- Buttons have `.btn`, `.btn.primary`, `.btn.icon`, and `.btn.small` variants.
- `.msg` is hidden by default and becomes visible with `.show`; `.ok`/`.err` change the
  left border and text color.
- The media query at `max-width: 900px` stacks the sidebar above the editor and makes
  selects full-width.
- `prefers-reduced-motion` disables transitions.

### 12.3 HTML structure (lines 172–253)

```text
body
├── header.titlebar
│   ├── "Admin"
│   └── whoami, Sign out, status badge
├── div.workbench
│   ├── aside.sidebar
│   │   ├── section "Corpus": Load corpus button, dataStats <dl>, dataMsg
│   │   └── section "Preprocessing": steps <ol>, Generate indexes button,
│   │       progress bar, stage text, indexStats <dl>, genMsg
│   └── main.editor
│       ├── tabbar: tabName
│       ├── toolbar: tableSelect, viewInfo, gridPager, listPager
│       ├── tablewrap: table with thead/tbody
│       ├── legend
│       └── viewMsg
└── footer.statusbar
    ├── sbIndex (accent)
    ├── sbDocs
    └── sbTable
```

- `#btnLoad` triggers corpus loading.
- `#dataStats` is a definition list populated after loading.
- `#steps` is an ordered list of stage rows, each with a checkbox and up/down buttons.
- `#btnGen` starts generation.
- `#bar` is the progress fill; `#stage` is the stage text.
- `#indexStats` shows document/vocabulary counts and the recorded steps.
- `#tableSelect` is populated with all 12 model/representation combinations.
- `#gridPager` is shown for matrix representations; `#listPager` for `inverted`.
- `#thead`/`#tbody` hold the rendered table.
- `#legend` explains the current representation.
- `#viewMsg` shows table-loading errors.
- The status bar shows the index badge, document/term counts, and the current table.

### 12.4 JavaScript constants and state (lines 256–299)

```javascript
const $ = id => document.getElementById(id);
const MODELS = {
  F: "Raw frequency",
  TF: "Normalized frequency",
  IDF: "Inverse frequency ln(N/df)",
  TFIDF: "TF × IDF",
};
const REPS = {
  docs_terms: "Documents × terms",
  terms_docs: "Terms × documents",
  inverted: "Inverted list",
};
const CORNER = {
  docs_terms: "Document \\ Term",
  terms_docs: "Term \\ Document",
};
const LIST_HEAD = {
  inverted: ["Term", "Document", "Weight"],
};
const STAGES = {
  tag_clean: "Tag Cleaning",
  normalize: "Normalization",
  stopwords: "Stopwords",
  stem: "Stemming",
  lemmatize: "Lemmatization",
};
const ALL_TABLES = Object.keys(MODELS).flatMap(m =>
  Object.keys(REPS).map(r => ({ model: m, rep: r })));

let order = Object.keys(STAGES);
let enabled = new Set(order);
let indexReady = false;
let tableMeta = {};
let view = {
  model: null, rep: null,
  rowOffset: 0, rowCount: 25, colOffset: 0, colCount: 12,
  offset: 0, limit: 100,
};
```

| Lines | Explanation |
|---|---|
| 256 | `$` is a short `getElementById` helper. |
| 257–262 | Display labels for the four models. The keys are the canonical model IDs. |
| 263–267 | Display labels for the three representations. |
| 269–272 | Corner captions for the two matrix orientations. |
| 273–275 | Column headers for the inverted list. |
| 276–282 | Display labels for the five preprocessing stages. The keys match `nlp.STAGES`. |
| 283–284 | `ALL_TABLES` expands the 4 models × 3 representations into 12 `{model, rep}` objects. |
| 286 | `order` is the current pipeline order; it starts as the insertion order of `STAGES`. |
| 287 | `enabled` is the set of checked stages; all start enabled. |
| 288 | `indexReady` mirrors `/api/state`. |
| 289 | `tableMeta` maps `"model|rep"` to the metadata returned by `/api/tables`. |
| 290–294 | `view` is the current table and pagination state. Grid defaults: 25 rows × 12 columns. List defaults: 100 entries per page. |

### 12.5 Helpers (lines 296–344)

```javascript
const fmt = n => Number(n).toLocaleString("en-US");
const esc = s => String(s).replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || body.error || r.statusText);
  return body;
}

async function logout() {
  try {
    await api("/api/auth/logout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
  } finally {
    window.location.href = "/login";
  }
}

function msg(id, kind, text) {
  const el = $(id);
  if (!text) { el.className = "msg"; el.textContent = ""; return; }
  el.className = "msg show " + kind;
  el.textContent = text;
}

function setStatus(text, kind = "") {
  const p = $("status");
  p.textContent = text;
  p.className = "badge " + kind;
}

function kvHtml(pairs) {
  return pairs.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

function stepsHtml(steps) {
  if (!steps.length) {
    return `<dt class="full">Steps</dt><dd class="full steps-flow">—</dd>`;
  }
  const flow = steps.map(key =>
    `<span class="step-chip">${esc(STAGES[key] || key)}</span>`).join("");
  return `<dt class="full">Steps</dt><dd class="full steps-flow">${flow}</dd>`;
}
```

| Lines | Explanation |
|---|---|
| 296 | `fmt` formats numbers with US thousands separators. |
| 297–298 | `esc` escapes `& < > " '` before inserting text into HTML. It is used for document IDs, terms, labels, and snippets. |
| 299 | `sleep` is a promise-based delay used by job polling. |
| 301–306 | `api` wraps `fetch`: it parses JSON (or `{}` on failure) and throws an `Error` with `detail`, `error`, or the HTTP status text. |
| 308–318 | `logout` posts to `/api/auth/logout` with a JSON body, then redirects to `/login` in a `finally` block, so the user leaves even if the request fails. |
| 320–325 | `msg` sets a message element's class and text; an empty text hides it. |
| 327–331 | `setStatus` updates the title-bar badge. |
| 333–335 | `kvHtml` turns `[key, value]` pairs into `<dt>/<dd>` markup. Values are trusted numbers/strings produced by the page, not user input. |
| 337–344 | `stepsHtml` renders the recorded preprocessing steps as chips, using the display label when known and the raw key otherwise. |

### 12.6 Corpus loading (lines 346–370)

```javascript
$("btnLoad").onclick = async () => {
  const btn = $("btnLoad");
  btn.disabled = true;
  msg("dataMsg", "", "");
  try {
    const d = await api("/api/dataset/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    $("dataStats").innerHTML = kvHtml([
      ["Files", fmt(d.files)],
      ["Documents", fmt(d.documents)],
      ["Duplicates", fmt(d.duplicates)],
      ["Empty texts", fmt(d.empty_text)],
    ]);
    msg("dataMsg", "ok", `Corpus loaded: ${fmt(d.documents)} documents.`);
  } catch (e) {
    msg("dataMsg", "err", e.message);
  } finally {
    btn.disabled = false;
  }
};
```

- The button is disabled while the request is in flight to prevent double loads.
- The POST includes `Content-Type: application/json` and `body: "{}"`, satisfying the
  server's JSON-only middleware even though the endpoint has no parameters.
- On success, the page fills the corpus stats and shows a success message.
- On failure, it shows the server's `detail` text (for example the 415 message).
- The button is always re-enabled in `finally`.

### 12.7 Preprocessing step editor (lines 372–408)

```javascript
function renderSteps() {
  const ul = $("steps");
  ul.innerHTML = "";
  order.forEach((key, i) => {
    const li = document.createElement("li");
    li.className = "step" + (enabled.has(key) ? "" : " off");
    li.innerHTML = `
      <label>
        <input type="checkbox" data-key="${key}" ${enabled.has(key) ? "checked" : ""}>
        <span class="name">${STAGES[key]}</span>
      </label>
      <span class="move">
        <button class="btn icon" data-move="${i}" data-dir="-1" aria-label="Move up" ${i === 0 ? "disabled" : ""}>↑</button>
        <button class="btn icon" data-move="${i}" data-dir="1" aria-label="Move down" ${i === order.length - 1 ? "disabled" : ""}>↓</button>
      </span>`;
    ul.appendChild(li);
  });
}

$("steps").addEventListener("change", e => {
  const key = e.target.dataset.key;
  if (!key) return;
  e.target.checked ? enabled.add(key) : enabled.delete(key);
  renderSteps();
});

$("steps").addEventListener("click", e => {
  const b = e.target.closest("button[data-move]");
  if (!b) return;
  const i = Number(b.dataset.move);
  const j = i + Number(b.dataset.dir);
  if (j < 0 || j >= order.length) return;
  [order[i], order[j]] = [order[j], order[i]];
  renderSteps();
});
```

- `renderSteps` rebuilds the list from `order` and `enabled`. Disabled stages get the
  `off` class (dim, struck-through). The up/down buttons are disabled at the ends.
- The `change` listener toggles membership in `enabled` and re-renders.
- The `click` listener finds the nearest move button, reads its index and direction,
  swaps the two entries in `order`, and re-renders.
- `order` is the actual pipeline order sent to the server; `enabled` is the set of
  stages included. The server receives `order.filter(k => enabled.has(k))`.

### 12.8 Generation and progress (lines 410–451)

```javascript
function showProgress(job) {
  const pct = job.status === "done" ? 100
    : job.total ? Math.round(100 * job.done / job.total) : 0;
  $("bar").style.width = pct + "%";
  $("stage").textContent = job.stage +
    (job.status === "running" && job.stage.startsWith("NLP") && job.total
      ? ` — ${fmt(job.done)} / ${fmt(job.total)} documents` : "");
}

$("btnGen").onclick = async () => {
  const btn = $("btnGen");
  const steps = order.filter(k => enabled.has(k));
  btn.disabled = true;
  msg("genMsg", "", "");
  $("bar").style.width = "0%";
  try {
    const { job_id } = await api("/api/index/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ steps }),
    });
    while (true) {
      await sleep(500);
      const job = await api("/api/jobs/" + job_id);
      showProgress(job);
      if (job.status === "done") {
        msg("genMsg", "ok",
          `Index generated: ${fmt(job.document_count)} documents, ${fmt(job.vocabulary_size)} terms.`);
        break;
      }
      if (job.status === "failed") {
        msg("genMsg", "err", job.error);
        break;
      }
    }
    await refresh(true);
  } catch (e) {
    msg("genMsg", "err", e.message);
  } finally {
    btn.disabled = false;
  }
};
```

- `showProgress` computes a percentage. The done state is forced to 100%; otherwise it
  is `done/total`. The stage text appends `done / total` only for a running job whose
  stage starts with `"NLP"` — this is the contract with `_generate`.
- The click handler collects the ordered, enabled steps and posts them.
- The server returns a `job_id` immediately. The page polls `/api/jobs/<id>` every
  500 ms until `done` or `failed`.
- On done, it shows document/term counts and calls `refresh(true)` to reopen the first
  table.
- On failure, it displays `job.error`.
- The button is re-enabled in `finally`.

### 12.9 Table metadata and refresh (lines 453–516)

```javascript
function buildSelect() {
  $("tableSelect").innerHTML = ALL_TABLES.map(t =>
    `<option value="${t.model}|${t.rep}">${t.model} · ${REPS[t.rep]}</option>`).join("");
}

async function loadMeta() {
  const metas = await api("/api/tables");
  tableMeta = {};
  metas.forEach(m => { tableMeta[`${m.model}|${m.representation}`] = m; });
}

async function refresh(openFirst = false) {
  const s = await api("/api/state");

  if (s.loaded_documents) {
    msg("dataMsg", "ok", `${fmt(s.loaded_documents)} documents already loaded into memory.`);
  }

  if (s.index_ready) {
    indexReady = true;
    setStatus("");
    $("sbIndex").textContent = "";
    $("sbDocs").textContent = `${fmt(s.document_count)} documents · ${fmt(s.vocabulary_size)} terms`;
    $("indexStats").innerHTML = kvHtml([
      ["Documents", fmt(s.document_count)],
      ["Vocabulary", fmt(s.vocabulary_size)],
    ]) + stepsHtml(s.steps);
    await loadMeta();
    $("tableSelect").disabled = false;
    if (openFirst || !view.model) {
      await openTable("F", "docs_terms");
    } else {
      showInfo();
    }
  } else {
    indexReady = false;
    if (s.index_error) {
      setStatus("Unreadable index", "err");
      $("sbIndex").textContent = "Unreadable index";
      msg("genMsg", "err", s.index_error);
    } else {
      setStatus("No index");
      $("sbIndex").textContent = "No index";
    }
    $("sbDocs").textContent = "";
    $("indexStats").innerHTML = "";
    $("tableSelect").disabled = true;
    $("tbody").innerHTML = `<tr><td class="empty">No index generated.</td></tr>`;
    $("thead").innerHTML = "";
  }
}

function showInfo() {
  const key = `${view.model}|${view.rep}`;
  const m = tableMeta[key];
  $("tableSelect").value = key;
  $("tabName").innerHTML = `${view.model} <span class="muted">· ${REPS[view.rep]}</span>`;
  $("viewInfo").textContent = m
    ? `${fmt(m.rows)} × ${fmt(m.cols)} · ${fmt(m.nnz)} entries · ${(m.bytes / 1048576).toFixed(2)} MiB`
    : "";
  $("sbTable").textContent = view.model ? `${view.model} · ${REPS[view.rep]}` : "";
}
```

- `buildSelect` populates the table dropdown with all 12 combinations.
- `loadMeta` fetches `/api/tables` and indexes the metadata by `"model|rep"`.
- `refresh`:
  - fetches `/api/state`;
  - if documents are loaded, shows a success message (this happens after a page reload
    when the corpus is still in memory);
  - if the index is ready, enables the table selector, loads metadata, and opens
    `F/docs_terms` on first load or after generation; otherwise it re-shows the current
    table info;
  - if the index is not ready, shows "No index" or "Unreadable index" with the error.
- `showInfo` updates the tab name, the toolbar summary (rows × cols, entries, MiB), and
  the status bar. The MiB value is `bytes / 1048576`.

### 12.10 Grid rendering (lines 518–570)

```javascript
$("tableSelect").addEventListener("change", e => {
  const [model, rep] = e.target.value.split("|");
  openTable(model, rep);
});

async function openTable(model, rep) {
  view = { ...view, model, rep, rowOffset: 0, colOffset: 0, offset: 0 };
  showInfo();
  await loadPage();
}

async function loadPage() {
  msg("viewMsg", "", "");
  $("tbody").innerHTML = `<tr><td class="empty">Loading…</td></tr>`;
  $("thead").innerHTML = "";
  const isList = view.rep === "inverted";
  $("gridPager").hidden = isList;
  $("listPager").hidden = !isList;
  $("legend").textContent = isList
    ? "Inverted list: for each term, its documents (NEWID identifier) and their weights."
    : "Document rows and columns identified by their NEWID. Zero cells are grayed out.";

  try {
    if (isList) await loadList(); else await loadGrid();
  } catch (e) {
    $("tbody").innerHTML = `<tr><td class="empty">Unable to display the table.</td></tr>`;
    msg("viewMsg", "err", e.message);
  }
}

async function loadGrid() {
  const { model, rep, rowOffset, rowCount, colOffset, colCount } = view;
  const g = await api(`/api/grid/${model}/${rep}?row_offset=${rowOffset}&row_count=${rowCount}` +
                      `&col_offset=${colOffset}&col_count=${colCount}`);

  $("thead").innerHTML = `<tr><th>${CORNER[rep]}</th>${
    g.col_labels.map(c => `<th>${esc(c)}</th>`).join("")}</tr>`;
  $("tbody").innerHTML = g.row_labels.map((r, i) => `
      <tr><th>${esc(r)}</th>${g.values[i].map(v => v === 0
        ? `<td class="zero">0</td>`
        : `<td class="nz">${Number(v).toFixed(4)}</td>`).join("")}</tr>`).join("");

  const rFrom = g.rows ? g.row_offset + 1 : 0;
  const rTo = Math.min(g.row_offset + g.row_labels.length, g.rows);
  const cFrom = g.cols ? g.col_offset + 1 : 0;
  const cTo = Math.min(g.col_offset + g.col_labels.length, g.cols);
  $("rowInfo").textContent = `${fmt(rFrom)}–${fmt(rTo)} / ${fmt(g.rows)}`;
  $("colInfo").textContent = `${fmt(cFrom)}–${fmt(cTo)} / ${fmt(g.cols)}`;
  $("rowPrev").disabled = g.row_offset === 0;
  $("rowNext").disabled = rTo >= g.rows;
  $("colPrev").disabled = g.col_offset === 0;
  $("colNext").disabled = cTo >= g.cols;
}
```

- The table dropdown change resets both offsets and reopens.
- `loadPage` chooses grid vs list based on the representation, toggles the correct pager,
  and sets the legend.
- `loadGrid` calls `/api/grid/...` with the current window. The server clamps counts and
  offsets.
- The header is the corner caption plus escaped column labels.
- Each row is a `<th>` row label plus `<td>` values. Zero values get the `zero` class
  (dim); non-zero values are formatted to 4 decimals.
- The pager text shows the 1-based visible range out of the total, and the arrow buttons
  are disabled at the edges.

### 12.11 List rendering (lines 572–598)

```javascript
async function loadList() {
  const { model, rep, offset } = view;
  view.limit = Number($("pageSize").value);
  const page = await api(`/api/tables/${model}/${rep}?offset=${offset}&limit=${view.limit}`);

  const [h1, h2, h3] = LIST_HEAD[rep];
  $("thead").innerHTML =
    `<tr><th class="list">${h1}</th><th class="list">${h2}</th><th>${h3}</th></tr>`;
  $("tbody").innerHTML = page.items.length
    ? page.items.map(it => `
        <tr><td class="list">${esc(it.row)}</td><td class="list">${esc(it.col)}</td>
            <td class="nz">${Number(it.weight).toFixed(4)}</td></tr>`).join("")
    : `<tr><td colspan="3" class="empty">No entries.</td></tr>`;

  const end = Math.min(page.offset + page.items.length, page.total);
  $("pageInfo").textContent = page.total ? `${fmt(page.offset + 1)}–${fmt(end)} / ${fmt(page.total)}` : "0";
  $("prev").disabled = page.offset === 0;
  $("next").disabled = end >= page.total;
}

$("rowPrev").onclick = () => { view.rowOffset = Math.max(0, view.rowOffset - view.rowCount); loadPage(); };
$("rowNext").onclick = () => { view.rowOffset += view.rowCount; loadPage(); };
$("colPrev").onclick = () => { view.colOffset = Math.max(0, view.colOffset - view.colCount); loadPage(); };
$("colNext").onclick = () => { view.colOffset += view.colCount; loadPage(); };
$("prev").onclick = () => { view.offset = Math.max(0, view.offset - view.limit); loadPage(); };
$("next").onclick = () => { view.offset += view.limit; loadPage(); };
$("pageSize").onchange = () => { view.offset = 0; loadPage(); };
```

- `loadList` reads the page size, fetches a page of entries, and renders three columns:
  row label (term), column label (document), and weight.
- Empty pages show a "No entries" row.
- The page info is 1-based; `page.offset` is the server's clamped offset.
- Prev/next are disabled at the boundaries.
- The grid/list pager buttons update `view` and call `loadPage`; the server clamps
  overshoot, so the client does not need to know the exact totals.

### 12.12 Startup (lines 600–609)

```javascript
buildSelect();
renderSteps();
$("btnLogout").addEventListener("click", logout);
api("/api/auth/me")
  .then(me => { $("whoami").textContent = `${me.username} · ${me.role}`; })
  .catch(() => { $("whoami").textContent = ""; });
refresh().catch(e => msg("genMsg", "err", e.message));
```

- Build the table dropdown and the stage list.
- Wire logout.
- Fetch the current user for the title bar. If it fails (for example an expired
  session), leave the label empty; the API calls will redirect/401 on their own.
- `refresh()` loads state and, if an index exists, opens the first table.
- Errors from `refresh` are shown in the generation message area.

### 12.13 Admin UI data flow

```text
page load
  ├─ GET /api/auth/me           → whoami
  └─ GET /api/state             → index ready? counts? steps?
        ├─ GET /api/tables      → metadata for 12 tables
        └─ GET /api/grid/F/docs_terms?row_offset=0&row_count=25&col_offset=0&col_count=12

Load corpus
  └─ POST /api/dataset/load     → files/documents/duplicates/empty_text

Generate
  ├─ POST /api/index/generate   → job_id
  └─ GET /api/jobs/<id> every 500 ms → stage/done/total/status
        └─ on done: GET /api/state + /api/tables + first grid page

Browse tables
  ├─ matrix: GET /api/grid/<model>/<rep>?row_offset=...&row_count=...
  └─ list:   GET /api/tables/<model>/inverted?offset=...&limit=...
```

### 12.14 Security and robustness notes

- All document IDs, terms, and labels inserted into HTML are passed through `esc`.
  Numeric values use `Number(...).toFixed(4)`, which cannot inject markup.
- The page relies on the session cookie; it does not store tokens in JavaScript.
- A 401 from an API call becomes an error message; it does not automatically redirect.
  Reloading the page triggers the server-side redirect to `/login`.
- The page has no link to `/search`; users must navigate to `/search` directly. This is
  a UX gap, not a security issue.
- `innerHTML` is used for table rows and step chips. The values are either escaped or
  generated from fixed labels, so this is safe as long as new fields are escaped too.

---

## 13. Feature 10 — Search UI (`app/templates/client.html`)

### 13.1 What the page does

The search workbench lets a signed-in user enter a query, choose a model, a similarity
function, a boolean mode (when applicable), and a result count, then displays a ranked
table with NEWID, score, matched-term count, and a snippet.

### 13.2 HTML structure (lines 157–259)

```text
body
├── header.titlebar: "User", whoami, Sign out, status badge
├── div.workbench
│   ├── aside.sidebar
│   │   ├── section "Query"
│   │   │   ├── textarea #query (maxlength 500, autofocus)
│   │   │   ├── select #model
│   │   │   ├── select #fn
│   │   │   ├── select #mode (hidden unless boolean)
│   │   │   ├── number #topk (1–100)
│   │   │   └── button #btnSearch
│   │   └── section "Index": #indexStats
│   └── main.editor
│       ├── tabbar: #tabName "Search"
│       ├── toolbar: #resultCount, #tokens
│       └── table: #, NEWID, Score, Terms, Snippet
└── footer.statusbar: #sbIndex, #sbDocs, #sbSearch
```

- The form has `id="searchForm"`; the submit button is `type="submit"`.
- The query textarea has `maxlength="500"`, matching the server's Pydantic limit.
- The model/function/mode selects are populated from `/api/search/options`, so the
  static `<option>` elements are placeholders/first paint.
- The boolean mode field is hidden initially and shown by `toggleMode`.
- The results table has five columns; `#tbody` starts with an empty-state row.
- The status bar shows the index state, document count, and the last search's
  model/function.

### 13.3 JavaScript constants and helpers (lines 261–345)

```javascript
const $ = id => document.getElementById(id);

const MODEL_LABELS = {
  F: "F (Raw frequency)",
  TF: "TF (Normalized frequency)",
  IDF: "IDF (Inverse frequency)",
  TFIDF: "TFIDF (TF × IDF)",
};
const FUNCTION_LABELS = {
  cosine: "cosine (Cosine)",
  dot: "dot (Dot product)",
  boolean: "boolean (Boolean)",
};
const MODE_LABELS = {
  or: "or (at least one term)",
  and: "and (all terms)",
};

const EMPTY_NO_INDEX = "No index loaded. Generate the index from the administration page.";
const EMPTY_INITIAL = "Enter a query, then click Search.";

let options = null;
let searching = false;

const fmt = n => Number(n).toLocaleString("en-US");
const esc = s => String(s).replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  const type = r.headers.get("content-type") || "";
  const body = type.includes("json") ? await r.json().catch(() => null) : null;
  if (!r.ok) {
    const detail = body && body.detail;
    let text = r.statusText || "Error";
    if (typeof detail === "string") text = detail;
    else if (Array.isArray(detail) && detail.length && detail[0].msg) text = detail[0].msg;
    throw new Error(text);
  }
  return body;
}

async function logout() {
  try {
    await api("/api/auth/logout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
  } finally {
    window.location.href = "/login";
  }
}

function showMsg(kind, text) {
  const el = $("searchMsg");
  if (!text) {
    el.className = "msg";
    el.textContent = "";
    return;
  }
  el.className = "msg show " + kind;
  el.textContent = text;
}

function setEmpty(text) {
  const tr = document.createElement("tr");
  const td = document.createElement("td");
  td.className = "empty";
  td.colSpan = 5;
  td.textContent = text;
  tr.appendChild(td);
  $("tbody").replaceChildren(tr);
}

function fillSelect(el, values, labels) {
  el.innerHTML = "";
  values.forEach(value => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = labels[value] || value;
    el.appendChild(option);
  });
}

function toggleMode() {
  $("modeField").hidden = $("fn").value !== "boolean";
}

function setIndexState(ready, documentCount, vocabularySize) {
  const badge = $("status");
  badge.textContent = ready ? "" : "No index";
  badge.className = "badge";

  $("sbIndex").textContent = ready ? "" : "No index";
  $("sbDocs").textContent = ready ? `${fmt(documentCount)} documents` : "";
  $("indexStats").innerHTML = ready
    ? `<dt>Documents</dt><dd>${fmt(documentCount)}</dd>` +
      `<dt>Vocabulary</dt><dd>${fmt(vocabularySize)}</dd>`
    : `<dt>Documents</dt><dd>—</dd><dt>Vocabulary</dt><dd>—</dd>`;
}
```

| Lines | Explanation |
|---|---|
| 262 | `$` helper. |
| 264–278 | Display labels for models, functions, and boolean modes. The canonical values come from the API; these maps only prettify them. |
| 280–281 | Empty-state strings. `EMPTY_NO_INDEX` explains that an admin must generate an index. |
| 283 | `options` caches `/api/search/options`. |
| 284 | `searching` prevents duplicate submissions. |
| 286 | `fmt` number formatting. |
| 287–288 | `esc` HTML escaping. |
| 290–302 | `api` is stricter than the admin version: it only parses JSON when the response content type includes `json`. For errors, it extracts a string `detail` or the first Pydantic validation message. |
| 304–314 | `logout` posts JSON and always redirects. |
| 316–325 | `showMsg` toggles the search message. |
| 327–335 | `setEmpty` replaces the table body with a single full-width empty row. `replaceChildren` avoids `innerHTML` injection. |
| 337–345 | `fillSelect` rebuilds a select from API values and display labels. |
| 347–349 | `toggleMode` shows the mode field only for the boolean function. |
| 351–362 | `setIndexState` updates the badge, status bar, and index stats. If the index is not ready, the stats show dashes. |

### 13.4 Result rendering and startup (lines 364–405)

```javascript
function render(data) {
  showMsg("", "");
  $("tabName").textContent = `Results · ${data.model} · ${data.function}`;
  $("resultCount").textContent =
    `${fmt(data.total_matches)} ${data.total_matches === 1 ? "result" : "results"}`;
  $("tokens").textContent = data.query_tokens.length ? data.query_tokens.join(" ") : "—";
  $("sbSearch").textContent = `${data.model} · ${data.function}`;

  if (!data.results.length) {
    setEmpty(data.message || "No documents match the query.");
    return;
  }

  $("tbody").innerHTML = data.results.map(r => `
    <tr>
      <td class="list">${r.rank}</td>
      <td class="list">${esc(r.doc_id)}</td>
      <td>${Number(r.score).toFixed(4)}</td>
      <td>${r.matched}</td>
      <td class="snippet"><span class="snippet-text">${esc(r.snippet || "")}</span></td>
    </tr>`).join("");
}

async function load() {
  try {
    const [opts, state] = await Promise.all([
      api("/api/search/options"),
      api("/api/state"),
    ]);
    options = opts;
    fillSelect($("model"), opts.models, MODEL_LABELS);
    fillSelect($("fn"), opts.functions, FUNCTION_LABELS);
    fillSelect($("mode"), opts.boolean_modes, MODE_LABELS);
    $("topk").max = opts.max_top_k;
    $("topk").value = opts.default_top_k;
    setIndexState(state.index_ready, state.document_count, state.vocabulary_size);
    toggleMode();
    if (!state.index_ready) setEmpty(EMPTY_NO_INDEX);
  } catch (e) {
    showMsg("err", e.message);
  }
}
```

- `render`:
  - clears the message;
  - updates the tab title, result count, query tokens, and status bar;
  - if there are no results, shows `data.message` (for example "No query term belongs
    to the vocabulary" or "No documents match the query");
  - otherwise renders one row per result: rank, escaped NEWID, score to 4 decimals,
    matched count, and escaped snippet.
- `load` fetches options and state in parallel. It fills the selects from the server's
  canonical lists, sets the top-k max/default, updates the index state, and shows the
  no-index empty state if needed.
- `options` is kept for the submit fallback default.

### 13.5 Query submission (lines 407–460)

```javascript
$("fn").addEventListener("change", toggleMode);

$("query").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("searchForm").requestSubmit();
  }
});

$("searchForm").addEventListener("submit", async e => {
  e.preventDefault();
  if (searching) return;

  const query = $("query").value;
  if (!query.trim()) {
    showMsg("err", "Enter a query.");
    $("query").focus();
    return;
  }

  const payload = {
    query,
    model: $("model").value,
    function: $("fn").value,
    top_k: Number($("topk").value) || (options ? options.default_top_k : 10),
  };
  if (payload.function === "boolean") payload.boolean_mode = $("mode").value;

  const button = $("btnSearch");
  searching = true;
  button.disabled = true;
  showMsg("", "");

  try {
    const data = await api("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    render(data);
  } catch (error) {
    showMsg("err", error.message);
  } finally {
    searching = false;
    button.disabled = false;
  }
});

$("btnLogout").addEventListener("click", logout);
api("/api/auth/me")
  .then(me => { $("whoami").textContent = me.username; })
  .catch(() => { $("whoami").textContent = ""; });

load();
```

- Changing the function updates the mode field visibility.
- Pressing Enter in the textarea submits the form, except when Shift is held (newline)
  or an IME composition is active.
- The submit handler prevents the default navigation, guards against concurrent
  searches, rejects blank queries, and builds the JSON payload.
- `top_k` falls back to the server default if the input is empty or non-numeric.
- `boolean_mode` is included only for boolean queries; the server defaults to `"or"`.
- The button is disabled while the request is in flight and always re-enabled.
- On success, `render` replaces the table. On error, the message area shows the server
  detail.
- Startup wires logout, fetches the username, and loads options/state.

### 13.6 Search UI data flow

```text
page load
  ├─ GET /api/search/options  → models/functions/modes/defaults
  ├─ GET /api/state           → index_ready, document_count, vocabulary_size
  └─ GET /api/auth/me         → whoami

submit
  └─ POST /api/search
        {query, model, function, top_k, boolean_mode?}
     ← {model, function, boolean_mode, query_tokens, query_terms,
        unknown_tokens, total_matches, results:[{rank, doc_id, score,
        matched, snippet}], message}
```

### 13.7 Notes and edge cases

- `total_matches` is the number of documents with positive scores, which can be larger
  than the number of returned rows (`top_k`).
- The "Terms" column is the number of distinct query terms matched, not the number of
  occurrences.
- Snippets are empty after a restart until an admin reloads the corpus. The search
  itself still works from the persisted index.
- The page does not display `unknown_tokens` directly; the server's message covers the
  all-unknown case, and `query_tokens` shows what survived preprocessing. A future
  improvement would be to show unknown tokens explicitly.
- The page has no link back to the admin page; admins can navigate to `/` directly.

---

## 14. Feature 11 — Login UI (`app/templates/login.html`)

### 14.1 What the page does

The login page is a small centered panel with username/password fields. It posts JSON
to `/api/auth/login`, then redirects based on the returned role or the `next` query
parameter.

### 14.2 HTML and CSS

- The page reuses the dark palette and the title/status bar pattern.
- `.editor` is a centered grid (`place-items:center`), and `.panel` is a 360px card.
- The form has `#loginForm`, `#username` (autocomplete `username`, autofocus),
  `#password` (autocomplete `current-password`), and `#btnLogin`.
- `#loginMsg` displays errors.
- The status bar is decorative: "Authentication required".

### 14.3 JavaScript (lines 129–184)

```javascript
const $ = id => document.getElementById(id);
const form = $("loginForm");
const button = $("btnLogin");

function showMsg(kind, text) {
  const el = $("loginMsg");
  if (!text) {
    el.className = "msg";
    el.textContent = "";
    return;
  }
  el.className = "msg show " + kind;
  el.textContent = text;
}

function destination(role) {
  const next = new URLSearchParams(window.location.search).get("next");
  if (next && next.startsWith("/") && !next.startsWith("//")) return next;
  return role === "admin" ? "/" : "/search";
}

form.addEventListener("submit", async e => {
  e.preventDefault();
  if (button.disabled) return;

  const username = $("username").value;
  const password = $("password").value;
  if (!username || !password) {
    showMsg("err", "Username and password are required.");
    return;
  }

  button.disabled = true;
  showMsg("", "");

  try {
    const r = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) {
      let text = body.detail || r.statusText || "Error";
      if (Array.isArray(text) && text.length && text[0].msg) text = text[0].msg;
      throw new Error(text);
    }
    window.location.href = destination(body.role);
  } catch (error) {
    showMsg("err", error.message);
  } finally {
    button.disabled = false;
  }
});
```

| Lines | Explanation |
|---|---|
| 130–132 | Cache the form and button elements. |
| 134–143 | `showMsg` toggles the message element. |
| 145–149 | `destination` reads `next` from the query string. It accepts only paths that start with `/` and not `//`, which prevents protocol-relative open redirects (`//evil.example`). If no safe `next` is present, admins go to `/` and users to `/search`. |
| 151–153 | Submit handler: prevent default and ignore double submissions. |
| 155–160 | Read the fields and reject empty values client-side. |
| 162–163 | Disable the button and clear the message. |
| 165–170 | POST JSON to `/api/auth/login`. |
| 171 | Parse the JSON body, falling back to `{}`. |
| 172–176 | On error, extract a string `detail` or the first Pydantic validation message. |
| 177 | On success, redirect to the safe destination. |
| 178–181 | Show the error and re-enable the button. |

### 14.4 Open-redirect protection

`destination` is deliberately strict:

```javascript
if (next && next.startsWith("/") && !next.startsWith("//")) return next;
```

- `/search` is accepted.
- `//evil.example` is rejected (protocol-relative URL).
- `https://evil.example` is rejected (does not start with `/`).
- `/\evil.example` is not treated specially by this check; browsers generally normalize
  backslashes in URLs, so a stricter implementation might reject `\` as well. This is a
  minor hardening opportunity.

The server side also encodes the `next` path with `quote(..., safe="/")` when it creates
the login redirect, so the value arriving here is normally a path.

---

## 15. Feature 12 — Tests (`tests/`)

### 15.1 What is covered

The test suite currently covers authentication and session behavior only:

- login success and role reporting;
- promotion/demotion applying to an existing session;
- deletion returning 401 and blocking new logins;
- password change, logout-everywhere, and disable invalidating old tokens;
- absolute expiry;
- tampered cookie signatures;
- logout invalidating the issued token.

There are no tests for ingestion, preprocessing, indexing, storage, search, or the
templates.

### 15.2 `tests/conftest.py` line by line

```python
# tests/conftest.py
 1  from __future__ import annotations
 2
 3  import os
 4
 5  os.environ.setdefault(
 6      "REUTERS_IR_SECRET", "0123456789abcdef0123456789abcdef"
 7  )
 8
 9  import pytest
10  from fastapi.testclient import TestClient
11
12  from app import auth, main
13
14
15  @pytest.fixture
16  def users_file(tmp_path, monkeypatch):
17      path = tmp_path / "users.json"
18      monkeypatch.setattr(auth, "USERS_PATH", path)
19      monkeypatch.setattr(auth, "COOKIE_SECURE", False)
20      auth.invalidate_users_cache()
21      with auth._SESSIONS_LOCK:
22          auth._SESSIONS.clear()
23      with auth._RATE_LOCK:
24          auth._FAILURES.clear()
25      yield path
26      auth.invalidate_users_cache()
27      with auth._SESSIONS_LOCK:
28          auth._SESSIONS.clear()
29      with auth._RATE_LOCK:
30          auth._FAILURES.clear()
31
32
33  @pytest.fixture
34  def users(users_file):
35      auth.create_user("alice", "AlicePassword123!", "admin")
36      auth.create_user("bob", "BobPassword123!", "user")
37      return users_file
38
39
40  @pytest.fixture
41  def client(users):
42      client = TestClient(main.app)
43      try:
44          yield client
45      finally:
46          client.close()
47
48
49  def login(client: TestClient, username: str, password: str):
50      return client.post(
51          "/api/auth/login",
52          json={"username": username, "password": password},
53      )
54
55
56  def cookie_for(client: TestClient) -> str:
57      value = client.cookies.get(auth.SESSION_COOKIE)
58      assert value is not None
59      return value
```

| Lines | Explanation |
|---|---|
| 1 | Lazy annotations. |
| 3–7 | Set the required secret **before importing `app`**. `setdefault` lets an externally provided secret win. The value is exactly 32 characters. |
| 9–10 | pytest and FastAPI's test client. |
| 12 | Import the auth module and the app only after the secret is set. |
| 15–16 | `users_file` is a fixture with pytest's `tmp_path` and `monkeypatch`. |
| 17 | The temp user-store path. |
| 18 | Point `auth.USERS_PATH` at it. `main` imports the same `auth` module object, so the patch is visible everywhere. |
| 19 | Disable `Secure` so the test client sends the cookie over `http://testserver`. |
| 20 | Drop the user cache. |
| 21–22 | Clear in-memory sessions. |
| 23–24 | Clear the per-username failure map. Note: it does **not** clear `_ADDRESS_FAILURES`; tests that trigger address rate limits could leak state between tests. The current tests do not hit that path. |
| 25 | Yield the path to the test. |
| 26–30 | Cleanup mirrors the setup: invalidate cache, clear sessions and username failures. |
| 33–37 | `users` creates an admin (`alice`) and a regular user (`bob`) with 12+ character passwords. |
| 40–46 | `client` builds a `TestClient` for the app and closes it after the test. It does not use `with`, so the lifespan does not run; tests do not need the index. |
| 49–53 | `login` posts JSON credentials; `json=` also sets the required content type. |
| 56–59 | `cookie_for` returns the current session cookie, asserting it exists. |

### 15.3 `tests/test_auth_sessions.py` line by line

```python
# tests/test_auth_sessions.py
  1  from __future__ import annotations
  2
  3  import time
  4
  5  from app import auth
  6  from tests.conftest import cookie_for, login
  7
  8
  9  def use_cookie(client, cookie: str) -> None:
 10      client.cookies.clear()
 11      client.cookies.set(auth.SESSION_COOKIE, cookie)
 12
 13
 14  def test_promotion_applies_to_existing_session(client):
 15      assert login(client, "bob", "BobPassword123!").status_code == 200
 16      assert client.get("/api/auth/me").json()["role"] == "user"
 17      assert client.get("/api/jobs/unknown").status_code == 403
 18
 19      auth.set_role("bob", "admin")
 20
 21      assert client.get("/api/auth/me").json()["role"] == "admin"
 22      assert client.get("/api/jobs/unknown").status_code == 404
 23
 24
 25  def test_demotion_returns_403_on_admin_routes(client):
 26      assert login(client, "bob", "BobPassword123!").status_code == 200
 27      auth.set_role("bob", "admin")
 28      assert client.get("/api/jobs/unknown").status_code == 404
 29
 30      auth.set_role("bob", "user")
 31
 32      assert client.get("/api/auth/me").json()["role"] == "user"
 33      assert client.get("/api/jobs/unknown").status_code == 403
 34
 35
 36  def test_deletion_returns_401_and_blocks_new_login(client):
 37      assert login(client, "bob", "BobPassword123!").status_code == 200
 38      auth.delete_user("bob")
 39
 40      assert client.get("/api/auth/me").status_code == 401
 41      assert login(client, "bob", "BobPassword123!").status_code == 401
 42
 43
 44  def test_password_change_invalidates_old_token(client):
 45      assert login(client, "bob", "BobPassword123!").status_code == 200
 46      old_cookie = cookie_for(client)
 47
 48      auth.set_password("bob", "NewBobPassword123!")
 49
 50      use_cookie(client, old_cookie)
 51      assert client.get("/api/auth/me").status_code == 401
 52
 53
 54  def test_logout_everywhere_invalidates_old_token(client):
 55      assert login(client, "bob", "BobPassword123!").status_code == 200
 56      old_cookie = cookie_for(client)
 57
 58      auth.logout_everywhere("bob")
 59
 60      use_cookie(client, old_cookie)
 61      assert client.get("/api/auth/me").status_code == 401
 62
 63
 64  def test_disabled_user_is_401(client):
 65      assert login(client, "bob", "BobPassword123!").status_code == 200
 66      auth.disable_user("bob")
 67      assert client.get("/api/auth/me").status_code == 401
 68
 69
 70  def test_expired_token_returns_401(client):
 71      assert login(client, "bob", "BobPassword123!").status_code == 200
 72      cookie = cookie_for(client)
 73      token = cookie.split(".", 1)[0]
 74      with auth._SESSIONS_LOCK:
 75          auth._SESSIONS[token]["expires"] = time.time() - 1
 76      assert client.get("/api/auth/me").status_code == 401
 77
 78
 79  def test_bad_signature_returns_401(client):
 80      assert login(client, "bob", "BobPassword123!").status_code == 200
 81      cookie = cookie_for(client)
 82      bad = cookie[:-1] + ("0" if cookie[-1] != "0" else "1")
 83      use_cookie(client, bad)
 84      assert client.get("/api/auth/me").status_code == 401
 85
 86
 87  def test_logout_rejects_the_issued_token(client):
 88      assert login(client, "bob", "BobPassword123!").status_code == 200
 89      old_cookie = cookie_for(client)
 90
 91      assert client.post("/api/auth/logout", json={}).status_code == 200
 92      use_cookie(client, old_cookie)
 93      assert client.get("/api/auth/me").status_code == 401
 94
 95
 96  def test_expiry_is_absolute_and_not_extended(client):
 97      assert login(client, "bob", "BobPassword123!").status_code == 200
 98      cookie = cookie_for(client)
 99      token = cookie.split(".", 1)[0]
100      with auth._SESSIONS_LOCK:
101          before = auth._SESSIONS[token]["expires"]
102
103      assert client.get("/api/auth/me").status_code == 200
104
105      with auth._SESSIONS_LOCK:
106          after = auth._SESSIONS[token]["expires"]
107      assert after == before
```

| Lines | Explanation |
|---|---|
| 9–11 | `use_cookie` replaces the client's cookie jar with a specific cookie value. |
| 14–22 | Promotion: Bob logs in as `user`, gets `403` on an admin route, is promoted, then the **same session** sees `admin` and gets `404` (route reached, job missing) instead of `403`. |
| 25–33 | Demotion: Bob is promoted, reaches the admin route, is demoted, then the same session gets `403`. |
| 36–41 | Deletion: the old session gets `401`, and a fresh login with the old password also gets `401` (the tombstone removed the hash). |
| 44–51 | Password change: the old cookie is captured, the password is changed, and the old cookie is rejected. |
| 54–61 | Logout-everywhere: same pattern without a credential change. |
| 64–67 | Disable: the existing session is rejected. |
| 70–76 | Expiry: the test reaches into `_SESSIONS` and sets `expires` in the past; the next request is `401`. |
| 79–84 | Bad signature: flip the last character of the cookie; HMAC verification fails. |
| 87–93 | Logout: capture the cookie, call logout, then reuse the old cookie; it is rejected because the token was removed from `_SESSIONS`. |
| 96–107 | Absolute expiry: capture `expires`, make a successful request, and verify the expiry did not change. |

### 15.4 Running and extending the tests

```bash
.venv/bin/python -m pytest -q
```

To add coverage for the index pipeline, a good pattern is:

1. Build a tiny corpus in a temp directory.
2. Call `ingestion.load_documents(src)`.
3. Call `nlp.run_pipeline` with a fixed step list.
4. Call `indexing.build_tables`.
5. Assert shapes, vocabulary, IDF values, and a few known weights.
6. Call `storage.save_index` to a temp directory and `load_index` it back.
7. Construct a `Searcher` and assert ranking/boolean behavior.

The current `conftest.py` does not provide a fixture for the index; add one that uses
`tmp_path` and passes `index_dir=` explicitly to avoid touching the checked-in index.

## 16. Data and index semantics

This section collects the numeric facts and the exact meaning of every stored value. It
is the reference to consult when a search result looks wrong.

### 16.1 Corpus facts

The checked-in corpus (`data/reuters/source`, 22 SGM files) parses to:

| Quantity | Value | Where it comes from |
|---|---|---|
| Files | 22 | `load_documents()["files"]` |
| Documents | 21,578 | records with a digit-only `NEWID` |
| Duplicates | 0 | repeated `NEWID`s (first wins) |
| Empty texts | 2,535 | `not text.strip()` |
| Vocabulary | 32,650 | distinct tokens after the five preprocessing steps |
| Stored entries per table | 1,103,234 | `indptr[-1]` for every one of the 12 tables |

The 2,535 empty-text documents are still part of the corpus and still get a row in the
matrices. Their rows contain no stored entries, so they never score above zero and never
appear in results. They do count toward `N` in the IDF formula, which is a real (if
subtle) weighting decision: `N = 21,578`, not `N = 19,043`.

### 16.2 Determinism and ordering

Three orderings matter and are all deterministic:

1. **Document order** is the order in which `load_documents()` inserts keys: sorted file
   names, then record order inside each file. `doc_ids` preserves it, and it is the row
   order of every `docs_terms` matrix and the column order of every `terms_docs` matrix.
2. **Vocabulary order** is `sorted(set(all tokens))`. Term IDs are positions in this
   sorted tuple, so `idf.npy`, the matrix columns, and the search term map all agree.
3. **Posting order** inside a row is the order SciPy produced when the matrix was
   built; `inverted.npz` stores exactly the CSR arrays of `terms_docs`, so term `t`'s
   documents are `doc_index[indptr[t]:indptr[t+1]]` in increasing document order.

Because of (1) and (2), regenerating the index from the same corpus with the same steps
produces byte-identical arrays (the manifest timestamp differs). This is why the
checked-in index can be trusted as a reproducible artifact.

### 16.3 Exact weighting formulas

Let `c[d,t]` be the raw count of term `t` in document `d`, `N` the number of documents,
and `df(t)` the number of documents with `c[d,t] > 0`.

```text
F[d,t]     = c[d,t]
TF[d,t]    = c[d,t] / max_t' c[d,t']          (row maximum, not token total)
IDF[d,t]   = ln(N / df(t))                    (at every position where c[d,t] > 0)
TFIDF[d,t] = TF[d,t] * ln(N / df(t))          (zero-IDF entries removed)
```

Three details are easy to get wrong:

- **TF divides by the row maximum.** A document with 100 tokens where the most frequent
  term occurs 10 times has `TF = 1.0` for that term, not `0.1`. This is the classic
  "maximum term frequency" normalization, not the "sum of counts" normalization.
- **IDF is unsmoothed.** There is no `+1` in the numerator or denominator, and no `+1`
  outside the log. A term in all documents would get exactly 0.
- **The `IDF` model is not `count × IDF`.** It stores the bare IDF value at each
  occurrence position, so every occurrence of a term in a document has the same weight.
  `TFIDF` is the model that multiplies by frequency.

Worked example: `apple` occurs 3 times in a document whose maximum count is 6, and in
100 of 1,000 documents.

```text
F[apple]     = 3
TF[apple]    = 3 / 6      = 0.5
IDF[apple]   = ln(1000/100) = 2.302585
IDF model    = 2.302585   (not 3 × 2.302585)
TFIDF[apple] = 0.5 × 2.302585 = 1.151293
```

### 16.4 The 12 tables in numbers

All twelve tables currently have exactly **1,103,234** stored entries. The byte counts
differ slightly by orientation because the `indptr` array is sized by the number of
rows:

| Representation | Shape | Entries | Bytes (one model) |
|---|---|---|---|
| `docs_terms` | 21,578 × 32,650 | 1,103,234 | 13,325,124 |
| `terms_docs` | 32,650 × 21,578 | 1,103,234 | 13,369,412 |
| `inverted` | postings over 32,650 terms | 1,103,234 | 13,369,412 |

Four models × roughly 13.3 MB ≈ 53 MB of arrays, but the checked-in directory is about
154 MB. The difference is the `.npz` container overhead: with `compressed=False`,
`numpy.savez` stores each array as a separate ZIP member with headers and padding, which
inflates the total. Turning on `compressed=True` would shrink the files substantially at
the cost of load/save CPU time.

**Why are all `nnz` values identical?** `IDF` and `TFIDF` call `eliminate_zeros()`, which
would remove entries whose IDF is 0. That requires a term present in *every* document.
No such term exists in this corpus, so nothing is removed and the sparsity pattern is
the same in all four models. If you regenerate with different preprocessing (for example
no stopword removal), a term like `the` could appear in every document, and then the
`IDF`/`TFIDF` `nnz` would drop below the `F`/`TF` value. That is expected, not a bug.

### 16.5 What the query vector looks like

For a query with distinct known terms and counts, the query vector is built with the
same model as the documents:

| Model | Query weight for term `t` |
|---|---|
| `F` | `count(t)` |
| `TF` | `count(t) / max_t' count(t')` |
| `IDF` | `idf[t]` |
| `TFIDF` | `(count(t) / max_t' count(t')) * idf[t]` |

Only distinct known terms get a non-zero entry; unknown tokens are dropped and reported
in `unknown_tokens` (at most 20). Repeating a term in the query therefore increases its
`F`/`TF`/`TFIDF` weight but not the number of distinct terms used for `matched` or for
boolean scoring.

### 16.6 Snippets

A snippet is produced in `main.search_documents` as:

```python
nlp.tag_clean(raw)[:240] if raw is not None else ""
```

- `raw` is the original `<TEXT>` content from `STATE["docs"]`, including `<TITLE>`,
  `<DATELINE>`, and `<BODY>` tags.
- `tag_clean` strips tags, decodes named entities, and removes numeric entities, so the
  snippet is readable prose rather than markup.
- The slice is applied **after** cleaning, so 240 characters of cleaned text are shown.
- If the corpus is not in memory (after a restart, or after **Clear**), `raw` is `None`
  and the snippet is `""`. The search itself still works because it only needs the
  index.

Snippets are not persisted anywhere. They are recomputed on every request, which is
cheap because only `top_k` documents (at most 100) are cleaned.

### 16.7 What is persisted versus what is recomputed

| Item | Persisted? | Rebuilt when? |
|---|---|---|
| Vocabulary, doc IDs, IDF vector | Yes (`vocab.json`, `doc_ids.json`, `idf.npy`) | Regeneration |
| The 12 tables | Yes (`{model}/{rep}.npz`) | Regeneration |
| Preprocessing steps | Yes (`manifest.json`) | Regeneration |
| Document texts | No (corpus is read from SGM files) | **Load corpus** or restart + load |
| Searcher (norms, presence, term map) | No | When the index is loaded or generated |
| Sessions, users' active logins | No | Login |
| Jobs | No | Generation |
| Snippets | No | Every search request |

This table explains the most common source of confusion: after a restart the admin page
shows a ready index with 21,578 documents, but `/api/state` reports
`loaded_documents: 0`, and search results have empty snippets until someone clicks
**Load corpus**.

---

## 17. End-to-end workflows

### 17.1 From a fresh checkout to the first search

```text
1. python -m venv .venv
2. .venv/bin/pip install -r requirements-dev.txt
3. .venv/bin/pip install nltk
4. .venv/bin/python -m nltk.downloader stopwords wordnet
5. export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
6. export REUTERS_IR_COOKIE_SECURE=0        # only for plain-HTTP localhost
7. .venv/bin/python -m app.auth create-user admin --role admin
8. .venv/bin/uvicorn app.main:app --reload
9. open http://127.0.0.1:8000/login
10. sign in, land on the admin page
11. click "Load corpus"        → 22 files / 21,578 documents
12. click "Generate indexes"   → job runs, progress bar, 12 tables
13. open http://127.0.0.1:8000/search
14. type a query, pick a model/function, click Search
```

Steps 11–12 are optional on a checkout that already contains `data/indexes`: the index
is loaded at startup, and search works immediately. You only need to load the corpus for
snippets and for regeneration. Step 12 rewrites the tracked index binaries.

### 17.2 Login sequence

```text
browser                        FastAPI                        auth
  │  POST /api/auth/login         │                             │
  │  {username, password}         │                             │
  ├──────────────────────────────►│  security_middleware        │
  │                               │  (415 unless JSON)          │
  │                               ├─ _client_ip(request)        │
  │                               ├─ is_rate_limited(u, ip) ───►│
  │                               │◄──────── false ─────────────┤
  │                               ├─ authenticate(u, p) ───────►│
  │                               │     load_users()            │
  │                               │     verify_password(scrypt) │
  │                               │◄──────── role / None ───────┤
  │                               ├─ clear_failures(u, ip) ────►│
  │                               ├─ create_session(u) ────────►│
  │                               │◄──────── token.HMAC ────────┤
  │◄── 200 {username, role} ──────┤                             │
  │    Set-Cookie: ...; HttpOnly; SameSite=Strict; Secure       │
```

The browser then navigates to `/` or `/search` based on the role (or to a validated
`next` path).

### 17.3 Corpus load and index generation

```text
POST /api/dataset/load
  └─ ingestion.load_documents()
       ├─ sorted(data/reuters/source/*)
       ├─ latin-1 read
       ├─ _records() → (header, body)
       ├─ _newid()   → digit-only IDs
       └─ _text()    → <TEXT> else <BODY>
     STATE["docs"] = corpus
     response {files, documents, duplicates, empty_text}

POST /api/index/generate {"steps": [...]}
  ├─ require corpus, no running job, known steps
  ├─ job_id = uuid4().hex
  ├─ STATE["jobs"][job_id] = {queued, "Queued", 0, total}
  ├─ BackgroundTasks.add_task(_generate, job_id, steps)
  └─ 200 {job_id}

_generate (background thread)
  ├─ stage "NLP pipeline"
  │    for each document: nlp.run_pipeline(text, steps)
  │    progress updated every 500 documents
  ├─ stage "Building the 12 tables"
  │    indexing.build_tables(token_lists)
  │      vocabulary → counts → IDF → TF → 4 models × 3 reps
  ├─ stage "Saving to disk"
  │    storage.save_index(...) → staging dir → swap
  ├─ _set_index(LoadedIndex(...))
  │    Searcher(index): norms for 4 models, presence matrix, term map
  └─ job {done, "Done", counts}

GET /api/jobs/<id>   (polled every 500 ms by the admin page)
```

The stages are user-visible strings. The admin UI appends `done / total documents` only
when the stage starts with `"NLP"`, so renaming that stage requires a matching change in
`admin.html`.

### 17.4 Search sequence

```text
POST /api/search
  {query, model, function, top_k, boolean_mode}
  │
  ├─ Pydantic: query 1–500 chars, model/function/mode in Literal sets, top_k 1–100
  ├─ no index → 503
  ├─ Searcher.search(...)
  │    ├─ validate model/function/mode/top_k again
  │    ├─ nlp.run_pipeline(query, manifest steps)
  │    ├─ map tokens → term IDs, count known, collect ≤20 unknown
  │    ├─ no known term → {message: "No query term belongs to the vocabulary."}
  │    ├─ build query vector (F/TF/IDF/TFIDF)
  │    ├─ cosine | dot | boolean scores
  │    ├─ matched = distinct query terms present per document
  │    ├─ candidates = score > 0
  │    ├─ argpartition threshold + lexsort (score, matched, doc index)
  │    └─ top_k results {rank, doc_id, score, matched}
  ├─ attach snippet from STATE["docs"] via tag_clean(raw)[:240]
  └─ 200 {model, function, boolean_mode, query_tokens, query_terms,
          unknown_tokens, total_matches, results, message}
```

### 17.5 Behavior across a restart

| State | Before restart | After restart |
|---|---|---|
| Index | loaded | loaded from disk at startup (if valid) |
| Searcher | ready | rebuilt in `lifespan` |
| Corpus | in memory | **empty** until **Load corpus** |
| Snippets | populated | empty until the corpus is loaded |
| Sessions | active | gone; everyone must log in again |
| Jobs | visible | gone |
| Rate-limit counters | active | reset |
| `index_error` | cleared on success | set if the on-disk index is unreadable |

Search keeps working across a restart because the index is self-contained. Only the
human-readable extras (snippets) and the ability to regenerate require the corpus.

### 17.6 Changing a user while they are signed in

```text
set-password / disable / delete / logout-everywhere
  └─ session_version += 1 (or account becomes inactive)
       ├─ in-memory sessions purged
       └─ any surviving cookie fails get_session on the next request → 401

set-role (default)
  └─ role updated in the store, sessions untouched
       └─ next request re-reads the role → new permissions immediately
```

The asymmetry is deliberate: role changes are cheap and reversible, so they apply live;
credential and lifecycle changes are security events, so they force re-authentication.

---

## 18. Security model

### 18.1 Trust boundaries

```text
untrusted                │ trusted process
─────────────────────────┼──────────────────────────────────────────────
browser / curl           │ FastAPI app
  cookies                │   HMAC + in-memory token lookup
  JSON bodies            │   Pydantic validation, 8 KiB cap
  X-Forwarded-For        │   honored only from REUTERS_IR_TRUSTED_PROXIES
  query strings          │   typed/clamped in routes
  usernames in logs      │   repr-escaped helper exists (partially used)
─────────────────────────┼──────────────────────────────────────────────
data/reuters/source      │ parsed as data, never executed
data/indexes             │ shape/version validated on load
data/auth/users.json     │ atomic writes, 0600 where supported
```

### 18.2 Controls by threat

| Threat | Control | Where |
|---|---|---|
| Password theft from disk | scrypt hashes, per-password salt, no plaintext | `auth.hash_password` |
| Offline brute force | `N=2^14, r=8, p=1` scrypt cost | `auth` constants |
| Timing-based user enumeration | dummy hash verified for missing users | `auth.authenticate` |
| Online password guessing | 5 failures / 60 s per username **and** per IP | `auth.is_rate_limited` |
| Session forgery | 32-byte random token + HMAC-SHA256 signature | `auth._sign` |
| Cookie tampering | constant-time signature comparison | `auth._token_from_cookie` |
| Stolen cookie replay after reset | `session_version` bump + purge | `auth._update_user` |
| Privilege escalation by stale role | role re-read from the store on every request | `auth.get_session` |
| XSS via document text or terms | `esc()` on every interpolated label; CSP | templates |
| Clickjacking | `X-Frame-Options: DENY` | `SECURITY_HEADERS` |
| MIME sniffing | `X-Content-Type-Options: nosniff` | `SECURITY_HEADERS` |
| Mixed-content / downgrade | `Secure` cookie, HSTS when HTTPS | `_hsts_required` |
| CSRF via form posts | JSON-only POSTs + `SameSite=Strict` | middleware + cookie |
| Request-body exhaustion | 8 KiB cap with 413 | `BodySizeLimitMiddleware` |
| Log injection | `_log_value` repr/truncation helper; control chars rejected in passwords | `main.py`, `LoginRequest` |
| Path traversal in `next` | only same-origin paths accepted | `login.html` `destination` |
| Untrusted proxy spoofing | forwarded headers ignored unless peer is trusted | `_client_ip` |
| Corrupt/malicious index files | format/version and shape checks | `storage.load_index` |

### 18.3 Authorization matrix

| Route | Anonymous | `user` | `admin` |
|---|---|---|---|
| `GET /login` | 200 | 303 → home | 303 → `/` |
| `POST /api/auth/login` | 200/401/429 | same | same |
| `POST /api/auth/logout` | 200 | 200 | 200 |
| `GET /health` | 200 | 200 | 200 |
| `GET /` | 303 → `/login` | 303 → `/search` | 200 |
| `GET /search` | 303 → `/login` | 200 | 200 |
| `GET /api/auth/me` | 401 | 200 | 200 |
| `GET /api/state` | 401 | 200 | 200 |
| `GET /api/search/options` | 401 | 200 | 200 |
| `POST /api/search` | 401 | 200 | 200 |
| `POST /api/dataset/*` | 401 | 403 | 200 |
| `POST /api/index/generate` | 401 | 403 | 200/409 |
| `GET /api/jobs/{id}` | 401 | 403 | 200/404 |
| `GET /api/tables*` | 401 | 403 | 200/404 |
| `GET /api/grid/*` | 401 | 403 | 200/404 |

API routes answer `401`/`403`; page routes answer `303` redirects. That split is why
`current_user` and `current_page_user` both exist.

### 18.4 Residual risks

- **No CSRF token.** `SameSite=Strict` and the JSON content-type requirement block the
  common form-based attacks, but a same-site XSS or a browser that ignores `SameSite`
  would bypass them.
- **Single symmetric secret.** Anyone who reads `REUTERS_IR_SECRET` can forge a cookie
  signature, though they still cannot insert a token into `_SESSIONS`. Rotating the
  secret logs everyone out.
- **In-memory sessions.** A restart is a global logout; multiple workers would each have
  their own session map and rate-limit counters.
- **No MFA, lockout persistence, or audit trail.** Rate limiting is per process and
  resets on restart.
- **Admin-only table browsing.** The full matrices (including every term and weight) are
  exposed to admins; there is no per-dataset ACL.
- **Password policy is length-only** (minimum 12). There is no breach-list check or
  complexity rule.
- **The corpus and index are trusted local files.** A malicious SGM file could exhaust
  memory during parsing; a malicious index is limited to shape checks, not content
  sanity.

---

## 19. Known limitations and gotchas

### 19.1 Operational

| Symptom | Cause | Fix |
|---|---|---|
| Server exits at import with a `RuntimeError` about `REUTERS_IR_SECRET` | secret missing or shorter than 32 chars | export a 32+ character secret in the same shell |
| Login returns 200 but the next request is 401 | `Secure` cookie over plain HTTP | `export REUTERS_IR_COOKIE_SECURE=0` and restart |
| **Load corpus** returns 415 | POST without JSON content type | the page now sends it; for curl add `-H 'Content-Type: application/json' -d '{}'` |
| **Generate** returns 409 | corpus not loaded, or a job is already running | load the corpus; wait for the running job |
| Search results have empty snippets after a restart | corpus is not persisted | load the corpus again |
| Admin page says "Unreadable index" | format/version mismatch or corrupt files | regenerate, or restore the tracked index |
| Everyone is logged out after a restart | sessions are in memory | expected; log in again |
| Only one user can log in from behind a proxy | all requests share the proxy IP and hit the 5/60 s limit | set `REUTERS_IR_TRUSTED_PROXIES` |
| `.venv/bin/python -m app.auth` fails at import | same secret requirement as the server | export the secret first |

### 19.2 Behavioral

- **Pure numbers are not searchable.** `normalize` drops tokens with no letter, so
  `1987`, `155`, and `26` never enter the vocabulary. `100k` survives because of the
  `k`.
- **Query preprocessing follows the index.** If the index was built with stemming and
  lemmatization, queries are stemmed and lemmatized too. Changing the steps without
  regenerating does nothing; regenerating changes both sides at once.
- **Unknown query tokens are silently ignored for scoring.** They are reported (up to
  20 distinct) but do not contribute to `total_matches`.
- **`matched` counts distinct terms, not occurrences.** A document containing `oil`
  fifty times still shows `matched: 1` for the query `oil prices` if it lacks `prices`.
- **Boolean AND is all-or-nothing.** A query with one unknown term can never satisfy
  AND, because the unknown term is not in the vocabulary at all; AND only requires the
  *known* distinct terms.
- **Ties at the top-k cutoff are resolved by matched count, then document order.** The
  `argpartition` threshold can retain more than `top_k` candidates, but the final slice
  returns exactly `top_k`.
- **`total_matches` is not the number of returned rows.** It is the count of documents
  with a positive score before the cut.
- **The `IDF` model ignores frequency.** Two documents containing a term once and ten
  times get the same contribution from that term; only `TFIDF` differentiates them.
- **TF uses the row maximum.** A long document is not penalized for length, but a
  document whose top term occurs once has every `TF` equal to 1.
- **Zero-IDF terms would vanish from `IDF`/`TFIDF`.** They would still count toward
  `matched` and boolean matches, because those use the presence matrix, not the weighted
  one. This does not happen in the current corpus.
- **Empty-text documents inflate `N`.** They contribute to IDF denominators but can
  never be retrieved.
- **Snippets start at the beginning of the article.** They are not centered on the
  matched terms, so a match deep in a long article may not be visible.
- **The admin page has no link to `/search`, and the search page has no link to `/`.**
  Both are reachable by typing the URL.

### 19.3 Maintenance hazards

- **The option lists are duplicated in six places.** `storage.MODELS/REPRESENTATIONS`,
  `search.MODELS/FUNCTIONS/BOOLEAN_MODES`, `main.SearchRequest` and
  `/api/search/options`, `admin.html` (`MODELS`/`REPS`/`STAGES`), `client.html` label
  maps, and `nlp.STAGES`. Adding a model, representation, function, mode, or stage
  requires touching all relevant sites.
- **"Building the 12 tables" is hardcoded** in `_generate`. Changing the number of
  models or representations makes it wrong.
- **The `"NLP"` stage prefix is a UI contract.** `admin.html` checks
  `stage.startsWith("NLP")` to decide whether to show document progress.
- **`requirements.txt` omits NLTK**, even though `app/nlp.py` imports it. A fresh
  `pip install -r requirements.txt` produces an app that fails at import.
- **The index is tracked in git** (about 154 MB). Regenerating rewrites tracked binaries;
  stage them only when the index change is intentional.
- **Changing the on-disk layout requires bumping both `FORMAT` and `VERSION`.** Otherwise
  old indexes load with wrong semantics or fail confusingly.
- **`conftest.py` clears `_FAILURES` but not `_ADDRESS_FAILURES`.** Tests that exhaust
  the per-address limit could leak state into later tests.
- **No linter, formatter, type checker, or CI.** Style and types are by convention.
- **`_log_value` exists but is not used by the login routes**, which interpolate
  usernames directly. Usernames are validated to a safe character set on login, so this
  is currently benign, but new log sites should use the helper.
- **The table entry API paginates entries, not rows.** A page can contain entries from
  many rows, and `row_pos` is recovered by binary search over `indptr`. This is correct
  but easy to misread when comparing with the grid view.
- **The grid API supports only `docs_terms` and `terms_docs`.** `inverted` has no
  rectangular form; the UI falls back to the entry list.
- **Bodyless POSTs still need a JSON content type.** This surprises curl users and any
  new frontend code.

### 19.4 Things that look like bugs but are not

| Observation | Explanation |
|---|---|
| All 12 tables report the same `nnz` | no term occurs in every document, so no zero-IDF entries were removed |
| `F` and `TF` matrices have identical sparsity | both derive from the same count matrix; only values differ |
| `inverted` and `terms_docs` have identical byte counts | `inverted` is the CSR arrays of `terms_docs` |
| A document with many matches can rank below one with fewer | score is primary; `matched` only breaks ties |
| Boolean OR scores are fractions, not counts | the score is `matched / distinct query terms` |
| Search works but snippets are blank | the index is loaded; the corpus is not |
| `document_count` is 21,578 while `loaded_documents` is 0 | the index is persisted; the corpus is not |
| The admin page shows a "No index" badge after a failed load | `index_error` is surfaced in the generation message area |

---

## 20. Glossary

| Term | Meaning in this project |
|---|---|
| **SGM** | The Reuters file format: SGML-like records wrapped in `<REUTERS>...</REUTERS>` with a `NEWID` attribute. |
| **NEWID** | The Reuters document identifier. Only digit-only values are accepted; it is the public document ID in results. |
| **Corpus** | The parsed mapping `{NEWID: text}` plus counters, held in `STATE["docs"]`. |
| **Token** | A whitespace-separated unit after preprocessing; the vocabulary is the sorted set of all tokens. |
| **Vocabulary** | The 32,650 distinct tokens; positions in the sorted tuple are the term IDs used by every matrix. |
| **Term ID** | The integer column index of a term in `docs_terms` (and row index in `terms_docs`). |
| **Document ID** | The integer row index in `docs_terms`; maps to a NEWID through `doc_ids`. |
| **Model** | One of the four weightings: `F`, `TF`, `IDF`, `TFIDF`. |
| **Representation** | One of the three storage layouts: `docs_terms`, `terms_docs`, `inverted`. |
| **Table** | A (model, representation) pair; 4 × 3 = 12. |
| **CSR** | Compressed Sparse Row: `indptr`, `indices`, `data` arrays; the storage format for all matrices. |
| **Postings** | The inverted-list view: for each term, the documents containing it and their weights. |
| **`indptr`** | Row offsets; row `r` owns entries `indptr[r]:indptr[r+1]`. |
| **`nnz`** | Number of stored (non-zero) entries; `indptr[-1]`. |
| **`df(t)`** | Document frequency: how many documents contain term `t`. |
| **`N`** | Number of documents, including empty-text ones (21,578). |
| **IDF** | Inverse document frequency, `ln(N/df)`, unsmoothed. |
| **TF** | Term frequency normalized by the document's maximum term count. |
| **TFIDF** | `TF × IDF`, with zero-IDF entries removed. |
| **Cosine** | `dot(d,q) / (‖d‖·‖q‖)`, clipped to `[0,1]`, zero for zero denominators. |
| **Dot product** | `Σ d[t]·q[t]`; unbounded, favors longer/heavier documents. |
| **Boolean OR** | Score `matched / |Q|`; at least one query term. |
| **Boolean AND** | Score `1` only if every distinct query term is present, else `0`. |
| **`matched`** | Number of distinct query terms present in a document. |
| **`total_matches`** | Number of documents with a positive score, before the top-k cut. |
| **`top_k`** | Maximum number of results returned; 1–100, default 10. |
| **Snippet** | First 240 characters of the tag-cleaned document text; empty if the corpus is not loaded. |
| **Manifest** | `manifest.json`: format, version, counts, preprocessing steps, model/representation lists, compression flag. |
| **Staging swap** | Write to `indexes.staging-<hex>`, then `os.replace` into place; a failed save leaves the old index intact. |
| **`STATE`** | The single in-process dictionary holding corpus, index, searcher, error, and jobs. |
| **Job** | A generation task record: `status`, `stage`, `done`, `total`, and on completion counts or an error. |
| **Session** | A random token plus HMAC signature stored in `_SESSIONS`, valid for 8 hours absolute. |
| **`session_version`** | Per-user counter; incrementing it invalidates every existing session for that user. |
| **Tombstone** | A deleted user's record (`deleted: true`, disabled, bumped version) that blocks replay of old tokens. |
| **Rate limit** | 5 failed logins per 60 seconds, counted per username and per client address. |
| **Trusted proxy** | An IP/CIDR in `REUTERS_IR_TRUSTED_PROXIES` whose `X-Forwarded-For` is honored. |
| **Admin** | Role allowed on `/` and every `/api/dataset`, `/api/index`, `/api/jobs`, `/api/tables`, `/api/grid` route. |
| **User** | Role allowed on `/search`, `/api/search`, `/api/search/options`, `/api/state`, `/api/auth/me`. |

---

## Appendix A — File-by-file index

| File | Lines (approx.) | Role | Section |
|---|---|---|---|
| `app/ingestion.py` | 83 | SGM parsing into `{NEWID: text}` | [4](#4-feature-1--corpus-ingestion-appingestionpy) |
| `app/nlp.py` | 111 | Five-stage preprocessing pipeline | [5](#5-feature-2--text-preprocessing-appnlppy) |
| `app/indexing.py` | 128 | Four models × three representations | [6](#6-feature-3--index-construction-appindexingpy) |
| `app/storage.py` | 148 | Versioned persistence with staging swap | [7](#7-feature-4--index-persistence-appstoragepy) |
| `app/similarity.py` | 53 | Norms, presence, dot, cosine, boolean | [8](#8-feature-5--similarity-functions-appsimilaritypy) |
| `app/search.py` | 170 | Query preprocessing, scoring, ranking | [9](#9-feature-6--search-engine-appsearchpy) |
| `app/auth.py` | 571 | Users, scrypt, sessions, rate limits, CLI | [10](#10-feature-7--authentication-users-and-sessions-appauthpy) |
| `app/main.py` | 664 | Routes, middleware, STATE, jobs | [11](#11-feature-8--http-api-and-middleware-appmainpy) |
| `app/templates/admin.html` | 610 | Admin workbench | [12](#12-feature-9--admin-ui-apptemplatesadminhtml) |
| `app/templates/client.html` | 463 | Search workbench | [13](#13-feature-10--search-ui-apptemplatesclienthtml) |
| `app/templates/login.html` | 186 | Login form | [14](#14-feature-11--login-ui-apptemplatesloginhtml) |
| `tests/conftest.py` | 59 | Test fixtures | [15](#15-feature-12--tests) |
| `tests/test_auth_sessions.py` | 107 | Session/role/revocation tests | [15](#15-feature-12--tests) |

## Appendix B — API quick reference

```text
GET  /login                              page, public
POST /api/auth/login                     {username, password} → {username, role} + cookie
POST /api/auth/logout                    {} → {status}
GET  /api/auth/me                        → {username, role}
GET  /                                   page, admin
GET  /search                             page, any session
GET  /health                             → {status: "ok"}
GET  /api/state                          → loaded_documents, index_ready, index_error,
                                           document_count, vocabulary_size, steps
POST /api/dataset/load                   {} → {files, documents, duplicates, empty_text}
POST /api/dataset/clear                  {} → {status}
POST /api/index/generate                 {steps: [...]} → {job_id}
GET  /api/jobs/{job_id}                  → job dict
GET  /api/tables                         → [{model, representation, rows, cols, nnz, bytes}]
GET  /api/tables/{model}/{rep}           ?offset&limit → {total, offset, items}
GET  /api/grid/{model}/{rep}             ?row_offset&row_count&col_offset&col_count
GET  /api/search/options                 → models, functions, boolean_modes, defaults
POST /api/search                         {query, model, function, top_k, boolean_mode?}
                                         → results with snippets
```

All POSTs require `Content-Type: application/json`; bodies are capped at 8 KiB.

## Appendix C — Command cheat sheet

```bash
# environment
export REUTERS_IR_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export REUTERS_IR_COOKIE_SECURE=0          # plain-HTTP localhost only

# setup
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install nltk
.venv/bin/python -m nltk.downloader stopwords wordnet

# users
.venv/bin/python -m app.auth create-user alice --role admin
.venv/bin/python -m app.auth list-users
.venv/bin/python -m app.auth set-password alice
.venv/bin/python -m app.auth set-role alice --role user
.venv/bin/python -m app.auth logout-everywhere alice

# run and test
.venv/bin/uvicorn app.main:app --reload
.venv/bin/python -m pytest -q

# inspect the index
.venv/bin/python - <<'PY'
import json
from app import storage
print(json.loads((storage.INDEX_DIR / "manifest.json").read_text()))
PY
```

---

*End of document.*





