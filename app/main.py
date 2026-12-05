from __future__ import annotations

import csv
import io
import ipaddress
import json
import logging
import os
import re
import unicodedata
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app import auth, corpus, indexing, ingestion, nlp, settings as search_settings, storage, userdata
from app.search import MAX_TOP_K, QueryTooLarge, Searcher
from app.similarity import FUNCTIONS

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = ROOT / "frontend" / "dist"
FRONTEND_INDEX = FRONTEND_DIST / "index.html"
FRONTEND_ASSETS = FRONTEND_DIST / "assets"
FRONTEND_ASSETS.mkdir(parents=True, exist_ok=True)
STATIC_DIR = ROOT / "app" / "static"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)
MAX_PAGE = 200
MAX_BODY_BYTES = 8 * 1024
HSTS_MAX_AGE = 31_536_000
MAX_HISTORY_RESULTS = 500

logger = logging.getLogger("reuters_ir.auth")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'; object-src 'none'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
}

STATE: dict = {
    "docs": None,
    "full_document_count": 0,
    "index": None,
    "searcher": None,
    "index_error": None,
    "settings_error": None,
    "jobs": {},
}


def configure_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    configured = any(getattr(handler, "_reuters_ir", False) for handler in root.handlers)
    if not configured:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler._reuters_ir = True
        root.addHandler(handler)
    logging.getLogger("reuters_ir").setLevel(logging.INFO)


def _parse_networks(raw: str) -> tuple:
    networks = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError as exc:
            raise RuntimeError(
                f"REUTERS_IR_TRUSTED_PROXIES contains an invalid address or network: {item!r}"
            ) from exc
    return tuple(networks)


@lru_cache(maxsize=8)
def _trusted_networks(raw: str) -> tuple:
    return _parse_networks(raw)


def _configured_trusted_proxies() -> tuple:
    return _trusted_networks(os.environ.get("REUTERS_IR_TRUSTED_PROXIES", ""))


def _as_ip(address: str):
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return None
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped:
        return parsed.ipv4_mapped
    return parsed


def _is_trusted_proxy(address: str) -> bool:
    parsed = _as_ip(address)
    if parsed is None:
        return False
    return any(parsed in network for network in _configured_trusted_proxies())


def _parse_forwarded_for(value: str) -> list[str] | None:
    hops = []
    for part in value.split(","):
        text = part.strip()
        if not text:
            continue
        if text.startswith("["):
            end = text.find("]")
            if end == -1:
                return None
            text = text[1:end]
        elif text.count(":") == 1:
            host, port = text.rsplit(":", 1)
            if port.isdigit():
                text = host
        if _as_ip(text) is None:
            return None
        hops.append(text)
    return hops


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if not _is_trusted_proxy(peer):
        return peer
    hops = _parse_forwarded_for(request.headers.get("x-forwarded-for", ""))
    if not hops:
        return peer
    for hop in reversed(hops):
        if not _is_trusted_proxy(hop):
            return hop
    return hops[0]


def _hsts_required(request: Request) -> bool:
    return request.url.scheme == "https" or os.environ.get("REUTERS_IR_COOKIE_SECURE") == "1"


class BodySizeLimitMiddleware:
    def __init__(self, app, max_body_size: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > self.max_body_size:
                response = JSONResponse({"detail": "Request body too large."}, status_code=413)
                await response(scope, receive, send)
                return
            if not message.get("more_body", False):
                break
        payload = bytes(body)
        pending = payload

        async def replay():
            nonlocal pending
            if pending is not None:
                message = {"type": "http.request", "body": pending, "more_body": False}
                pending = None
                return message
            return await receive()

        await self.app(scope, replay, send)


def current_user(request: Request) -> dict:
    session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
    if session is None:
        raise HTTPException(401, "Authentication required.")
    return session


def optional_user(request: Request) -> dict | None:
    return auth.get_session(request.cookies.get(auth.SESSION_COOKIE))


def current_page_user(request: Request) -> dict:
    session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
    if session is None:
        next_path = quote(request.url.path, safe="/")
        raise HTTPException(303, headers={"Location": f"/login?next={next_path}"})
    return session


def require_admin(request: Request, user: dict = Depends(current_user)) -> dict:
    if user["role"] != "admin":
        logger.warning(
            "Administrator access denied (403) for %s from %s on %s",
            user["username"], _client_ip(request), request.url.path,
        )
        raise HTTPException(403, "Administrator access required.")
    return user


def require_page_admin(request: Request, user: dict = Depends(current_page_user)) -> dict:
    if user["role"] != "admin":
        logger.warning(
            "Administrator access denied (redirect) for %s from %s on %s",
            user["username"], _client_ip(request), request.url.path,
        )
        raise HTTPException(303, headers={"Location": "/search"})
    return user


def _safe_settings() -> dict:
    try:
        value = search_settings.load_settings()
    except ValueError as exc:
        STATE["settings_error"] = str(exc)
        return dict(search_settings.DEFAULTS)
    STATE["settings_error"] = None
    return value


def _set_index(index) -> None:
    STATE["index"] = index
    STATE["searcher"] = Searcher(index) if index is not None else None


def _load_named_index(name: str):
    return storage.load_index(index_name=name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    settings = _safe_settings()
    try:
        _set_index(_load_named_index(settings["index"]))
    except FileNotFoundError:
        pass
    except Exception as exc:
        STATE["index_error"] = str(exc)
    yield


app = FastAPI(title="Reuters IR", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/assets", StaticFiles(directory=FRONTEND_ASSETS), name="frontend-assets")
app.mount("/reports", StaticFiles(directory=REPORTS_DIR), name="reports")
app.add_middleware(BodySizeLimitMiddleware, max_body_size=MAX_BODY_BYTES)


def _with_security_headers(response, request: Request | None = None):
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value
    if request is not None and _hsts_required(request):
        response.headers["Strict-Transport-Security"] = f"max-age={HSTS_MAX_AGE}; includeSubDomains"
    return response


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    if request.method == "POST":
        content_type = request.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            return _with_security_headers(
                JSONResponse(
                    status_code=415,
                    content={"detail": "Unsupported content type. Use application/json."},
                ),
                request,
            )
    response = await call_next(request)
    return _with_security_headers(response, request)


USERNAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        if USERNAME_RE.fullmatch(value) is None:
            raise ValueError("Username may contain only letters, digits, dots, dashes, and underscores.")
        return value

    @field_validator("password")
    @classmethod
    def reject_control_characters(cls, value: str) -> str:
        if CONTROL_RE.search(value) is not None or any(
            unicodedata.category(char) == "Cc" for char in value
        ):
            raise ValueError("Password must not contain control characters.")
        return value


class RegisterRequest(LoginRequest):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    password: str = Field(min_length=12, max_length=256)


class GenerateRequest(BaseModel):
    index_name: str = Field(default=storage.DEFAULT_INDEX_NAME, max_length=64)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    test_class: str | None = Field(default=None, max_length=64)


class RelevanceRequest(BaseModel):
    relevant: list[int | str] = Field(default_factory=list, max_length=MAX_HISTORY_RESULTS)


class SearchSettingsRequest(BaseModel):
    index: str = Field(min_length=1, max_length=64)
    model: Literal["BoW", "F", "TF", "TF-IDF"]
    matching: Literal["and", "or", "dot", "cosine", "dice", "jaccard", "euclidean"]
    max_query_terms: int = Field(ge=1, le=100)
    on_exceed: Literal["refuse", "truncate"]
    k: int = Field(ge=1, le=100)


def _set_session_cookie(response: Response, username: str) -> bool:
    cookie = auth.create_session(username)
    if cookie is None:
        return False
    response.set_cookie(
        auth.SESSION_COOKIE,
        cookie,
        max_age=auth.SESSION_TTL,
        path="/",
        httponly=True,
        samesite="strict",
        secure=auth.COOKIE_SECURE,
    )
    return True


def _spa_response(fallback: str) -> HTMLResponse:
    """Serve the Vite shell with a route-specific no-JavaScript fallback."""
    try:
        shell = FRONTEND_INDEX.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise HTTPException(
            503,
            "Frontend build missing. Run `cd frontend && npm run build` first.",
        ) from exc
    if "</body>" in shell:
        shell = shell.replace("</body>", f"<noscript>{fallback}</noscript></body>", 1)
    else:
        shell += f"<noscript>{fallback}</noscript>"
    return HTMLResponse(shell)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
    if session is not None:
        target = "/" if session["role"] == "admin" else "/search"
        return RedirectResponse(target, status_code=303)
    return _spa_response("Sign in requires JavaScript. <a href=\"/register\">Create account</a> or <a href=\"/search\">search as a guest</a>.")


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
    if session is not None:
        target = "/" if session["role"] == "admin" else "/search"
        return RedirectResponse(target, status_code=303)
    return _spa_response("Registration requires JavaScript. <a href=\"/register\">Create account</a> or <a href=\"/login\">sign in</a>.")


@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    ip = _client_ip(request)
    if auth.is_rate_limited(req.username, ip):
        logger.warning("Login blocked (429) for %s from %s", req.username, ip)
        raise HTTPException(429, "Too many attempts. Try again in a minute.")
    role = auth.authenticate(req.username, req.password)
    if role is None:
        auth.record_failure(req.username, ip)
        logger.warning("Failed login for %s from %s", req.username, ip)
        raise HTTPException(401, "Incorrect username or password.")
    auth.clear_failures(req.username, ip)
    response = JSONResponse({"username": req.username, "role": role})
    if not _set_session_cookie(response, req.username):
        raise HTTPException(401, "Incorrect username or password.")
    logger.info("Successful login for %s (%s) from %s", req.username, role, ip)
    return response


@app.post("/api/auth/register")
def register(req: RegisterRequest, request: Request):
    ip = _client_ip(request)
    if auth.is_rate_limited(req.username, ip):
        raise HTTPException(429, "Too many attempts. Try again in a minute.")
    try:
        auth.create_user(req.username, req.password, "user")
    except ValueError as exc:
        auth.record_failure(req.username, ip)
        raise HTTPException(400, str(exc)) from exc
    auth.clear_failures(req.username, ip)
    logger.info("New user registered: %s from %s", req.username, ip)
    response = JSONResponse({"username": req.username, "role": "user"}, status_code=201)
    if not _set_session_cookie(response, req.username):
        raise HTTPException(500, "Account created but the session could not be started.")
    return response


@app.post("/api/auth/logout")
def logout(request: Request):
    cookie = request.cookies.get(auth.SESSION_COOKIE)
    session = auth.get_session(cookie)
    auth.destroy_session(cookie)
    logger.info("Logout for %s from %s", session["username"] if session else "no session", _client_ip(request))
    response = JSONResponse({"status": "ok"})
    response.delete_cookie(
        auth.SESSION_COOKIE, path="/", secure=auth.COOKIE_SECURE,
        httponly=True, samesite="strict",
    )
    return response


@app.get("/api/auth/me")
def me(user: dict = Depends(current_user)):
    return {"username": user["username"], "role": user["role"]}


@app.get("/", response_class=HTMLResponse)
def admin_page(user: dict = Depends(require_page_admin)):
    return _spa_response(
        "Administration requires JavaScript. Index tables and "
        "Paramètres de recherche are available in the React shell."
    )


@app.get("/search", response_class=HTMLResponse)
def search_page(request: Request):
    return _spa_response("Search requires JavaScript. Sign in or enable JavaScript to search.")


@app.get("/profile", response_class=HTMLResponse)
def profile_page(user: dict = Depends(current_page_user)):
    return _spa_response("Profile requires JavaScript. Sign in to view your search history.")


@app.get("/saved", response_class=HTMLResponse)
def saved_page(user: dict = Depends(current_page_user)):
    return _spa_response("Saved searches require JavaScript. Sign in to view saved searches.")


@app.get("/evaluation", response_class=HTMLResponse)
def evaluation_page(user: dict = Depends(require_page_admin)):
    return _spa_response("Evaluation requires JavaScript. Sign in to view the evaluation reports.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/state")
def state():
    index = STATE["index"]
    settings = _safe_settings()
    classes = (
        index.manifest.get("class_counts", {}) if index is not None
        else (STATE["docs"]["class_counts"] if STATE["docs"] else {})
    )
    return {
        "loaded_documents": len(STATE["docs"]["documents"]) if STATE["docs"] else 0,
        "full_document_count": STATE["full_document_count"],
        "index_ready": index is not None,
        "index_error": STATE["index_error"],
        "settings_error": STATE["settings_error"],
        "index_name": index.manifest.get("name") if index else settings["index"],
        "document_count": len(index.doc_ids) if index else 0,
        "vocabulary_size": len(index.vocab) if index else 0,
        "steps": list(index.manifest.get("preprocessing", {}).get("steps", [])) if index else list(nlp.PIPELINE_STEPS),
        "classes": list(corpus.WORKING_CLASSES),
        "class_counts": classes,
        "settings": settings,
        "jobs": STATE["jobs"],
    }


@app.post("/api/dataset/load")
def load_dataset(user: dict = Depends(require_admin)):
    try:
        full = ingestion.load_documents()
        working = corpus.select_working_corpus(full)
        corpus.write_classes(working)
        corpus.write_qrels(working)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    STATE["docs"] = working
    STATE["full_document_count"] = len(full["documents"])
    return {
        "files": full["files"],
        "full_documents": len(full["documents"]),
        "documents": len(working["documents"]),
        "topic_documents": working["topic_documents"],
        "duplicates": full["duplicates"],
        "empty_text": working["empty_text"],
        "classes": list(corpus.WORKING_CLASSES),
        "class_counts": working["class_counts"],
    }


@app.post("/api/dataset/clear")
def clear_dataset(user: dict = Depends(require_admin)):
    STATE["docs"] = None
    STATE["full_document_count"] = 0
    STATE["jobs"] = {}
    return {"status": "ok"}


@app.post("/api/index/generate")
def generate(req: GenerateRequest, bg: BackgroundTasks, user: dict = Depends(require_admin)):
    if STATE["docs"] is None:
        raise HTTPException(409, "Load the corpus first.")
    if any(job["status"] in ("queued", "running") for job in STATE["jobs"].values()):
        raise HTTPException(409, "A generation is already running.")
    try:
        storage.resolve_index(req.index_name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    job_id = uuid.uuid4().hex
    total = len(STATE["docs"]["documents"])
    STATE["jobs"][job_id] = {"status": "queued", "stage": "Queued", "done": 0, "total": total}
    bg.add_task(_generate, job_id, req.index_name)
    return {"job_id": job_id}


def _generate(job_id: str, index_name: str) -> None:
    job = STATE["jobs"][job_id]
    try:
        documents = STATE["docs"]["documents"]
        doc_ids = sorted(documents, key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
        job.update(status="running", stage="NLP pipeline")
        token_lists = {}
        for number, doc_id in enumerate(doc_ids, 1):
            token_lists[doc_id] = nlp.run_pipeline(documents[doc_id], nlp.PIPELINE_STEPS)
            if number % 100 == 0 or number == len(doc_ids):
                job["done"] = number

        job.update(stage="Building the 4 models × 3 representations")
        _, vocab, idf, tables = indexing.build_index(token_lists, doc_ids)
        job.update(stage="Saving to disk")
        metadata = corpus.document_metadata(STATE["docs"])
        storage.save_index(
            tables, doc_ids, vocab, idf, metadata, nlp.PIPELINE_STEPS,
            index_name=index_name,
        )
        index = storage.load_index(index_name=index_name)
        _set_index(index)
        STATE["index_error"] = None
        job.update(
            status="done", stage="Done", done=len(doc_ids),
            document_count=len(doc_ids), vocabulary_size=len(vocab),
            index_name=index_name,
        )
    except Exception as exc:
        job.update(status="failed", stage="Failed", error=str(exc))


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, user: dict = Depends(require_admin)):
    job = STATE["jobs"].get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return job


def _require_index():
    if STATE["index"] is None:
        raise HTTPException(404, "No index has been generated.")
    return STATE["index"]


def _parts(index, model: str, rep: str):
    reps = index.tables[model]
    if rep == "inverted":
        return reps[rep], index.vocab, index.doc_ids
    if rep == "docs_terms":
        return reps[rep], index.doc_ids, index.vocab
    return reps[rep], index.vocab, index.doc_ids


def _nnz(rows) -> int:
    return sum(len(row) for row in rows)


@app.get("/api/tables")
def list_tables(user: dict = Depends(require_admin)):
    index = _require_index()
    out = []
    for model in storage.MODELS:
        for rep in storage.REPRESENTATIONS:
            rows, row_labels, col_labels = _parts(index, model, rep)
            nnz = _nnz(rows)
            out.append({
                "model": model,
                "representation": rep,
                "rows": len(row_labels),
                "cols": len(col_labels),
                "nnz": nnz,
                "bytes": nnz * 18,
            })
    return out


@app.get("/api/tables/{model}/{representation}")
def table_page(model: str, representation: str, offset: int = 0, limit: int = 100,
               user: dict = Depends(require_admin)):
    index = _require_index()
    if model not in storage.MODELS or representation not in storage.REPRESENTATIONS:
        raise HTTPException(404, "Unknown table.")
    limit = max(1, min(limit, MAX_PAGE))
    offset = max(0, offset)
    rows, row_labels, col_labels = _parts(index, model, representation)
    items = []
    total = sum(len(row) for row in rows)
    remaining = offset
    for row_index, row in enumerate(rows):
        if remaining >= len(row):
            remaining -= len(row)
            continue
        for entry in row[remaining:]:
            if len(items) >= limit:
                break
            items.append({
                "row": row_labels[row_index],
                "col": col_labels[entry[0]],
                "weight": entry[1],
            })
        remaining = 0
        if len(items) >= limit:
            break
    return {"total": total, "offset": min(offset, total), "items": items}


GRID_REPS = ("docs_terms", "terms_docs")


@app.get("/api/grid/{model}/{representation}")
def table_grid(model: str, representation: str,
               row_offset: int = 0, row_count: int = 25,
               col_offset: int = 0, col_count: int = 12,
               user: dict = Depends(require_admin)):
    index = _require_index()
    if model not in storage.MODELS or representation not in GRID_REPS:
        raise HTTPException(404, "Unknown matrix.")
    rows, row_labels, col_labels = _parts(index, model, representation)
    n_rows, n_cols = len(row_labels), len(col_labels)
    row_count = max(1, min(row_count, 50))
    col_count = max(1, min(col_count, 30))
    row_offset = min(max(0, row_offset), max(0, n_rows - 1))
    col_offset = min(max(0, col_offset), max(0, n_cols - 1))
    selected_rows = rows[row_offset:row_offset + row_count]
    block = []
    for row in selected_rows:
        values = [0.0] * col_count
        for entry in row:
            col_index, weight = entry
            if col_offset <= col_index < col_offset + col_count:
                values[col_index - col_offset] = weight
        block.append(values)
    return {
        "rows": n_rows,
        "cols": n_cols,
        "row_offset": row_offset,
        "col_offset": col_offset,
        "row_labels": list(row_labels[row_offset:row_offset + len(selected_rows)]),
        "col_labels": list(col_labels[col_offset:col_offset + col_count]),
        "values": block,
    }


@app.get("/api/search/options")
def search_options(user: dict | None = Depends(optional_user)):
    settings = _safe_settings()
    return {
        "settings": settings,
        "models": list(search_settings.MODELS),
        "functions": list(FUNCTIONS),
        "matching": list(search_settings.MATCHING),
        "boolean_modes": ["and", "or"],
        "policies": list(search_settings.POLICIES),
        "max_top_k": MAX_TOP_K,
        "test_queries": corpus.read_queries(),
        "authenticated": user is not None,
        "user": user["username"] if user else None,
        "role": user["role"] if user else "guest",
        "index_ready": STATE["index"] is not None,
        "index_name": STATE["index"].manifest.get("name") if STATE["index"] else settings["index"],
        "document_count": len(STATE["index"].doc_ids) if STATE["index"] else 0,
        "vocabulary_size": len(STATE["index"].vocab) if STATE["index"] else 0,
    }


def _searcher() -> Searcher:
    index = STATE["index"]
    if index is None:
        raise HTTPException(503, "No index loaded. Generate the index from the administration page.")
    if STATE["searcher"] is None:
        STATE["searcher"] = Searcher(index)
    return STATE["searcher"]


def _history_result(item: dict) -> dict:
    newid = item["doc_id"]
    return {
        "rank": item["rank"],
        "newid": int(newid) if str(newid).isdigit() else newid,
        "score": item["score"],
        "relevant": bool(item.get("relevant")),
        "title": item.get("title", ""),
        "classes": list(item.get("classes", [])),
        "snippet": item.get("snippet", ""),
        "snippet_html": item.get("snippet_html", ""),
    }


@app.post("/api/search")
def search_documents(req: SearchRequest, user: dict | None = Depends(optional_user)):
    searcher = _searcher()
    settings = _safe_settings()
    if req.test_class and req.test_class not in corpus.WORKING_CLASSES:
        raise HTTPException(400, f"Unknown test query: {req.test_class}")
    try:
        result = searcher.search(
            req.query,
            settings["model"],
            settings["matching"],
            top_k=settings["k"],
            max_query_terms=settings["max_query_terms"],
            on_exceed=settings["on_exceed"],
            relevant_class=req.test_class,
        )
    except QueryTooLarge as exc:
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    result["query_raw"] = req.query
    result["parameters"] = {
        "index": settings["index"],
        "model": result["model"],
        "matching": settings["matching"],
        "K": settings["k"],
        "max_query_terms": settings["max_query_terms"],
        "on_exceed": settings["on_exceed"],
    }
    result["test_class"] = req.test_class
    if req.test_class:
        result.setdefault("p_at_k", 0.0)
    result["guest"] = user is None

    if user is not None:
        history_results = [_history_result(item) for item in result["results"][:MAX_HISTORY_RESULTS]]
        entry = userdata.record_search(
            user["username"],
            req.query,
            result["query_terms"],
            result["parameters"],
            history_results,
            test_class=req.test_class,
            p_at_k=result.get("p_at_k"),
        )
        result["history_id"] = entry["id"]
        result["saved"] = False
        result["downloads"] = []
    return result


@app.get("/api/history")
def history(user: dict = Depends(current_user), saved: bool = False):
    entries = userdata.list_history(user["username"], saved_only=saved)
    return {"user": user["username"], "entries": entries}


@app.get("/api/saved")
def saved_searches(user: dict = Depends(current_user)):
    return {"user": user["username"], "entries": userdata.list_history(user["username"], saved_only=True)}


@app.get("/api/history/{entry_id}")
def history_entry(entry_id: str, user: dict = Depends(current_user)):
    found = userdata.get_entry(user["username"], entry_id)
    if found is None:
        raise HTTPException(404, "Unknown history entry.")
    return found[1]


@app.post("/api/history/{entry_id}/save")
def save_search(entry_id: str, user: dict = Depends(current_user)):
    try:
        entry = userdata.set_saved(user["username"], entry_id, True)
    except KeyError as exc:
        raise HTTPException(404, "Unknown history entry.") from exc
    return {"status": "ok", "entry": entry}


@app.delete("/api/history/{entry_id}")
def delete_search(entry_id: str, user: dict = Depends(current_user)):
    try:
        userdata.delete_entry(user["username"], entry_id)
    except KeyError as exc:
        raise HTTPException(404, "Unknown history entry.") from exc
    return {"status": "ok"}


@app.put("/api/history/{entry_id}/relevance")
def mark_relevance(entry_id: str, req: RelevanceRequest, user: dict = Depends(current_user)):
    try:
        entry = userdata.set_relevance(user["username"], entry_id, req.relevant)
    except KeyError as exc:
        raise HTTPException(404, "Unknown history entry.") from exc
    return {"status": "ok", "entry": entry}


@app.get("/api/profile")
def profile(user: dict = Depends(current_user)):
    return {
        "user": user["username"],
        "profile": userdata.profile(user["username"]),
        "history_count": len(userdata.list_history(user["username"])),
        "saved_count": len(userdata.list_history(user["username"], saved_only=True)),
    }


@app.get("/api/history/{entry_id}/download")
def download_history(entry_id: str, format: Literal["csv", "json"] = "csv",
                     user: dict = Depends(current_user)):
    found = userdata.get_entry(user["username"], entry_id)
    if found is None:
        raise HTTPException(404, "Unknown history entry.")
    _, entry = found
    filename = f"reuters_ir_{entry_id}.{format}"
    if format == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["rank", "newid", "title", "score", "relevant", "classes"])
        for result in entry.get("results", []):
            writer.writerow([
                result.get("rank"),
                result.get("newid"),
                result.get("title", ""),
                result.get("score"),
                result.get("relevant"),
                " ".join(result.get("classes", [])),
            ])
        content = buffer.getvalue()
        media_type = "text/csv; charset=utf-8"
    else:
        content = json.dumps(entry, ensure_ascii=False, indent=2) + "\n"
        media_type = "application/json"
    userdata.log_download(user["username"], entry_id, format, filename)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/settings/search")
def get_search_settings(user: dict = Depends(require_admin)):
    return {
        "settings": _safe_settings(),
        "indexes": storage.list_indexes(),
        "defaults": dict(search_settings.DEFAULTS),
        "models": list(search_settings.MODELS),
        "matching": list(search_settings.MATCHING),
        "policies": list(search_settings.POLICIES),
    }


@app.put("/api/settings/search")
def update_search_settings(req: SearchSettingsRequest, user: dict = Depends(require_admin)):
    try:
        candidate = search_settings.validate(req.model_dump())
        index = _load_named_index(candidate["index"])
    except FileNotFoundError as exc:
        raise HTTPException(400, "The selected index does not exist.") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        saved = search_settings.save_settings(candidate)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    _set_index(index)
    STATE["index_error"] = None
    return {"status": "ok", "settings": saved}


def _evaluation_payload() -> dict:
    results_path = REPORTS_DIR / "evaluation_results.json"
    if not results_path.is_file():
        return {"available": False, "figures": [], "summary": [], "agreement": []}
    try:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False, "figures": [], "summary": [], "agreement": []}
    rows = []
    for key, metrics in payload.get("configurations", {}).items():
        config_id, form = key.split("|")
        mean = metrics.get("mean", {})
        set_only = config_id.endswith(("-and", "-or"))
        rows.append({
            "configuration": config_id,
            "form": form,
            "MAP": "" if set_only else mean.get("MAP", 0.0),
            "P@10": mean.get("P@10", 0.0),
            "R@20": mean.get("R@20", 0.0),
            "F@20": mean.get("F@20", 0.0),
            "R-precision": "" if set_only else mean.get("R-precision", 0.0),
            "MRR": "" if set_only else mean.get("MRR", 0.0),
            "nDCG@10": "" if set_only else mean.get("nDCG@10", 0.0),
        })
    figures = [
        {"title": "11-point precision/recall by model", "url": "/reports/fig_models_pr.png"},
        {"title": "11-point precision/recall by matching function", "url": "/reports/fig_functions_pr.png"},
        {"title": "Average precision per query", "url": "/reports/fig_ap_histogram.png"},
        {"title": "Precision at k (1–50)", "url": "/reports/fig_precision_at_k.png"},
    ]
    agreement = []
    agreement_path = REPORTS_DIR / "trec_eval_agreement.csv"
    if agreement_path.is_file():
        with agreement_path.open(encoding="utf-8", newline="") as handle:
            agreement = list(csv.DictReader(handle))
    qnom_comparison = []
    qnom_path = REPORTS_DIR / "qnom_vs_qdesc.csv"
    if qnom_path.is_file():
        with qnom_path.open(encoding="utf-8", newline="") as handle:
            qnom_comparison = list(csv.DictReader(handle))
    return {
        "available": True,
        "generated": results_path.stat().st_mtime,
        "document_count": payload.get("document_count"),
        "vocabulary_size": payload.get("vocabulary_size"),
        "summary": rows,
        "qnom_vs_qdesc_url": "/reports/qnom_vs_qdesc.csv",
        "qnom_comparison": qnom_comparison,
        "summary_url": "/reports/summary.csv",
        "summary_markdown_url": "/reports/summary.md",
        "results_url": "/reports/evaluation_results.json",
        "figures": figures,
        "agreement": agreement,
    }


@app.get("/api/evaluation/summary")
def evaluation_summary(user: dict = Depends(require_admin)):
    """Administrator-compatible evaluation endpoint (unchanged authentication)."""
    return _evaluation_payload()


@app.get("/api/evaluation/overview")
def evaluation_overview(user: dict = Depends(require_admin)):
    """Read-only evaluation view for administrators."""
    return _evaluation_payload()
