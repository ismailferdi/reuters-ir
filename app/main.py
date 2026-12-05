import ipaddress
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

import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app import auth, indexing, ingestion, nlp, storage
from app.search import Searcher

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "app" / "templates" / "admin.html"
CLIENT_TEMPLATE = ROOT / "app" / "templates" / "client.html"
LOGIN_TEMPLATE = ROOT / "app" / "templates" / "login.html"
STATIC_DIR = ROOT / "app" / "static"
MAX_PAGE = 200
MAX_BODY_BYTES = 8 * 1024
HSTS_MAX_AGE = 31_536_000
MAX_LOG_VALUE = 80

logger = logging.getLogger("reuters_ir.auth")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'"
    ),
}

STATE: dict = {"docs": None, "index": None, "searcher": None, "index_error": None, "jobs": {}}


def configure_logging() -> None:
    """Configure INFO logging once, with a real handler and formatter."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    configured = any(
        getattr(handler, "_reuters_ir", False) for handler in root.handlers
    )
    if not configured:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s"
            )
        )
        handler._reuters_ir = True
        root.addHandler(handler)
    logging.getLogger("reuters_ir").setLevel(logging.INFO)


def _log_value(value: object) -> str:
    """Represent an untrusted value so newlines cannot forge log lines."""
    text = repr(value)
    if len(text) > MAX_LOG_VALUE:
        text = text[:MAX_LOG_VALUE] + "..."
    return text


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
                "REUTERS_IR_TRUSTED_PROXIES contains an invalid address "
                f"or network: {item!r}"
            ) from exc
    return tuple(networks)


@lru_cache(maxsize=8)
def _trusted_networks(raw: str) -> tuple:
    return _parse_networks(raw)


def _configured_trusted_proxies() -> tuple:
    return _trusted_networks(
        os.environ.get("REUTERS_IR_TRUSTED_PROXIES", "")
    )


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
    """Parse an X-Forwarded-For chain, rejecting malformed entries."""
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
    """Return the socket peer, or the forwarded client from a trusted proxy.

    X-Forwarded-For is ignored unless the socket peer is in
    REUTERS_IR_TRUSTED_PROXIES. The chain is then walked right to left and the
    first address that is not itself a trusted proxy is the client.
    """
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
    return (
        request.url.scheme == "https"
        or os.environ.get("REUTERS_IR_COOKIE_SECURE") == "1"
    )


class BodySizeLimitMiddleware:
    """Return 413 for any request body above ``max_body_size`` bytes."""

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
                response = JSONResponse(
                    {"detail": "Request body too large."}, status_code=413
                )
                await response(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        payload = bytes(body)
        pending = payload

        async def replay():
            nonlocal pending
            if pending is not None:
                message = {
                    "type": "http.request",
                    "body": pending,
                    "more_body": False,
                }
                pending = None
                return message
            return await receive()

        await self.app(scope, replay, send)


def current_user(request: Request) -> dict:
    """Return the session for API routes, or raise the API 401."""
    session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
    if session is None:
        raise HTTPException(401, "Authentication required.")
    return session


def current_page_user(request: Request) -> dict:
    """Return the session for HTML pages, or redirect to the login page."""
    session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
    if session is None:
        next_path = quote(request.url.path, safe="/")
        raise HTTPException(303, headers={"Location": f"/login?next={next_path}"})
    return session


def require_admin(
    request: Request, user: dict = Depends(current_user)
) -> dict:
    """Allow only administrators on API routes."""
    if user["role"] != "admin":
        logger.warning(
            "Administrator access denied (403) for %s from %s on %s",
            user["username"], _client_ip(request), request.url.path,
        )
        raise HTTPException(403, "Administrator access required.")
    return user


def require_page_admin(
    request: Request, user: dict = Depends(current_page_user)
) -> dict:
    """Allow only administrators on HTML pages."""
    if user["role"] != "admin":
        logger.warning(
            "Administrator access denied (redirect) for %s from %s on %s",
            user["username"], _client_ip(request), request.url.path,
        )
        raise HTTPException(303, headers={"Location": "/search"})
    return user


def _set_index(index) -> None:
    """Keep the index and its searcher in sync."""
    searcher = Searcher(index) if index is not None else None
    STATE["index"] = index
    STATE["searcher"] = searcher


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    try:
        _set_index(storage.load_index())
    except FileNotFoundError:
        pass
    except Exception as exc:  # unreadable index: start without it and report why
        STATE["index_error"] = str(exc)
    yield


app = FastAPI(title="Reuters IR — Admin", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.add_middleware(BodySizeLimitMiddleware, max_body_size=MAX_BODY_BYTES)


def _with_security_headers(response, request: Request | None = None):
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value
    if request is not None and _hsts_required(request):
        response.headers["Strict-Transport-Security"] = (
            f"max-age={HSTS_MAX_AGE}; includeSubDomains"
        )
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
                    content={
                        "detail": (
                            "Unsupported content type. "
                            "Use application/json."
                        )
                    },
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
            raise ValueError(
                "Username may contain only letters, digits, dots, dashes, "
                "and underscores."
            )
        return value

    @field_validator("password")
    @classmethod
    def reject_control_characters(cls, value: str) -> str:
        if CONTROL_RE.search(value) is not None or any(
            unicodedata.category(char) == "Cc" for char in value
        ):
            raise ValueError("Password must not contain control characters.")
        return value


class GenerateRequest(BaseModel):
    steps: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    model: Literal["F", "TF", "IDF", "TFIDF"]
    function: Literal["cosine", "dot", "boolean"]
    boolean_mode: Literal["or", "and"] = "or"
    top_k: int = Field(default=10, ge=1, le=100)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    session = auth.get_session(request.cookies.get(auth.SESSION_COOKIE))
    if session is not None:
        target = "/" if session["role"] == "admin" else "/search"
        return RedirectResponse(target, status_code=303)
    return HTMLResponse(LOGIN_TEMPLATE.read_text(encoding="utf-8"))


@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    ip = _client_ip(request)
    if auth.is_rate_limited(req.username, ip):
        logger.warning(
            "Login blocked (429) for %s from %s", req.username, ip,
        )
        raise HTTPException(
            429, "Too many attempts. Try again in a minute."
        )

    role = auth.authenticate(req.username, req.password)
    if role is None:
        auth.record_failure(req.username, ip)
        logger.warning("Failed login for %s from %s", req.username, ip)
        raise HTTPException(401, "Incorrect username or password.")

    auth.clear_failures(req.username, ip)
    cookie = auth.create_session(req.username)
    if cookie is None:
        raise HTTPException(401, "Incorrect username or password.")
    logger.info(
        "Successful login for %s (%s) from %s", req.username, role, ip,
    )
    response = JSONResponse({"username": req.username, "role": role})
    response.set_cookie(
        auth.SESSION_COOKIE,
        cookie,
        max_age=auth.SESSION_TTL,
        path="/",
        httponly=True,
        samesite="strict",
        secure=auth.COOKIE_SECURE,
    )
    return response


@app.post("/api/auth/logout")
def logout(request: Request):
    cookie = request.cookies.get(auth.SESSION_COOKIE)
    session = auth.get_session(cookie)
    auth.destroy_session(cookie)
    logger.info(
        "Logout for %s from %s",
        session["username"] if session else "no session",
        _client_ip(request),
    )
    response = JSONResponse({"status": "ok"})
    response.delete_cookie(
        auth.SESSION_COOKIE,
        path="/",
        secure=auth.COOKIE_SECURE,
        httponly=True,
        samesite="strict",
    )
    return response


@app.get("/api/auth/me")
def me(user: dict = Depends(current_user)):
    return {"username": user["username"], "role": user["role"]}


@app.get("/", response_class=HTMLResponse)
def admin_page(user: dict = Depends(require_page_admin)):
    return TEMPLATE.read_text(encoding="utf-8")


@app.get("/search", response_class=HTMLResponse)
def search_page(user: dict = Depends(current_page_user)):
    return CLIENT_TEMPLATE.read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/state")
def state(user: dict = Depends(current_user)):
    idx = STATE["index"]
    return {
        "loaded_documents": len(STATE["docs"]["documents"]) if STATE["docs"] else 0,
        "index_ready": idx is not None,
        "index_error": STATE["index_error"],
        "document_count": len(idx.doc_ids) if idx else 0,
        "vocabulary_size": len(idx.vocab) if idx else 0,
        "steps": idx.manifest.get("preprocessing", {}).get("steps", []) if idx else [],
    }


@app.post("/api/dataset/load")
def load_dataset(user: dict = Depends(require_admin)):
    try:
        docs = ingestion.load_documents()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    STATE["docs"] = docs
    return {
        "files": docs["files"],
        "documents": len(docs["documents"]),
        "duplicates": docs["duplicates"],
        "empty_text": docs["empty_text"],
    }


@app.post("/api/dataset/clear")
def clear_dataset(user: dict = Depends(require_admin)):
    STATE["docs"] = None
    STATE["jobs"] = {}
    return {"status": "ok"}


@app.post("/api/index/generate")
def generate(req: GenerateRequest, bg: BackgroundTasks,
             user: dict = Depends(require_admin)):
    if STATE["docs"] is None:
        raise HTTPException(409, "Load the corpus first.")
    if any(j["status"] in ("queued", "running") for j in STATE["jobs"].values()):
        raise HTTPException(409, "A generation is already running.")
    unknown = [s for s in req.steps if s not in nlp.STAGES]
    if unknown:
        raise HTTPException(400, f"Unknown step: {', '.join(unknown)}")

    job_id = uuid.uuid4().hex
    total = len(STATE["docs"]["documents"])
    STATE["jobs"][job_id] = {"status": "queued", "stage": "Queued",
                             "done": 0, "total": total}
    bg.add_task(_generate, job_id, list(req.steps))
    return {"job_id": job_id}


def _generate(job_id: str, steps: list[str]) -> None:
    job = STATE["jobs"][job_id]
    try:
        documents = STATE["docs"]["documents"]
        job.update(status="running", stage="NLP pipeline")
        token_lists = {}
        for i, (doc_id, text) in enumerate(documents.items(), 1):
            token_lists[doc_id] = nlp.run_pipeline(text, steps)
            if i % 500 == 0 or i == len(documents):
                job["done"] = i

        job.update(stage="Building the 12 tables")
        doc_ids, vocab, idf, tables = indexing.build_tables(token_lists)

        job.update(stage="Saving to disk")
        storage.save_index(tables, doc_ids, vocab, idf, steps=steps)

        _set_index(storage.LoadedIndex(
            manifest={"preprocessing": {"steps": steps}},
            doc_ids=doc_ids, vocab=vocab, idf=idf, tables=tables,
        ))
        STATE["index_error"] = None
        job.update(status="done", stage="Done", done=len(documents),
                   document_count=len(doc_ids), vocabulary_size=len(vocab))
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
    """Return (indptr, indices, data, row_labels, col_labels) for one table."""
    reps = index.tables[model]
    if rep == "inverted":
        p = reps[rep]
        return p.indptr, p.doc_index, p.weights, index.vocab, index.doc_ids
    m = reps[rep]
    if rep == "docs_terms":
        return m.indptr, m.indices, m.data, index.doc_ids, index.vocab
    return m.indptr, m.indices, m.data, index.vocab, index.doc_ids


@app.get("/api/tables")
def list_tables(user: dict = Depends(require_admin)):
    index = _require_index()
    out = []
    for model in storage.MODELS:
        for rep in storage.REPRESENTATIONS:
            indptr, indices, data, rows, cols = _parts(index, model, rep)
            out.append({
                "model": model,
                "representation": rep,
                "rows": len(rows),
                "cols": len(cols),
                "nnz": int(indptr[-1]),
                "bytes": int(indptr.nbytes + indices.nbytes + data.nbytes),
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

    indptr, indices, data, rows, cols = _parts(index, model, representation)
    total = int(indptr[-1])
    start = min(offset, total)
    end = min(start + limit, total)

    # Row of each entry: the last row whose start offset is <= the entry position.
    positions = np.arange(start, end)
    row_pos = np.searchsorted(indptr, positions, side="right") - 1
    items = [
        {"row": rows[r], "col": cols[c], "weight": w}
        for r, c, w in zip(row_pos.tolist(), indices[start:end].tolist(), data[start:end].tolist())
    ]
    return {"total": total, "offset": start, "items": items}



GRID_REPS = ("docs_terms", "terms_docs")


@app.get("/api/grid/{model}/{representation}")
def table_grid(model: str, representation: str,
               row_offset: int = 0, row_count: int = 25,
               col_offset: int = 0, col_count: int = 12,
               user: dict = Depends(require_admin)):
    index = _require_index()
    if model not in storage.MODELS or representation not in GRID_REPS:
        raise HTTPException(404, "Unknown matrix.")

    m = index.tables[model][representation]
    n_rows, n_cols = m.shape
    row_count = max(1, min(row_count, 50))
    col_count = max(1, min(col_count, 30))
    row_offset = min(max(0, row_offset), max(0, n_rows - 1))
    col_offset = min(max(0, col_offset), max(0, n_cols - 1))

    block = m[row_offset:row_offset + row_count, col_offset:col_offset + col_count].toarray()
    if representation == "docs_terms":
        row_labels, col_labels = index.doc_ids, index.vocab
    else:
        row_labels, col_labels = index.vocab, index.doc_ids

    return {
        "rows": n_rows,
        "cols": n_cols,
        "row_offset": row_offset,
        "col_offset": col_offset,
        "row_labels": list(row_labels[row_offset:row_offset + row_count]),
        "col_labels": list(col_labels[col_offset:col_offset + col_count]),
        "values": block.tolist(),
    }


@app.get("/api/search/options")
def search_options(user: dict = Depends(current_user)):
    return {
        "models": ["F", "TF", "IDF", "TFIDF"],
        "functions": ["cosine", "dot", "boolean"],
        "boolean_modes": ["or", "and"],
        "default_top_k": 10,
        "max_top_k": 100,
    }


@app.post("/api/search")
def search_documents(req: SearchRequest, user: dict = Depends(current_user)):
    index = STATE["index"]
    if index is None:
        raise HTTPException(
            503,
            "No index loaded. Generate the index from the administration page.",
        )

    searcher = STATE["searcher"]
    if searcher is None:
        searcher = Searcher(index)
        STATE["searcher"] = searcher

    try:
        result = searcher.search(
            req.query, req.model, req.function, req.top_k, req.boolean_mode,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    documents = STATE["docs"]["documents"] if STATE["docs"] else None
    for item in result["results"]:
        raw = documents.get(item["doc_id"]) if documents is not None else None
        item["snippet"] = nlp.tag_clean(raw)[:240] if raw is not None else ""

    return result
