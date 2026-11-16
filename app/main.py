import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import indexing, ingestion, nlp, storage
from app.search import Searcher

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "app" / "templates" / "admin.html"
CLIENT_TEMPLATE = ROOT / "app" / "templates" / "client.html"
STATIC_DIR = ROOT / "app" / "static"
MAX_PAGE = 200

STATE: dict = {"docs": None, "index": None, "searcher": None, "index_error": None, "jobs": {}}


def _set_index(index) -> None:
    """Keep the index and its searcher in sync."""
    searcher = Searcher(index) if index is not None else None
    STATE["index"] = index
    STATE["searcher"] = searcher


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _set_index(storage.load_index())
    except FileNotFoundError:
        pass
    except Exception as exc:  # unreadable index: start without it and report why
        STATE["index_error"] = str(exc)
    yield


app = FastAPI(title="Reuters IR — Administration", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class GenerateRequest(BaseModel):
    steps: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    model: Literal["F", "TF", "IDF", "TFIDF"]
    function: Literal["cosine", "dot", "boolean"]
    boolean_mode: Literal["or", "and"] = "or"
    top_k: int = Field(default=10, ge=1, le=100)


@app.get("/", response_class=HTMLResponse)
def admin_page():
    return TEMPLATE.read_text(encoding="utf-8")


@app.get("/search", response_class=HTMLResponse)
def search_page():
    return CLIENT_TEMPLATE.read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/state")
def state():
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
def load_dataset():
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
def clear_dataset():
    STATE["docs"] = None
    STATE["jobs"] = {}
    return {"status": "ok"}


@app.post("/api/index/generate")
def generate(req: GenerateRequest, bg: BackgroundTasks):
    if STATE["docs"] is None:
        raise HTTPException(409, "Chargez d'abord le corpus.")
    if any(j["status"] in ("queued", "running") for j in STATE["jobs"].values()):
        raise HTTPException(409, "Une génération est déjà en cours.")
    unknown = [s for s in req.steps if s not in nlp.STAGES]
    if unknown:
        raise HTTPException(400, f"Étape inconnue : {', '.join(unknown)}")

    job_id = uuid.uuid4().hex
    total = len(STATE["docs"]["documents"])
    STATE["jobs"][job_id] = {"status": "queued", "stage": "En file d'attente",
                             "done": 0, "total": total}
    bg.add_task(_generate, job_id, list(req.steps))
    return {"job_id": job_id}


def _generate(job_id: str, steps: list[str]) -> None:
    job = STATE["jobs"][job_id]
    try:
        documents = STATE["docs"]["documents"]
        job.update(status="running", stage="Pipeline NLP")
        token_lists = {}
        for i, (doc_id, text) in enumerate(documents.items(), 1):
            token_lists[doc_id] = nlp.run_pipeline(text, steps)
            if i % 500 == 0 or i == len(documents):
                job["done"] = i

        job.update(stage="Construction des 12 tables")
        doc_ids, vocab, idf, tables = indexing.build_tables(token_lists)

        job.update(stage="Sauvegarde sur disque")
        storage.save_index(tables, doc_ids, vocab, idf, steps=steps)

        _set_index(storage.LoadedIndex(
            manifest={"preprocessing": {"steps": steps}},
            doc_ids=doc_ids, vocab=vocab, idf=idf, tables=tables,
        ))
        STATE["index_error"] = None
        job.update(status="done", stage="Terminé", done=len(documents),
                   document_count=len(doc_ids), vocabulary_size=len(vocab))
    except Exception as exc:
        job.update(status="failed", stage="Échec", error=str(exc))


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = STATE["jobs"].get(job_id)
    if job is None:
        raise HTTPException(404, "Tâche inconnue.")
    return job


def _require_index():
    if STATE["index"] is None:
        raise HTTPException(404, "Aucun index généré.")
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
def list_tables():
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
def table_page(model: str, representation: str, offset: int = 0, limit: int = 100):
    index = _require_index()
    if model not in storage.MODELS or representation not in storage.REPRESENTATIONS:
        raise HTTPException(404, "Table inconnue.")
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
               col_offset: int = 0, col_count: int = 12):
    index = _require_index()
    if model not in storage.MODELS or representation not in GRID_REPS:
        raise HTTPException(404, "Matrice inconnue.")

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
def search_options():
    return {
        "models": ["F", "TF", "IDF", "TFIDF"],
        "functions": ["cosine", "dot", "boolean"],
        "boolean_modes": ["or", "and"],
        "default_top_k": 10,
        "max_top_k": 100,
    }


@app.post("/api/search")
def search_documents(req: SearchRequest):
    index = STATE["index"]
    if index is None:
        raise HTTPException(
            503,
            "Aucun index chargé. Générez l'index depuis la page d'administration.",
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
