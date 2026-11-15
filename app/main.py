import uuid
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app import ingestion, nlp, indexing, storage
from app import search as search_mod
from app import config_store


STATE = {"docs": None, "bundle": None, "jobs": {}}

@asynccontextmanager
async def lifespan(app):
    try:
        STATE["bundle"] = storage.load_bundle()
        STATE["searcher"] = search_mod.Searcher(STATE["bundle"])
    except FileNotFoundError:
        STATE["bundle"] = None
        STATE["searcher"] = None
    yield

app = FastAPI(title="Reuters IR — Phase 1", lifespan=lifespan)

class GenRequest(BaseModel):
    steps: list[str]

class SearchReq(BaseModel):
    query: str

class SearchCfg(BaseModel):
    max_query_length: int
    matching_function: str
    top_k: int

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/api/state")
def state():
    return {
        "loaded_documents": len(STATE["docs"]["documents"]) if STATE["docs"] else 0,
        "index_ready": STATE["bundle"] is not None,
    }

@app.post("/api/dataset/load")
def load_dataset():
    STATE["docs"] = ingestion.load_documents()
    d = STATE["docs"]
    return {"files": d["files"], "documents": len(d["documents"]),
            "duplicates": d["duplicates"], "empty_text": d["empty_text"]}

@app.post("/api/index/generate")
def generate(req: GenRequest, bg: BackgroundTasks):
    job_id = str(uuid.uuid4())
    STATE["jobs"][job_id] = {"status": "queued"}
    bg.add_task(_run_indexing, job_id, req.steps)
    return {"job_id": job_id}

def _run_indexing(job_id, steps):
    STATE["jobs"][job_id]["status"] = "running"
    try:
        docs = STATE["docs"]["documents"]
        token_lists = {d: nlp.run_pipeline(t, steps) for d, t in docs.items()}
        vocab = indexing.build_vocabulary(token_lists)
        freqs, df = indexing.build_frequencies(token_lists, vocab)
        N = len(token_lists)

        models = {
            "bow":   indexing.build_bow(freqs),
            "f":     indexing.build_f(freqs),
            "tf":    indexing.build_tf(freqs),
        }
        models["tfidf"] = indexing.build_tfidf(models["tf"], df, N)

        bundle = {
            "format": "reuters-ir-phase1",
            "version": 1,
            "document_count": N,
            "vocabulary_size": len(vocab),
            "total_tokens": sum(len(v) for v in token_lists.values()),
            "document_ids": list(token_lists.keys()),
            "vocabulary": vocab,
            "preprocessing": {"steps": steps},
            "models": {},
        }
        for name, m in models.items():
            bundle["models"][name] = {
                "weights":  m,
                "dtm":      indexing.to_dtm(m, vocab),
                "tdm":      indexing.to_tdm(m),
                "inverted": indexing.to_inverted(m, vocab),
            }

        STATE["bundle"] = bundle
        STATE["jobs"][job_id] = {
            "status": "done",
            "document_count": N,
            "vocabulary_size": len(vocab),
            "total_tokens": bundle["total_tokens"],
        }
    except Exception as e:
        STATE["jobs"][job_id] = {"status": "failed", "error": str(e)}

@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    return STATE["jobs"].get(job_id, {"status": "unknown"})

@app.post("/api/dataset/clear")
def clear():
    STATE.update({"docs": None, "bundle": None, "jobs": {}})
    return {"status": "cleared"}

@app.get("/", response_class=HTMLResponse)
def page():
    return Path("app/templates/admin.html").read_text()

@app.get("/api/metrics")
def metrics():
    b = STATE["bundle"]
    if not b:
        return {"error": "no index"}
    out = {}
    for name, m in b["models"].items():
        out[name] = {
            "dtm_mib":      indexing.mib(indexing.sizeof(m["dtm"])),
            "tdm_mib":      indexing.mib(indexing.sizeof(m["tdm"])),
            "inverted_mib": indexing.mib(indexing.sizeof(m["inverted"])),
        }
    return out


@app.get("/search", response_class=HTMLResponse)
def client_page():
    return Path("app/templates/client.html").read_text()

@app.get("/api/search/config")
def get_search_config():
    return config_store.load_config()

@app.post("/api/search/config")
def set_search_config(req: SearchCfg):
    try:
        cfg = config_store.save_config(req.model_dump())
    except ValueError as e:
        return {"error": str(e)}
    return cfg

@app.post("/api/search")
def do_search(req: SearchReq):
    if not STATE.get("searcher"):
        return {"error": "index not loaded — generate and save from the admin page first"}
    cfg = config_store.load_config()
    return STATE["searcher"].search(
        req.query,
        max_words=cfg["max_query_length"],
        function=cfg["matching_function"],
        top_k=cfg["top_k"],
    )

@app.post("/api/index/save")
def save():
    path = storage.save_bundle(STATE["bundle"])
    STATE["searcher"] = search_mod.Searcher(STATE["bundle"])
    return {"path": str(path), "bytes": path.stat().st_size}
