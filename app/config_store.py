import json
from pathlib import Path
from unittest.mock import DEFAULT

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
CFG_PATH = ROOT / "data" / "config" / "search.json"

DEFAULTS  = {
    "max_query_length": 20,
    "matching_function": "cosine",          # "cosine" | "dot"
    "top_k": 10
}

VALID_FUNCTIONS = {"cosine", "dot"}

def load_config():
    if not CFG_PATH.exists():
        return dict(DEFAULTS)
    data = json.loads(CFG_PATH.read_text())
    cfg = {**DEFAULTS, **data}
    return _validate(cfg)

def save_config(cfg):
    clean = _validate({**DEFAULTS, **cfg})
    CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CFG_PATH.write_text(json.dumps(clean, indent=4))
    return clean

def _validate(cfg):
    ml = int(cfg['max_query_length'])
    if not (1 <= ml <= 100):
        raise ValueError("max_query_length must be in 1..100")
    
    fn = cfg["matching_function"]
    if fn not in VALID_FUNCTIONS:
        raise ValueError(f"matching_function must be one of {VALID_FUNCTIONS}")

    k = int(cfg["top_k"])
    if not (1 <= k <= 50):
        raise ValueError("top_k must be in 1..50")

    return {
        "max_query_length": ml,
        "matching_function": fn,
        "top_k": k,
    }
