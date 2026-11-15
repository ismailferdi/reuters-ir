import json
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
OUT = ROOT / "data" / "indexes" / "reuters_phase1_index.json"

def save_bundle(bundle):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(bundle, separators=(",", ":"), indent= 4))
    tmp.replace(OUT)
    return OUT

def load_bundle():
    data = json.loads(OUT.read_text())
    assert data["format"] == "reuters-ir-phase1"
    assert data["version"] == 1
    return data

if __name__ == "__main__":
    b = load_bundle()
    assert b["vocabulary"] == sorted(b["vocabulary"])
    assert set(b["models"]) == {"bow", "f", "tf", "tfidf"}
