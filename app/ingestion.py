import re
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
SRC = ROOT / "data" / "reuters" / "source"
RECORD_RE = re.compile(r'<REUTERS\b[^>]*NEWID="(\d+)"[^>]*>(.*?)</REUTERS>', re.S)
TEXT_RE   = re.compile(r'<TEXT>(.*?)</TEXT>', re.S)
BODY_RE   = re.compile(r'<BODY>(.*?)</BODY>', re.S)

def load_documents():
    files = sorted(p for p in SRC.iterdir())

    docs, duplicates = {}, 0
    for f in files:
        raw = f.read_text(encoding='latin-1')
        for m in RECORD_RE.finditer(raw):
            newid, body = m.group(1) ,m.group(2)
            tm = TEXT_RE.search(body) or BODY_RE.search(body)
            text = tm.group(1) if tm else ""
            if newid in docs:
                duplicates += 1
                continue
            docs[newid] = text


    return {
        "documents": docs,
        "files": len(files),
        "duplicates": duplicates,
        "empty_text": sum(1 for t in docs.values() if not t.strip()),
    }
