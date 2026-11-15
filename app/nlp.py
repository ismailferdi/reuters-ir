import re

from utils import STOPWORDS, IRREGULAR

def tag_clean(t: str) -> str:
    t = re.sub(r'<[^>]+>', " ", t)
    for a, b in [("&amp;","&"),("&lt;","<"),("&gt;",">"),("&quot;",'"'),("&nbsp;"," ")]:
        t = t.replace(a, b)
    return re.sub(r"&#\d+;", " ", t)

def normalize(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def remove_stopwords(t: str) -> str:
    return " ".join(w for w in t.split() if w not in STOPWORDS)

def stem(t: str) -> str:
    out = []
    for w in t.split():
        for suf in ("ing","edly","ed","es","s"):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                w = w[:-len(suf)]
                break
        out.append(w)
    return " ".join(out)

def lemmatize(t: str) -> str:
    return " ".join(IRREGULAR.get(w, w) for w in t.split())

STAGES = {
    "tag_clean": tag_clean,
    "normalize": normalize,
    "stopwords": remove_stopwords,
    "stem": stem,
    "lemmatize": lemmatize,
}

def run_pipeline(text: str, steps: list[str]) -> list[str]:
    for s in steps:
        text = STAGES[s](text)
    return text.split()
