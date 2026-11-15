import math, sys

def build_vocabulary(token_lists):
    return sorted({t for toks in token_lists.values() for t in toks})

def build_frequencies(token_lists, vocab):
    freqs, df = {}, {t: 0 for t in vocab}
    for doc, toks in token_lists.items():
        c = {}
        for t in toks:
            c[t] = c.get(t, 0) + 1
        freqs[doc] = c
        for t in c:
            df[t] += 1
    return freqs, df

def build_bow(freqs):
    return {d: {t: 1 for t in c} for d, c in freqs.items()}

def build_f(freqs):
    return {d: dict(c) for d, c in freqs.items()}

def build_tf(freqs):
    out = {}
    for d, c in freqs.items():
        mx = max(c.values()) if c else 0
        out[d] = {t: v / mx for t, v in c.items()} if mx else {}
    return out

def build_tfidf(tf, df, N):
    idf = {t: math.log2(N / df[t]) for t in df if df[t] > 0}
    out = {}
    for d, c in tf.items():
        out[d] = {t: w * idf[t] for t, w in c.items() if idf[t] > 0}
    return out

# --- representations ---

def to_dtm(model, vocab):           # term -> {doc: weight}
    m = {t: {} for t in vocab}
    for d, c in model.items():
        for t, w in c.items():
            m[t][d] = w
    return m

def to_tdm(model):
    return model

def to_inverted(model, vocab):          # term -> [[doc, weight], ...]
    inv = {t: [] for t in vocab}
    for d, c in model.items():
        for t, w in c.items():
            inv[t].append([d, w])
    return inv

# --- memory ---

def sizeof(obj, seen=None):
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    s = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            s += sizeof(k, seen) + sizeof(v, seen)
    elif isinstance(obj, (list, tuple, set)):
        for x in obj:
            s += sizeof(x, seen)
    return s

def mib(n):
    return round(n / 1_048_576, 3)
