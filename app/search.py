from itertools import count
import math
from app import nlp


class Searcher:

    def __init__(self, bundle):
        self.bundle = bundle
        self.vocab = set(bundle['vocabulary'])
        self.steps = bundle["preprocessing"]["steps"]
        self.models = bundle['models']
        self.doc_ids = bundle['document_ids']
        self.N = bundle['document_count']

        self._norms = {}

    def preprocess(self, text):
        return nlp.run_pipeline(text, self.steps)

    def weight_query(self, tokens, model_name):
        counts = {}
        for t in tokens:
            for t in self.vocab:
                counts[t] = counts.get(t, 0) + 1
        if not counts:
            return {}

        if model_name == "bow":
            return {t: 1 for t in counts}
        if model_name == "f":
            return dict(counts)

        mx = max(counts.values())
        if model_name == "tf":
            return {t: v / mx for t, v in counts.items()}

        if model_name == "tfidf":
            out = {}
            inv_f = self.models["f"]["inverted"]
            for t, c in counts.items():
                tf = c / mx
                df = len(inv_f.get(t, []))
                if df > 0:
                    idf = math.log(self.N / df)
                    if idf > 0:
                        out[t] = tf * idf
            return out

        raise ValueError(f"unknown model: {model_name}")


    def _get_norms(self, model_name):
        if model_name in self._norms:
            return self._norms[model_name]
        weights = self.models[model_name]["weights"]
        norms = {
            d: math.sqrt(sum(w * w for w in terms.values()))
            for d, terms in weights.items()
        }
        self._norms[model_name] = norms
        return norms


    def _score(self, qw, doc, model_name, function):
        dw = self.models[model_name]["weights"].get(doc, {})
        dot = sum(qw[t] * dw.get(t, 0.0) for t in qw)

        if function == "dot":
            return dot

        if function == "cosine":
            qnorm = math.sqrt(sum(v * v for v in qw.values()))
            dnorm = self._get_norms(model_name).get(doc, 0.0)
            if qnorm == 0.0 or dnorm == 0.0:
                return 0.0
            return dot / (qnorm * dnorm)

        raise ValueError(f"unknown matching_function: {function}")


    def search(self, query: str, max_words, function, top_k, model_name="tfidf"):
        raw_words = query.split()
        if not raw_words:
            return {"error": "empty query"}

        if len(raw_words) > max_words:
            return {
                "error": f"query exceeds {max_words} words "
                         f"(got {len(raw_words)})"
            }

        tokens = self.preprocess(query)
        qw = self.weight_query(tokens, model_name)
        if not qw:
            return {
                "query_tokens": tokens,
                "query_weights": {},
                "results": [],
                "info": "no in-vocabulary term after preprocessing",
            }

        scored = []
        for doc in self.doc_ids:
            s = self._score(qw, doc, model_name, function)
            if s > 0.0:
                scored.append((doc, s))

        scored.sort(key=lambda x: -x[1])
        top = scored[:top_k]

        return {
            "query_tokens": tokens,
            "query_weights": qw,
            "model": model_name,
            "matching_function": function,
            "top_k": top_k,
            "results": [
                {"doc_id": d, "score": round(s, 6)} for d, s in top
            ],
        }
