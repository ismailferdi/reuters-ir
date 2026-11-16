from __future__ import annotations

from functools import lru_cache
from typing import Callable, Final

from nltk.corpus import stopwords as _nltk_stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

STOPWORDS: Final[frozenset[str]] = frozenset(_nltk_stopwords.words("english"))
_TOKENS: Final = RegexpTokenizer(r"[a-z0-9]+")
_stemmer: Final = PorterStemmer()
_lemmatizer: Final = WordNetLemmatizer()
ENTITIES: Final = (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&nbsp;", " "))


def _strip_tags(text: str) -> str:
    """Replace each <...> span (at least one character inside) with a space."""
    out, pos = [], 0
    while True:
        start = text.find("<", pos)
        if start == -1:
            break
        end = text.find(">", start + 1)
        if end == -1:
            break
        if end == start + 1:
            out.append(text[pos:start + 1])
            pos = start + 1
            continue
        out.append(text[pos:start])
        out.append(" ")
        pos = end + 1
    out.append(text[pos:])
    return "".join(out)


def _numeric_entities(text: str) -> str:
    """Replace every &#<digits>; with a space."""
    out, pos = [], 0
    while True:
        start = text.find("&#", pos)
        if start == -1:
            break
        end = start + 2
        while end < len(text) and text[end].isdecimal():
            end += 1
        if end == start + 2 or end >= len(text) or text[end] != ";":
            out.append(text[pos:start + 2])
            pos = start + 2
            continue
        out.append(text[pos:start])
        out.append(" ")
        pos = end + 1
    out.append(text[pos:])
    return "".join(out)


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    return _stemmer.stem(word)


@lru_cache(maxsize=None)
def _lemma(word: str) -> str:
    for pos in ("v", "n"):
        lemma = _lemmatizer.lemmatize(word, pos=pos)
        if lemma != word:
            return lemma
    return word


def tag_clean(text: str) -> str:
    text = _strip_tags(text)
    for entity, char in ENTITIES:
        text = text.replace(entity, char)
    return _numeric_entities(text)


def normalize(text: str) -> str:
    """Lowercase tokens made of letters and digits, keeping only tokens that contain a letter."""
    return " ".join(
        t for t in _TOKENS.tokenize(text.lower()) if any(c.isalpha() for c in t)
    )


def remove_stopwords(text: str) -> str:
    return " ".join(w for w in text.split() if w not in STOPWORDS)


def stem(text: str) -> str:
    return " ".join(_stem(w) for w in text.split())


def lemmatize(text: str) -> str:
    return " ".join(_lemma(w) for w in text.split())


STAGES: Final[dict[str, Callable[[str], str]]] = {
    "tag_clean": tag_clean,
    "normalize": normalize,
    "stopwords": remove_stopwords,
    "stem": stem,
    "lemmatize": lemmatize,
}


def run_pipeline(text: str, steps: list[str]) -> list[str]:
    for step in steps:
        text = STAGES[step](text)
    return text.split()
