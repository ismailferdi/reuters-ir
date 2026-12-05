"""Fixed four-stage text preprocessing for the Reuters IR project.

Pipeline order is part of the index contract:

    Tag cleaning -> Normalization -> Stopword removal -> Porter stemming

All four stages are implemented locally.  The stopword list is a plain-text
resource; no NLTK corpus or tokenizer is loaded.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Final

from app.porter import stem as _porter_stem

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
STOPWORDS_PATH: Final[Path] = ROOT / "data" / "resources" / "stopwords_en.txt"

# Exported for the admin screen and for reproducible manifests.
PIPELINE_STEPS: Final[tuple[str, ...]] = (
    "tag_clean",
    "normalize",
    "stopwords",
    "stem",
)

_TOKEN_RE: Final = re.compile(r"[a-z0-9]+")
_ENTITY_RE: Final = re.compile(r"&(amp|lt|gt|quot|nbsp);")
_NUMERIC_ENTITY_RE: Final = re.compile(r"&#[0-9]+;")
_ENTITIES: Final = {
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&nbsp;": " ",
}


def _load_stopwords(path: Path = STOPWORDS_PATH) -> frozenset[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise RuntimeError(f"Stopword resource not found: {path}") from exc
    words = {
        line.strip().lower()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    }
    return frozenset(words)


STOPWORDS: Final[frozenset[str]] = _load_stopwords()


def _strip_tags(text: str) -> str:
    """Replace every ``<...>`` span with one space."""
    out: list[str] = []
    pos = 0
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


def tag_clean(text: str) -> str:
    """Stage 1: remove markup, named entities and numeric entities."""
    text = _strip_tags(text)
    text = _ENTITY_RE.sub(lambda m: _ENTITIES[m.group(0)], text)
    return _NUMERIC_ENTITY_RE.sub(" ", text)


def normalize(text: str) -> str:
    """Stage 2: lowercase and keep alphanumeric tokens containing a letter."""
    return " ".join(
        token
        for token in _TOKEN_RE.findall(text.lower())
        if any(char.isalpha() for char in token)
    )


def remove_stopwords(text: str) -> str:
    """Stage 3: drop words from the project stopword resource."""
    return " ".join(word for word in text.split() if word not in STOPWORDS)


@lru_cache(maxsize=65536)
def stem_word(word: str) -> str:
    return _porter_stem(word)


def stem(text: str) -> str:
    """Stage 4: apply the Porter (1980) stemmer to every token."""
    return " ".join(stem_word(word) for word in text.split())


STAGES: Final[dict[str, Callable[[str], str]]] = {
    "tag_clean": tag_clean,
    "normalize": normalize,
    "stopwords": remove_stopwords,
    "stem": stem,
}


def run_pipeline(text: str, steps: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Run the stages in order and return the resulting token list.

    A custom ``steps`` sequence is accepted for diagnostics, but generated
    indexes always use :data:`PIPELINE_STEPS`.  Unknown or out-of-order stages
    are rejected instead of silently producing an incompatible index.
    """
    selected = tuple(PIPELINE_STEPS if steps is None else steps)
    if selected != PIPELINE_STEPS:
        raise ValueError(
            "Preprocessing steps must be exactly: " + ", ".join(PIPELINE_STEPS)
        )
    for step in selected:
        text = STAGES[step](text)
    return text.split()
