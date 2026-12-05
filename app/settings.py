"""Read/write the shared search configuration."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
SETTINGS_PATH: Final[Path] = ROOT / "data" / "config" / "search_settings.json"

DEFAULTS: Final[dict] = {
    "index": "default",
    "model": "TF-IDF",
    "matching": "cosine",
    "max_query_terms": 10,
    "on_exceed": "truncate",
    "k": 10,
}
MODELS: Final = ("BoW", "F", "TF", "TF-IDF")
MATCHING: Final = ("and", "or", "dot", "cosine", "dice", "jaccard", "euclidean")
POLICIES: Final = ("refuse", "truncate")


def load_settings(path: Path | None = None) -> dict:
    path = SETTINGS_PATH if path is None else Path(path)
    settings = dict(DEFAULTS)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return settings
    try:
        parsed = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid search settings file: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Search settings must be a JSON object.")
    for key in settings:
        if key in parsed:
            settings[key] = parsed[key]
    return validate(settings)


def validate(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("Search settings must be a JSON object.")
    clean = dict(DEFAULTS)
    for key in clean:
        if key in data:
            clean[key] = data[key]
    if not isinstance(clean["index"], str) or not clean["index"]:
        raise ValueError("index must be a non-empty string")
    if clean["model"] not in MODELS:
        raise ValueError("model must be one of " + ", ".join(MODELS))
    if clean["matching"] not in MATCHING:
        raise ValueError("matching must be one of " + ", ".join(MATCHING))
    for key in ("max_query_terms", "k"):
        value = clean[key]
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{key} must be an integer")
    if not 1 <= clean["max_query_terms"] <= 100:
        raise ValueError("max_query_terms must be between 1 and 100")
    if not 1 <= clean["k"] <= 100:
        raise ValueError("k must be between 1 and 100")
    if clean["on_exceed"] not in POLICIES:
        raise ValueError("on_exceed must be 'refuse' or 'truncate'")
    return clean


def save_settings(data: dict, path: Path | None = None) -> dict:
    clean = validate(data)
    path = SETTINGS_PATH if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(
            json.dumps(clean, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return clean
