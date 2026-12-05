"""Per-user search history, saved searches and profile persistence."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

from app.corpus import WORKING_CLASSES

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
USERDATA_DIR: Final[Path] = ROOT / "data" / "users"
USERNAME_RE: Final = re.compile(r"[A-Za-z0-9._-]{1,64}")
MAX_HISTORY: Final = 500
_LOCK = threading.RLock()


def _path(username: str) -> Path:
    if USERNAME_RE.fullmatch(username or "") is None:
        raise ValueError("Invalid username.")
    return USERDATA_DIR / f"{username}.json"


def _empty(username: str) -> dict:
    return {
        "user": username,
        "history": [],
        "profile": {
            "term_weights": {},
            "relevant_docs": [],
            "class_interest": {},
        },
    }


def load_user(username: str) -> dict:
    path = _path(username)
    with _LOCK:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return _empty(username)
        except (OSError, ValueError):
            return _empty(username)
        if not isinstance(payload, dict):
            return _empty(username)
        payload.setdefault("user", username)
        payload.setdefault("history", [])
        payload.setdefault("profile", {})
        payload["profile"].setdefault("term_weights", {})
        payload["profile"].setdefault("relevant_docs", [])
        payload["profile"].setdefault("class_interest", {})
        return payload


def save_user(username: str, payload: dict) -> None:
    path = _path(username)
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            try:
                os.chmod(temp, 0o600)
            except OSError:
                pass
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _now() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def _as_newid(value) -> int | str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return value
    text = str(value)
    return int(text) if text.isdigit() else text


def _rebuild_profile(payload: dict) -> dict:
    term_weights: dict[str, float] = {}
    relevant_docs: set[int] = set()
    class_counts: dict[str, int] = {name: 0 for name in WORKING_CLASSES}

    class_lookup = {}
    for entry in payload.get("history", []):
        for term in entry.get("query_terms", []):
            term_weights[term] = term_weights.get(term, 0.0) + 1.0
        for result in entry.get("results", []):
            if not result.get("relevant"):
                continue
            newid = _as_newid(result.get("newid"))
            if isinstance(newid, int):
                relevant_docs.add(newid)
            for name in result.get("classes", []):
                class_lookup[name] = class_lookup.get(name, 0) + 1

    total_classes = sum(class_lookup.values())
    class_interest = {
        name: round(count / total_classes, 4)
        for name, count in class_lookup.items()
        if count and total_classes
    }
    payload["profile"] = {
        "term_weights": dict(sorted(term_weights.items())),
        "relevant_docs": sorted(relevant_docs),
        "class_interest": dict(sorted(class_interest.items())),
    }
    return payload


def record_search(
    username: str,
    query_raw: str,
    query_terms: list[str],
    params: dict,
    results: list[dict],
    *,
    test_class: str | None = None,
    p_at_k: float | None = None,
) -> dict:
    payload = load_user(username)
    entry = {
        "id": uuid.uuid4().hex[:16],
        "date": _now(),
        "query_raw": query_raw,
        "query_terms": list(query_terms),
        "params": dict(params),
        "results": results,
        "saved": False,
        "downloads": [],
    }
    if test_class:
        entry["test_class"] = test_class
    if p_at_k is not None:
        entry["p_at_k"] = p_at_k
    payload["history"].append(entry)
    if len(payload["history"]) > MAX_HISTORY:
        payload["history"] = payload["history"][-MAX_HISTORY:]
    _rebuild_profile(payload)
    save_user(username, payload)
    return entry


def get_entry(username: str, entry_id: str) -> tuple[dict, dict] | None:
    payload = load_user(username)
    for entry in payload["history"]:
        if entry.get("id") == entry_id:
            return payload, entry
    return None


def list_history(username: str, *, saved_only: bool = False) -> list[dict]:
    history = load_user(username)["history"]
    if saved_only:
        history = [entry for entry in history if entry.get("saved")]
    return list(reversed(history))


def set_saved(username: str, entry_id: str, saved: bool) -> dict:
    found = get_entry(username, entry_id)
    if found is None:
        raise KeyError(entry_id)
    payload, entry = found
    entry["saved"] = bool(saved)
    _rebuild_profile(payload)
    save_user(username, payload)
    return entry


def delete_entry(username: str, entry_id: str) -> None:
    found = get_entry(username, entry_id)
    if found is None:
        raise KeyError(entry_id)
    payload, entry = found
    payload["history"] = [item for item in payload["history"] if item.get("id") != entry_id]
    _rebuild_profile(payload)
    save_user(username, payload)


def set_relevance(username: str, entry_id: str, relevant_newids: list[int | str]) -> dict:
    found = get_entry(username, entry_id)
    if found is None:
        raise KeyError(entry_id)
    payload, entry = found
    wanted = {_as_newid(value) for value in relevant_newids}
    for result in entry.get("results", []):
        result["relevant"] = _as_newid(result.get("newid")) in wanted
    if entry.get("test_class"):
        # Test-query relevance is defined by classes.json, never by clicks.
        for result in entry.get("results", []):
            result["relevant"] = entry["test_class"] in result.get("classes", [])
        entry["p_at_k"] = round(
            sum(1 for result in entry["results"] if result["relevant"])
            / max(1, int(entry.get("params", {}).get("K", len(entry["results"]) or 1))),
            4,
        )
    _rebuild_profile(payload)
    save_user(username, payload)
    return entry


def log_download(username: str, entry_id: str, fmt: str, filename: str) -> dict:
    found = get_entry(username, entry_id)
    if found is None:
        raise KeyError(entry_id)
    payload, entry = found
    entry.setdefault("downloads", []).append({
        "date": _now(),
        "format": fmt,
        "file": filename,
    })
    save_user(username, payload)
    return entry


def profile(username: str) -> dict:
    payload = load_user(username)
    return payload["profile"]
