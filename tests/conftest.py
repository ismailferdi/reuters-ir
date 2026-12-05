from __future__ import annotations

import os

os.environ.setdefault(
    "REUTERS_IR_SECRET", "0123456789abcdef0123456789abcdef"
)

import pytest
from fastapi.testclient import TestClient

from app import auth, main


@pytest.fixture
def users_file(tmp_path, monkeypatch):
    path = tmp_path / "users.json"
    monkeypatch.setattr(auth, "USERS_PATH", path)
    monkeypatch.setattr(auth, "COOKIE_SECURE", False)
    auth.invalidate_users_cache()
    with auth._SESSIONS_LOCK:
        auth._SESSIONS.clear()
    with auth._RATE_LOCK:
        auth._FAILURES.clear()
    yield path
    auth.invalidate_users_cache()
    with auth._SESSIONS_LOCK:
        auth._SESSIONS.clear()
    with auth._RATE_LOCK:
        auth._FAILURES.clear()


@pytest.fixture
def users(users_file):
    auth.create_user("alice", "AlicePassword123!", "admin")
    auth.create_user("bob", "BobPassword123!", "user")
    return users_file


@pytest.fixture
def client(users):
    client = TestClient(main.app)
    try:
        yield client
    finally:
        client.close()


def login(client: TestClient, username: str, password: str):
    return client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
    )


def cookie_for(client: TestClient) -> str:
    value = client.cookies.get(auth.SESSION_COOKIE)
    assert value is not None
    return value


MINI_TEXT = {
    "1": "<TITLE>Oil prices rise</TITLE><BODY>Oil prices rose as OPEC cut its output.</BODY>",
    "2": "<BODY>OPEC meets; oil output is steady.</BODY>",
    "3": "<BODY>Wheat prices fall.</BODY>",
}


@pytest.fixture
def mini_index():
    from app import indexing, nlp
    from app.storage import LoadedIndex

    token_lists = {doc_id: nlp.run_pipeline(text) for doc_id, text in MINI_TEXT.items()}
    doc_ids, vocab, idf, tables = indexing.build_index(token_lists, ["1", "2", "3"])
    docs = {
        "1": {"title": "Oil prices rise", "snippet": nlp.tag_clean(MINI_TEXT["1"]),
              "classes": ["crude"], "lewissplit": "TRAIN"},
        "2": {"title": "", "snippet": nlp.tag_clean(MINI_TEXT["2"]),
              "classes": ["crude"], "lewissplit": "TRAIN"},
        "3": {"title": "", "snippet": nlp.tag_clean(MINI_TEXT["3"]),
              "classes": ["grain"], "lewissplit": "TRAIN"},
    }
    manifest = {
        "format": "reuters-ir-index",
        "version": 3,
        "name": "mini",
        "preprocessing": {"steps": list(nlp.PIPELINE_STEPS)},
    }
    return LoadedIndex(manifest, doc_ids, vocab, idf, tables, docs)


@pytest.fixture
def searcher(mini_index):
    from app.search import Searcher

    return Searcher(mini_index)


@pytest.fixture
def indexed_client(client, mini_index):
    from app import main

    old_index = main.STATE["index"]
    old_searcher = main.STATE["searcher"]
    main._set_index(mini_index)
    try:
        yield client
    finally:
        main.STATE["index"] = old_index
        main.STATE["searcher"] = old_searcher


@pytest.fixture
def runtime_dirs(tmp_path, monkeypatch):
    from app import settings, userdata

    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "search_settings.json")
    monkeypatch.setattr(userdata, "USERDATA_DIR", tmp_path / "users")
    return tmp_path
