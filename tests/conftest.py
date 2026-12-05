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
