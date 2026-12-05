from __future__ import annotations

import time

from app import auth
from tests.conftest import cookie_for, login


def use_cookie(client, cookie: str) -> None:
    client.cookies.clear()
    client.cookies.set(auth.SESSION_COOKIE, cookie)


def test_promotion_applies_to_existing_session(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    assert client.get("/api/auth/me").json()["role"] == "user"
    assert client.get("/api/jobs/unknown").status_code == 403

    auth.set_role("bob", "admin")

    assert client.get("/api/auth/me").json()["role"] == "admin"
    assert client.get("/api/jobs/unknown").status_code == 404


def test_demotion_returns_403_on_admin_routes(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    auth.set_role("bob", "admin")
    assert client.get("/api/jobs/unknown").status_code == 404

    auth.set_role("bob", "user")

    assert client.get("/api/auth/me").json()["role"] == "user"
    assert client.get("/api/jobs/unknown").status_code == 403


def test_deletion_returns_401_and_blocks_new_login(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    auth.delete_user("bob")

    assert client.get("/api/auth/me").status_code == 401
    assert login(client, "bob", "BobPassword123!").status_code == 401


def test_password_change_invalidates_old_token(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    old_cookie = cookie_for(client)

    auth.set_password("bob", "NewBobPassword123!")

    use_cookie(client, old_cookie)
    assert client.get("/api/auth/me").status_code == 401


def test_logout_everywhere_invalidates_old_token(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    old_cookie = cookie_for(client)

    auth.logout_everywhere("bob")

    use_cookie(client, old_cookie)
    assert client.get("/api/auth/me").status_code == 401


def test_disabled_user_is_401(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    auth.disable_user("bob")
    assert client.get("/api/auth/me").status_code == 401


def test_expired_token_returns_401(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    cookie = cookie_for(client)
    token = cookie.split(".", 1)[0]
    with auth._SESSIONS_LOCK:
        auth._SESSIONS[token]["expires"] = time.time() - 1
    assert client.get("/api/auth/me").status_code == 401


def test_bad_signature_returns_401(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    cookie = cookie_for(client)
    bad = cookie[:-1] + ("0" if cookie[-1] != "0" else "1")
    use_cookie(client, bad)
    assert client.get("/api/auth/me").status_code == 401


def test_logout_rejects_the_issued_token(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    old_cookie = cookie_for(client)

    assert client.post("/api/auth/logout", json={}).status_code == 200
    use_cookie(client, old_cookie)
    assert client.get("/api/auth/me").status_code == 401


def test_expiry_is_absolute_and_not_extended(client):
    assert login(client, "bob", "BobPassword123!").status_code == 200
    cookie = cookie_for(client)
    token = cookie.split(".", 1)[0]
    with auth._SESSIONS_LOCK:
        before = auth._SESSIONS[token]["expires"]

    assert client.get("/api/auth/me").status_code == 200

    with auth._SESSIONS_LOCK:
        after = auth._SESSIONS[token]["expires"]
    assert after == before
