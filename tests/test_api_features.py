from __future__ import annotations

from app import auth, main, userdata
from tests.conftest import login


def test_registration_and_guest_search(indexed_client, runtime_dirs):
    guest = indexed_client.post("/api/search", json={"query": "OPEC oil prices"})
    assert guest.status_code == 200
    guest_body = guest.json()
    assert guest_body["guest"] is True
    assert "history_id" not in guest_body
    assert len(guest_body["results"]) == 3
    assert "parameters" in guest_body
    assert guest_body["parameters"]["K"] == 10
    assert guest_body["response_time_ms"] >= 0
    assert any("<mark>" in item["snippet_html"] for item in guest_body["results"])

    registered = indexed_client.post(
        "/api/auth/register",
        json={"username": "charlie", "password": "CharliePassword123!"},
    )
    assert registered.status_code == 201
    assert registered.json()["role"] == "user"
    assert indexed_client.get("/api/auth/me").json()["username"] == "charlie"

    duplicate = indexed_client.post(
        "/api/auth/register",
        json={"username": "charlie", "password": "AnotherPassword123!"},
    )
    assert duplicate.status_code == 400
    short = indexed_client.post(
        "/api/auth/register", json={"username": "shorty", "password": "short"}
    )
    assert short.status_code == 422


def test_guest_cannot_use_account_endpoints(indexed_client, runtime_dirs):
    assert indexed_client.get("/api/history").status_code == 401
    assert indexed_client.get("/api/profile").status_code == 401
    assert indexed_client.get("/api/saved").status_code == 401
    assert indexed_client.post(
        "/api/history/anything/save",
        headers={"Content-Type": "application/json"},
        content=b"{}",
    ).status_code == 401
    assert indexed_client.get("/api/settings/search").status_code == 401


def test_authenticated_history_saved_search_relevance_and_downloads(
    indexed_client, runtime_dirs
):
    assert login(indexed_client, "bob", "BobPassword123!").status_code == 200
    response = indexed_client.post("/api/search", json={"query": "OPEC oil prices"})
    assert response.status_code == 200
    body = response.json()
    assert body["guest"] is False
    history_id = body["history_id"]
    assert history_id
    assert body["parameters"] == {
        "index": "default",
        "model": "TF-IDF",
        "matching": "cosine",
        "K": 10,
        "max_query_terms": 10,
        "on_exceed": "truncate",
    }
    newid = body["results"][0]["newid"]

    saved = indexed_client.post(
        f"/api/history/{history_id}/save",
        headers={"Content-Type": "application/json"},
        content=b"{}",
    )
    assert saved.status_code == 200
    assert saved.json()["entry"]["saved"] is True

    marked = indexed_client.put(
        f"/api/history/{history_id}/relevance",
        json={"relevant": [newid]},
    )
    assert marked.status_code == 200
    marked_entry = marked.json()["entry"]
    assert any(item["relevant"] for item in marked_entry["results"])

    history = indexed_client.get("/api/history").json()["entries"]
    assert [item["id"] for item in history] == [history_id]
    saved_list = indexed_client.get("/api/saved").json()["entries"]
    assert len(saved_list) == 1

    reopened = indexed_client.get(f"/api/history/{history_id}")
    assert reopened.status_code == 200
    assert reopened.json()["query_raw"] == "OPEC oil prices"

    profile = indexed_client.get("/api/profile").json()
    assert profile["saved_count"] == 1
    assert "oil" in profile["profile"]["term_weights"]
    assert profile["profile"]["relevant_docs"]

    csv_download = indexed_client.get(f"/api/history/{history_id}/download?format=csv")
    assert csv_download.status_code == 200
    assert "text/csv" in csv_download.headers["content-type"]
    assert "attachment" in csv_download.headers["content-disposition"]
    json_download = indexed_client.get(f"/api/history/{history_id}/download?format=json")
    assert json_download.status_code == 200

    entry = indexed_client.get(f"/api/history/{history_id}").json()
    assert [download["format"] for download in entry["downloads"]] == ["csv", "json"]

    deleted = indexed_client.delete(f"/api/history/{history_id}")
    assert deleted.status_code == 200
    assert indexed_client.get("/api/history").json()["entries"] == []


def test_test_query_relevance_and_p_at_k(indexed_client, runtime_dirs):
    assert login(indexed_client, "bob", "BobPassword123!").status_code == 200
    response = indexed_client.post(
        "/api/search", json={"query": "crude", "test_class": "crude"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["p_at_k"] == round(
        sum(1 for item in body["results"] if "crude" in item["classes"]) / 10, 4
    )
    wrong = indexed_client.post(
        "/api/search", json={"query": "crude", "test_class": "not-a-class"}
    )
    assert wrong.status_code == 400


def test_admin_search_settings_and_query_size_policy(
    indexed_client, runtime_dirs, mini_index, monkeypatch
):
    monkeypatch.setattr(main, "_load_named_index", lambda name: mini_index)
    assert login(indexed_client, "alice", "AlicePassword123!").status_code == 200
    assert indexed_client.get("/api/settings/search").status_code == 200
    payload = {
        "index": "default",
        "model": "TF-IDF",
        "matching": "cosine",
        "max_query_terms": 2,
        "on_exceed": "refuse",
        "k": 2,
    }
    saved = indexed_client.put("/api/settings/search", json=payload)
    assert saved.status_code == 200
    refused = indexed_client.post(
        "/api/search", json={"query": "OPEC oil prices wheat"}
    )
    assert refused.status_code == 400
    assert "maximum is 2" in refused.json()["detail"]

    payload["on_exceed"] = "truncate"
    assert indexed_client.put("/api/settings/search", json=payload).status_code == 200
    truncated = indexed_client.post(
        "/api/search", json={"query": "OPEC oil prices wheat"}
    )
    assert truncated.status_code == 200
    body = truncated.json()
    assert body["truncated"] is True
    assert body["processed_terms"] == ["opec", "oil"]
    assert body["dropped_terms"] == ["price", "wheat"]
    assert len(body["results"]) <= 2


def test_regular_user_cannot_change_settings(indexed_client, runtime_dirs):
    assert login(indexed_client, "bob", "BobPassword123!").status_code == 200
    assert indexed_client.get("/api/settings/search").status_code == 403
    response = indexed_client.put(
        "/api/settings/search",
        json={
            "index": "default",
            "model": "BoW",
            "matching": "or",
            "max_query_terms": 4,
            "on_exceed": "truncate",
            "k": 5,
        },
    )
    assert response.status_code == 403


def test_pages_and_admin_dashboard(indexed_client, runtime_dirs):
    assert indexed_client.get("/search").status_code == 200
    assert indexed_client.get("/login").status_code == 200
    assert "Create account" in indexed_client.get("/register").text
    assert login(indexed_client, "alice", "AlicePassword123!").status_code == 200
    assert "Paramètres de recherche" in indexed_client.get("/").text
    summary = indexed_client.get("/api/evaluation/summary")
    assert summary.status_code == 200
    assert "available" in summary.json()
    assert indexed_client.get("/profile").status_code == 200
    assert indexed_client.get("/saved").status_code == 200
