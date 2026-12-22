"""Empty, very long, wrong and hostile input against the real API."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from memweight.api import create_app
from memweight.config import Config
from memweight.embeddings import HashEmbedder
from memweight.service import MemoryService
from memweight.store import Store

NOW = 1_800_000_000.0
DAY = 86400.0
JSON = {"content-type": "application/json"}


@pytest.fixture
def svc() -> MemoryService:
    return MemoryService(Store(), HashEmbedder(), Config(min_relevance=0.0))


@pytest.fixture
def client(svc) -> TestClient:
    return TestClient(create_app(svc, clock=lambda: NOW))


def post(client, path, body):
    return client.post(path, content=json.dumps(body), headers=JSON)


@pytest.mark.parametrize("value", ["no", "false", 0, "off", None])
def test_only_a_real_false_deletes(client, svc, value):
    svc.add_memory("The weather was dull.", now=NOW - 400 * DAY)
    assert post(client, "/api/forget", {"dry_run": value}).status_code == 422
    assert post(client, "/api/forget", {"dryrun": False}).status_code == 422
    assert len(svc.store.list_memories()) == 1


@pytest.mark.parametrize("path, key", [
    ("/api/memories", "text"), ("/api/chat", "message"), ("/api/compare", "query"),
])
@pytest.mark.parametrize("value", ["", "  ", "\x00", "\u200b\u200b", "a" * 2001, 7, None, ["a"]])
def test_bad_text_is_refused(client, svc, path, key, value):
    assert post(client, path, {key: value}).status_code == 422
    assert svc.store.list_memories(status=None) == []


def test_control_characters_are_removed(client):
    saved = post(client, "/api/memories", {"text": "I like\x00 tea\x1b[31m"}).json()
    assert saved["memory"]["text"] == "I like tea[31m"


@pytest.mark.parametrize("body", [
    {"query": "a", "budget": "5"}, {"query": "a", "budget": True}, {"query": "a", "budget": -1},
    {"query": "a", "budget": 1e30}, {"query": "a", "extra": 1},
])
def test_wrong_types_and_fields(client, body):
    assert post(client, "/api/compare", body).status_code == 422


def test_huge_body_is_refused(client):
    response = client.post("/api/memories", content=b"x" * 1_000_000, headers=JSON)
    assert response.status_code == 413


def test_markup_is_returned_as_data_with_safety_headers(client):
    text = "I like <img src=x onerror=alert(1)> and <script>alert(2)</script>"
    response = post(client, "/api/memories", {"text": text})
    assert response.status_code == 200 and response.headers["content-type"] == "application/json"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_many_requests_at_once(client):
    def one(i: int) -> int:
        if i % 3 == 0:
            return post(client, "/api/forget", {"dry_run": False}).status_code
        if i % 3 == 1:
            return post(client, "/api/memories", {"text": f"My locker number is {i}."}).status_code
        return post(client, "/api/chat", {"message": f"I park in bay {i}."}).status_code

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(one, range(60))) == {200}


def test_version_1_database_still_opens(tmp_path):
    path = str(tmp_path / "old.db")
    store = Store(path)
    store._conn.execute("ALTER TABLE memories DROP COLUMN replaced_by")
    store._conn.commit()
    store.close()
    service = MemoryService(Store(path), HashEmbedder(), Config())
    service.add_memory("My name is Robin", now=NOW)
    assert service.stats()["active"] == 1
