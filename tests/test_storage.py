"""Phase 2: config, embeddings and SQLite storage."""
from __future__ import annotations

import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from memweight.config import PROJECT_ROOT, count_tokens, load_config
from memweight.embeddings import HashEmbedder, cosine_scores, get_embedder
from memweight.store import Store

NOW = 1_800_000_000.0
EMB = HashEmbedder()


def add(store: Store, text: str, **kw):
    kw.setdefault("importance", 0.3)
    kw.setdefault("now", NOW)
    return store.add_memory(text=text, embedding=EMB.embed([text])[0], **kw)


def test_count_tokens():
    assert count_tokens("") == 0
    assert count_tokens("Hello, world!") == 4


def test_config_env(monkeypatch):
    monkeypatch.setenv("MEMWEIGHT_EMBEDDER", "hash")
    monkeypatch.setenv("MEMWEIGHT_PORT", "9001")
    config = load_config()
    assert (config.embedder, config.port, config.host) == ("hash", 9001, "127.0.0.1")


def test_config_bad_port(monkeypatch):
    monkeypatch.setenv("MEMWEIGHT_PORT", "abc")
    with pytest.raises(ValueError):
        load_config()


def test_embed_shapes_and_norms():
    out = EMB.embed(["green tea", "", "blue kayak"])
    assert out.shape == (3, 256) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), [1, 0, 1])
    assert EMB.embed([]).shape == (0, 256)


def test_hash_embedder_deterministic_across_processes():
    code = "from memweight.embeddings import HashEmbedder as H;print(H().embed(['blue kayak'])[0].tolist())"
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == str(EMB.embed(["blue kayak"])[0].tolist())


def test_embedder_errors():
    with pytest.raises(ValueError):
        get_embedder("nope")
    with pytest.raises(ValueError):
        HashEmbedder(0)


def test_cosine_scores():
    matrix = EMB.embed(["green tea", "truck engine"])
    scores = cosine_scores(EMB.embed(["green tea"])[0], matrix)
    assert scores[0] == pytest.approx(1.0) and scores[0] > scores[1]
    assert cosine_scores(matrix[0], np.zeros((0, 256))).shape == (0,)


def test_memory_round_trip_and_access():
    store = Store()
    memory = add(store, "I like green tea", pii_kinds=["email"], reasons=["x"])
    got = store.get_memory(memory.id)
    assert np.array_equal(got.embedding, EMB.embed(["I like green tea"])[0])
    assert (got.tokens, got.pii_kinds, got.reasons, got.access_count) == (4, ["email"], ["x"], 0)
    store.record_access([memory.id], now=NOW + 5)
    got = store.get_memory(memory.id)
    assert (got.access_count, got.last_accessed_at) == (1, NOW + 5)


def test_update_status_delete():
    store = Store()
    mid = store.add_message("user", "bad", now=NOW, quarantined=True)
    memory = add(store, "bad", status="quarantined", message_id=mid)
    assert store.list_memories() == [] and len(store.list_memories(None)) == 1
    assert store.list_messages() == [] and store.history_tokens() == 0
    store.set_status(memory.id, "active")
    assert len(store.list_messages()) == 1
    store.update_text(memory.id, "ok", EMB.embed(["ok"])[0])
    assert store.get_memory(memory.id).shortened and store.get_memory(memory.id).tokens == 1
    assert store.delete_memory(memory.id) and not store.delete_memory(memory.id)
    assert store.get_memory(memory.id) is None


def test_invalid_status_rejected():
    with pytest.raises(sqlite3.IntegrityError):
        add(Store(), "x", status="other")


def test_messages_oldest_first_and_blank():
    store = Store()
    new = store.add_message("user", "new one", now=NOW)
    old = store.add_message("user", "old one", now=NOW - 100)
    assert [m.id for m in store.list_messages()] == [old, new]
    store.blank_message(new)
    assert store.history_tokens() == 2


def test_sql_is_parameterised():
    store = Store()
    nasty = "x'); DROP TABLE memories;--"
    add(store, nasty)
    store.set_setting(nasty, nasty)
    assert store.list_memories()[0].text == nasty and store.get_setting(nasty) == nasty


def test_totals_settings_and_storage():
    store = Store()
    assert store.query_totals() == {"queries": 0, "context_tokens": 0, "full_tokens": 0, "last_context_tokens": 0}
    store.log_query(now=NOW, strategy="memweight", context_tokens=5, full_tokens=50)
    store.log_query(now=NOW, strategy="last_n", context_tokens=7, full_tokens=50)
    assert store.query_totals() == {"queries": 2, "context_tokens": 12, "full_tokens": 100, "last_context_tokens": 7}
    assert store.get_setting("k") is None
    store.set_setting("k", "1")
    store.set_setting("k", "2")
    assert store.get_setting("k") == "2"
    add(store, "héllo")
    assert store.storage_bytes()["memory_bytes"] == 6 + 256 * 4


def test_persists_and_deleted_text_leaves_disk(tmp_path):
    path = tmp_path / "sub" / "m.db"
    store = Store(str(path))
    memory = add(store, "zebraquartz lives here")
    store.close()
    store = Store(str(path))
    assert store.get_memory(memory.id).text == "zebraquartz lives here"
    store.delete_memory(memory.id)
    store.close()
    assert b"zebraquartz" not in path.read_bytes()
