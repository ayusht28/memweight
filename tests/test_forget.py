"""Complete forgetting: a forgotten fact must not survive anywhere."""
from __future__ import annotations

import pytest

from memweight import service as service_module
from memweight.config import Config
from memweight.context import STRATEGIES
from memweight.embeddings import HashEmbedder
from memweight.service import MemoryService
from memweight.store import Store

NOW = 1_800_000_000.0
DAY = 86400.0


@pytest.fixture
def made(tmp_path):
    path = tmp_path / "m.db"
    service = MemoryService(Store(str(path)), HashEmbedder(), Config(min_relevance=0.0))
    return service, path


def assert_gone(service, path, word: str) -> None:
    for name, out in service.compare(f"what about {word}?", now=NOW, budget=4000).items():
        assert word not in out.selection.context.lower(), name
    messages = service.store.list_messages(include_quarantined=True)
    assert not any(word in m.text.lower() for m in messages)
    assert not any(word in m.text.lower() for m in service.store.list_memories(status=None))
    service.store.close()
    for file in path.parent.iterdir():
        assert word.encode() not in file.read_bytes().lower(), file.name


def test_later_mentions_and_replies_are_scrubbed(made, monkeypatch):
    service, path = made
    monkeypatch.setattr(service_module, "generate_reply",
                        lambda *a: "Noted, I will avoid cashews.")
    first = service.chat("I am allergic to cashews. I also like green tea.", now=NOW).saved
    service.chat("Are cashews in pesto? Please check for me.", now=NOW)
    assert service.delete(first[0].memory.id)
    assert any("green tea" in m.text for m in service.store.list_messages())
    assert_gone(service, path, "cashew")


def test_repeated_fact_is_removed_with_one_delete(made):
    service, path = made
    a = service.add_memory("I am allergic to cashews.", now=NOW).memory
    service.add_memory("i am allergic to cashews", now=NOW)
    assert service.delete(a.id)
    assert service.store.list_memories(status=None) == []
    assert_gone(service, path, "cashew")


def test_cleanup_removes_chat_text_too(made):
    service, path = made
    old = service.add_memory("A zeppelin floated past.", now=NOW - 400 * DAY).memory
    service.store.add_message("user", "Did you know a zeppelin is big?", now=NOW)
    assert service.run_forgetting(now=NOW).deleted == [old.id]
    assert_gone(service, path, "zeppelin")


def test_shared_words_of_kept_facts_survive(made):
    service, _ = made
    a = service.add_memory("I am allergic to cashews.", now=NOW).memory
    service.add_memory("I am allergic to latex.", now=NOW)
    service.delete(a.id)
    out = service.build_context("allergic", now=NOW, strategy="full_history")
    assert "latex" in out.selection.context and "cashews" not in out.selection.context
    assert len(STRATEGIES) == 4
