"""Phase 3: scoring, forgetting, token budget and the baselines."""
from __future__ import annotations

import numpy as np
import pytest

from memweight.config import count_tokens
from memweight.context import STRATEGIES, format_context, select
from memweight.embeddings import HashEmbedder
from memweight.forgetting import decide, retention, shorten_text
from memweight.scoring import (EQUAL_WEIGHTS, Features, Weights, estimate_importance, features,
                               frequency, load_weights, recency, save_weights, score)
from memweight.store import Store

NOW = 1_800_000_000.0
DAY = 86400.0
EMB = HashEmbedder()


def add(store: Store, text: str, *, days: float = 0, importance: float = 0.3, access: int = 0,
        status: str = "active"):
    when = NOW - days * DAY
    mid = store.add_message("user", text, now=when, quarantined=status == "quarantined")
    memory = store.add_memory(text=text, embedding=EMB.embed([text])[0], importance=importance,
                              now=when, message_id=mid, status=status)
    for _ in range(access):
        store.record_access([memory.id], now=when)
    return store.get_memory(memory.id)


def run(store: Store, strategy: str, query: str = "green tea", **kw):
    args = dict(query_vec=EMB.embed([query])[0], memories=store.list_memories(),
                messages=store.list_messages(), weights=Weights(), now=NOW, budget=200,
                max_items=10, min_relevance=0.0, last_n=10)
    args.update(kw)
    return select(strategy, **args)


def test_equal_weights_constant_exported():
    assert EQUAL_WEIGHTS == Weights(0.25, 0.25, 0.25, 0.25)


def test_recency_and_frequency():
    store = Store()
    assert recency(add(store, "a", days=30), NOW) == pytest.approx(0.5)
    assert recency(add(store, "b", days=-5), NOW) == 1.0
    assert frequency(0) == 0 and frequency(20) == pytest.approx(1) and frequency(999) == 1
    assert frequency(-3) == 0


def test_recency_uses_last_access():
    store = Store()
    memory = add(store, "a", days=90)
    store.record_access([memory.id], now=NOW)
    assert recency(store.get_memory(memory.id), NOW) == 1.0


def test_features_clipped_and_score():
    f = features(add(Store(), "a"), -0.4, NOW)
    assert f.relevance == 0.0
    assert score(Features(1, 1, 1, 1), Weights()) == pytest.approx(1)
    assert score(Features(1, 0, 0, 0), EQUAL_WEIGHTS) == pytest.approx(0.25)


def test_weights_from_array():
    w = Weights.from_array([2, -1, 1, 1])
    assert np.allclose(w.as_array(), [0.5, 0, 0.25, 0.25])
    assert Weights.from_array([0, 0, 0, 0]) == Weights()
    for bad in ([1, 2], [1, 2, 3, float("nan")]):
        with pytest.raises(ValueError):
            Weights.from_array(bad)


def test_weights_persist_and_corrupt_falls_back():
    store = Store()
    assert load_weights(store) == Weights()
    save_weights(store, EQUAL_WEIGHTS)
    assert load_weights(store) == EQUAL_WEIGHTS
    store.set_setting("weights", "not json")
    assert load_weights(store) == Weights()


def test_estimate_importance():
    plain = estimate_importance("The sky looked grey")
    assert plain == pytest.approx(0.3)
    assert estimate_importance("Please remember I am allergic to nuts") == 1.0
    assert estimate_importance("I like jazz") == pytest.approx(0.4)
    assert estimate_importance("thanks!") == pytest.approx(0.1)


LONG = "Well, the old shed behind the garage is painted a rather faded shade of blue. It leaks."


def test_shorten_text():
    short = shorten_text(LONG, 8)
    assert count_tokens(short) <= 8 and not short.lower().startswith("well")
    assert shorten_text("Short one.") == "Short one."
    assert "[EMAIL]" in shorten_text("so, mail [EMAIL] soon. Then rest.")


@pytest.mark.parametrize("kw, action", [
    (dict(days=400, status="quarantined"), "keep"),
    (dict(days=400, importance=0.8), "keep"),
    (dict(days=6, importance=0.0), "keep"),
    (dict(days=10, importance=0.5), "keep"),
    (dict(days=400, importance=0.1), "delete"),
    (dict(days=200, importance=0.5), "shorten"),
])
def test_decide(kw, action):
    decision = decide(add(Store(), LONG, **kw), NOW)
    assert decision.action == action
    assert (decision.new_text is not None) == (action == "shorten")


def test_decide_keeps_if_cannot_shorten_or_already_shortened():
    store = Store()
    assert decide(add(store, "tiny fact", days=200, importance=0.5), NOW).action == "keep"
    memory = add(store, LONG, days=200, importance=0.5)
    store.update_text(memory.id, LONG, memory.embedding)
    assert decide(store.get_memory(memory.id), NOW).action == "keep"


def test_retention_ignores_relevance_and_is_bounded():
    memory = add(Store(), "a", importance=1.0, access=50)
    assert retention(memory, NOW) == pytest.approx(1.0)


def filled() -> Store:
    store = Store()
    for i in range(30):
        add(store, f"green tea note number {i}", days=30 - i)
    return store


def test_format_context():
    assert format_context([]) == ""
    assert format_context(["a", "b"]) == "Known facts:\n- a\n- b"


@pytest.mark.parametrize("strategy", ["memweight", "similarity", "last_n"])
@pytest.mark.parametrize("budget", [0, 3, 20, 60])
def test_budget_respected(strategy, budget):
    result = run(filled(), strategy, budget=budget)
    assert result.tokens == count_tokens(result.context) <= budget


@pytest.mark.parametrize("strategy", ["memweight", "similarity", "last_n"])
def test_max_items(strategy):
    assert len(run(filled(), strategy, budget=4000, max_items=4).items) == 4


def test_full_history_ignores_budget_and_is_chronological():
    result = run(filled(), "full_history", budget=1)
    assert len(result.items) == 30 and result.tokens > 100
    assert result.items[0].text.endswith(" 0") and result.ranked_ids[0] == 30


def test_last_n_window_order_and_stop():
    store = filled()
    result = run(store, "last_n", budget=4000, last_n=3)
    assert [i.text[-2:] for i in result.items] == ["27", "28", "29"]
    add(store, "short", days=0.5)
    add(store, "a very long message " * 20)
    add(store, "tail", days=-1)
    assert [i.text for i in run(store, "last_n", budget=30).items] == ["tail"]


def test_greedy_skips_oversized_item():
    store = Store()
    add(store, "green tea " * 30, importance=1.0)
    add(store, "green tea please")
    result = run(store, "memweight", budget=20)
    assert [i.text for i in result.items] == ["green tea please"]
    assert len(result.ranked_ids) == 2


def test_quarantined_and_blank_never_selected():
    store = Store()
    add(store, "green tea secret", status="quarantined")
    gone = add(store, "green tea gone")
    store.blank_message(gone.message_id)
    store.delete_memory(gone.id)
    for strategy in STRATEGIES:
        assert run(store, strategy).items == []


def test_min_relevance_and_ties():
    store = Store()
    first, second = add(store, "green tea"), add(store, "green tea")
    assert run(store, "similarity").ranked_ids == [second.message_id, first.message_id]
    assert run(store, "similarity", query="truck engine", min_relevance=0.5).items == []


def test_importance_reorders_memweight_but_not_similarity():
    store = Store()
    vital = add(store, "green tea matters a lot to me", importance=1.0)
    exact = add(store, "green tea", importance=0.0)
    w = Weights(0.1, 0.0, 0.9, 0.0)
    assert run(store, "memweight", weights=w).ranked_ids[0] == vital.message_id
    assert run(store, "similarity", weights=w).ranked_ids[0] == exact.message_id


def test_unknown_strategy():
    with pytest.raises(ValueError):
        run(Store(), "magic")


def test_shorten_keeps_most_important_sentence():
    text = "The weather was grey all day. So, remember I am allergic to nuts. We stayed in."
    assert shorten_text(text) == "remember I am allergic to nuts."
    assert shorten_text("The sky was grey. The road was wet.") == "The sky was grey."
