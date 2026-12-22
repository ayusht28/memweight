"""Context selection: MemWeight and the three baselines."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from memweight.config import count_tokens
from memweight.embeddings import cosine_scores
from memweight.scoring import Weights, features, score
from memweight.store import Memory, Message

STRATEGIES = ("memweight", "similarity", "last_n", "full_history")


@dataclass(frozen=True)
class Item:
    source_id: int | None
    memory_id: int | None
    text: str
    score: float
    relevance: float


@dataclass(frozen=True)
class Selection:
    strategy: str
    items: list[Item]
    context: str
    tokens: int
    ranked_ids: list[int]  # source (message) ids in preference order, before the budget cut


def format_context(texts: Sequence[str]) -> str:
    if not texts:
        return ""
    return "Known facts:\n" + "\n".join(f"- {text}" for text in texts)


def _fits(items: Sequence[Item], item: Item, budget: int) -> bool:
    return count_tokens(format_context([i.text for i in items] + [item.text])) <= budget


def _result(strategy: str, chosen: list[Item], ranked: Sequence[Item]) -> Selection:
    context = format_context([item.text for item in chosen])
    ids = dict.fromkeys(item.source_id for item in ranked if item.source_id is not None)
    return Selection(strategy, chosen, context, count_tokens(context), list(ids))


def _rank_memories(
    strategy: str, query_vec: np.ndarray, memories: Sequence[Memory],
    weights: Weights, now: float, min_relevance: float,
) -> list[Item]:
    active = [m for m in memories if m.status == "active"]
    if not active:
        return []
    relevances = cosine_scores(query_vec, np.stack([m.embedding for m in active]))
    scored: list[tuple[float, int, Item]] = []
    for memory, raw in zip(active, relevances):
        f = features(memory, float(raw), now)
        if f.relevance < min_relevance:
            continue
        total = score(f, weights)
        key = total if strategy == "memweight" else f.relevance
        item = Item(memory.message_id, memory.id, memory.text, total, f.relevance)
        scored.append((key, memory.id, item))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in scored]


def select(
    strategy: str, *, query_vec: np.ndarray, memories: Sequence[Memory],
    messages: Sequence[Message], weights: Weights, now: float, budget: int,
    max_items: int, min_relevance: float, last_n: int,
) -> Selection:
    """Choose context. All strategies except full_history obey budget and max_items."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")

    if strategy in ("memweight", "similarity"):
        ranked = _rank_memories(strategy, query_vec, memories, weights, now, min_relevance)
        chosen: list[Item] = []
        for item in ranked:
            if len(chosen) >= max_items:
                break
            if _fits(chosen, item, budget):
                chosen.append(item)
        return _result(strategy, chosen, ranked)

    # Blank text marks a message the user deleted.
    history = [
        Item(m.id, None, m.text, 0.0, 0.0) for m in messages if not m.quarantined and m.text
    ]
    if strategy == "full_history":
        return _result(strategy, history, history[::-1])
    newest = history[::-1][: max(0, last_n)]
    packed: list[Item] = []  # newest first
    for item in newest:
        if len(packed) >= max_items or not _fits(packed, item, budget):
            break
        packed.append(item)
    return _result(strategy, packed[::-1], newest)
