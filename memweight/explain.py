"""Plain-words reasons for why a memory was chosen. Shown in the dashboard."""
from __future__ import annotations

from memweight.scoring import Weights, features
from memweight.store import Memory

DAY = 86400.0


def _match(relevance: float) -> str:
    if relevance >= 0.55:
        return "It matches your question closely"
    if relevance >= 0.3:
        return "It is related to your question"
    return "It matches your question only weakly"


def _age(seconds: float) -> str:
    days = int(max(0.0, seconds) // DAY)
    if days == 0:
        return "used or added today"
    return "last used or added yesterday" if days == 1 else f"last used or added {days} days ago"


def why(
    strategy: str, memory: Memory | None, relevance: float, weights: Weights, now: float
) -> str:
    if strategy == "last_n":
        return "It is one of the newest messages. This method does not look at the question."
    if strategy == "full_history" or memory is None:
        return "Full history sends everything, whatever you ask."
    if strategy == "similarity":
        return f"{_match(relevance)}. This method looks at nothing else."
    f = features(memory, relevance, now)
    notes = []
    if f.importance >= 0.8:
        notes.append("it is marked very important")
    elif f.importance >= 0.5:
        notes.append("it is a lasting fact about you")
    last = memory.last_accessed_at or memory.created_at
    notes.append(f"it was {_age(now - last)}")
    if memory.access_count:
        times = "once" if memory.access_count == 1 else f"{memory.access_count} times"
        notes.append(f"it has been used {times}")
    share = weights.relevance * f.relevance
    total = share + sum(getattr(weights, n) * getattr(f, n)
                        for n in ("recency", "importance", "frequency"))
    lead = f"{_match(relevance)} ({share / total:.0%} of its score)" if total else _match(relevance)
    return f"{lead}. Also: {', '.join(notes)}."
