"""Forgetting: a query-independent retention score decides keep / shorten / delete."""
from __future__ import annotations

import re
from dataclasses import dataclass

from memweight.config import count_tokens
from memweight.scoring import estimate_importance, frequency, recency
from memweight.store import Memory

PROTECT_IMPORTANCE = 0.8
GRACE_DAYS = 7
KEEP_AT = 0.40
DELETE_BELOW = 0.15
SHORT_TOKENS = 24

_FILLER = re.compile(r"^(?:well\s*,|so\s*,|by the way\s*,|just so you know\s*,)\s*", re.IGNORECASE)
_SENTENCE_END = re.compile(
    r"(?<=[.!?])(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bMrs\.)(?<!\be\.g\.)(?<!\bi\.e\.)\s+"
)


@dataclass(frozen=True)
class Decision:
    memory_id: int
    action: str
    retention: float
    new_text: str | None = None


def retention(memory: Memory, now: float) -> float:
    value = (
        0.4 * recency(memory, now)
        + 0.4 * min(1.0, max(0.0, memory.importance))
        + 0.2 * frequency(memory.access_count)
    )
    return min(1.0, max(0.0, value))


def shorten_text(text: str, max_tokens: int = SHORT_TOKENS) -> str:
    """Deterministic shortening. Mask tags hold no spaces, so word cuts never split one."""
    short = " ".join(text.split())
    while (match := _FILLER.match(short)) is not None:
        short = short[match.end():]
    # Keep the most important sentence (ties: the first).
    short = max(_SENTENCE_END.split(short), key=estimate_importance)
    while (match := _FILLER.match(short)) is not None:
        short = short[match.end():]
    words = short.split(" ")
    while words and count_tokens(" ".join(words)) > max_tokens:
        words.pop()
    short = " ".join(words)
    if not short or len(short) >= len(text):
        return text
    return short


def decide(memory: Memory, now: float) -> Decision:
    kept = retention(memory, now)
    protected = (
        memory.status == "quarantined"
        or memory.importance >= PROTECT_IMPORTANCE
        or now - memory.created_at < GRACE_DAYS * 86400
        or kept >= KEEP_AT
    )
    if protected:
        return Decision(memory.id, "keep", kept)
    if kept < DELETE_BELOW:
        return Decision(memory.id, "delete", kept)
    if not memory.shortened:
        short = shorten_text(memory.text)
        if count_tokens(short) < count_tokens(memory.text):
            return Decision(memory.id, "shorten", kept, short)
    return Decision(memory.id, "keep", kept)
