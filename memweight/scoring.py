"""Memory scoring: four features, combined by non-negative weights that sum to 1."""
from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from memweight.store import Memory, Store

FEATURES = ("relevance", "recency", "importance", "frequency")
HALF_LIFE_DAYS = 30.0
FREQ_CAP = 20

_EMPHASIS = re.compile(r"\b(remember|important|never forget)\b", re.IGNORECASE)
_PERSONAL = re.compile(
    r"\b(name|named|allergic|allergy|allergies|diagnosed|birthday|live in|lives in)\b", re.IGNORECASE
)
_PREFERENCE = re.compile(r"\b(like|likes|prefer|prefers|favorite|favourite)\b", re.IGNORECASE)
_SMALL_TALK = re.compile(
    r"\b(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening|night))\b", re.IGNORECASE
)
# A lasting statement about the speaker: worth keeping even when it is rarely used.
_LASTING = re.compile(
    r"\b(my|our|i'm|i am|i've|i have|i live|i work|i go|i take|i keep|i can't|i cannot|i always|"
    r"i usually|i never)\b", re.IGNORECASE)
_PASSING = re.compile(
    r"\b(today|yesterday|tonight|this (morning|afternoon|evening|week)|last night|right now)\b",
    re.IGNORECASE)
_REQUEST = re.compile(r"^(can|could|would|will|do|does|is|are|any|how|what|why|please)\b|\?\s*$",
                      re.IGNORECASE)


@dataclass(frozen=True)
class Features:
    relevance: float
    recency: float
    importance: float
    frequency: float


@dataclass(frozen=True)
class Weights:
    relevance: float = 0.55
    recency: float = 0.15
    importance: float = 0.20
    frequency: float = 0.10

    def as_array(self) -> np.ndarray:
        return np.array([getattr(self, name) for name in FEATURES], dtype=float)

    @classmethod
    def from_array(cls, a: Sequence[float] | np.ndarray) -> Weights:
        """Clip negatives and normalise; defaults if nothing positive remains."""
        values = np.asarray(a, dtype=float)
        if values.shape != (len(FEATURES),) or not np.all(np.isfinite(values)):
            raise ValueError("weights must be four finite numbers")
        values = np.clip(values, 0.0, None)
        total = float(values.sum())
        if total <= 0.0:
            return cls()
        return cls(*(float(v) for v in values / total))


EQUAL_WEIGHTS = Weights(0.25, 0.25, 0.25, 0.25)


def _clip(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def recency(memory: Memory, now: float) -> float:
    last = memory.last_accessed_at if memory.last_accessed_at is not None else memory.created_at
    age_days = max(0.0, now - last) / 86400.0
    return 0.5 ** (age_days / HALF_LIFE_DAYS)


def frequency(access_count: int) -> float:
    return min(1.0, math.log1p(max(0, access_count)) / math.log1p(FREQ_CAP))


def features(memory: Memory, relevance: float, now: float) -> Features:
    return Features(
        relevance=_clip(relevance),
        recency=recency(memory, now),
        importance=_clip(memory.importance),
        frequency=frequency(memory.access_count),
    )


def score(f: Features, w: Weights) -> float:
    return _clip(sum(getattr(f, name) * getattr(w, name) for name in FEATURES))


def estimate_importance(text: str) -> float:
    value = 0.3
    if _EMPHASIS.search(text):
        value += 0.5
    if _PERSONAL.search(text):
        value += 0.3
    if _PREFERENCE.search(text):
        value += 0.1
    if _LASTING.search(text):
        value += 0.2
    if _SMALL_TALK.search(text) or _REQUEST.search(text.strip()):
        value -= 0.2
    if _PASSING.search(text) and not _EMPHASIS.search(text):
        value -= 0.2
    return _clip(round(value, 6))


def load_weights(store: Store) -> Weights:
    raw = store.get_setting("weights")
    if raw is None:
        return Weights()
    try:
        return Weights.from_array(json.loads(raw))
    except (ValueError, TypeError):
        return Weights()


def save_weights(store: Store, w: Weights) -> None:
    store.set_setting("weights", json.dumps([float(v) for v in w.as_array()]))
