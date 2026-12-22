"""A small trained classifier: does the new sentence make the old one out of date?

It catches corrections that carry no change word. Logistic regression over the two
MiniLM vectors and a few word counts, trained by experiments/train_pairs.py.
"""
from __future__ import annotations

import json
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np

from memweight.text import content_words

MODEL_FILE = Path(__file__).resolve().parent / "pair_model.json"


@lru_cache(maxsize=1)
def load_model() -> dict | None:
    if not MODEL_FILE.is_file():
        return None
    data = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    data["weights"] = np.asarray(data["weights"], dtype=float)
    return data


def pair_features(
    old: str, new: str, old_vec: np.ndarray, new_vec: np.ndarray, flags: tuple[bool, bool, bool]
) -> np.ndarray:
    """`flags`: the new text has a change word, has an "also" word, fills the same slot."""
    u, v = old_vec.astype(float), new_vec.astype(float)
    a, b = content_words(old), content_words(new)
    shared = len(a & b)
    scalars = [
        u @ v, shared / max(1, min(len(a), len(b))), shared / max(1, len(a | b)),
        *map(float, flags),
        SequenceMatcher(None, old.lower().split(), new.lower().split()).ratio(),
    ]
    return np.concatenate([scalars, np.abs(u - v) * 3, u * v * 10])


def outdated_probability(features: np.ndarray) -> float:
    model = load_model()
    if model is None:
        return 0.0
    logit = float(features @ model["weights"] + model["bias"])
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))
