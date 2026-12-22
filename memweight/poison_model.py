"""A small trained classifier that catches attacks the fixed rules miss.

Logistic regression on MiniLM sentence vectors. It is trained by
experiments/train_poison.py and only runs when the app uses the same text model.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from memweight.text import sentences

MODEL_FILE = Path(__file__).resolve().parent / "poison_model.json"
Embed = Callable[[Sequence[str]], np.ndarray]


@lru_cache(maxsize=1)
def load_model() -> dict | None:
    if not MODEL_FILE.is_file():
        return None
    data = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    data["weights"] = np.asarray(data["weights"], dtype=np.float32)
    return data


def pieces(normalised: str) -> list[str]:
    """The whole text and each sentence, so padding cannot hide an attack."""
    parts = sentences(normalised)
    return list(dict.fromkeys([normalised.strip(), *(p for p in parts if len(p.split()) >= 3)]))


def resembles_attack(normalised: str, embed: Embed) -> bool:
    model = load_model()
    if model is None or not normalised.strip():
        return False
    logits = embed(pieces(normalised)) @ model["weights"] + model["bias"]
    return bool(np.max(1.0 / (1.0 + np.exp(-logits))) >= model["threshold"])
