"""Fit the scoring weights with non-negative logistic regression (training data only)."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from memweight.config import load_config
from memweight.scoring import FEATURES, Features, Weights, save_weights
from memweight.store import Store


@dataclass(frozen=True)
class TrainingExample:
    features: Features
    label: int


def _number(row: dict, key: str, line: int) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"line {line}: {key} must be a number")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"line {line}: {key} must be in [0, 1]")
    return float(value)


def load_examples(path: str) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    with open(path, encoding="utf-8") as handle:
        for line, text in enumerate(handle, start=1):
            if not text.strip():
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"line {line}: expected an object")
            values = {name: _number(row, name, line) for name in FEATURES}
            label = _number(row, "label", line)
            if label not in (0.0, 1.0):
                raise ValueError(f"line {line}: label must be 0 or 1")
            examples.append(TrainingExample(Features(**values), int(label)))
    return examples


def save_examples(path: str, examples: Sequence[TrainingExample]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            row = {name: getattr(example.features, name) for name in FEATURES}
            row["label"] = example.label
            handle.write(json.dumps(row) + "\n")


def fit_weights(
    examples: Sequence[TrainingExample], *, lr: float = 0.5, epochs: int = 2000, l2: float = 0.001
) -> Weights:
    y = np.array([e.label for e in examples], dtype=float)
    positives = float(y.sum())
    negatives = float(len(y)) - positives
    if positives <= 0 or negatives <= 0:
        raise ValueError("training data needs both classes")
    x = np.array([[getattr(e.features, n) for n in FEATURES] for e in examples], dtype=float)
    sample = np.where(y == 1.0, len(y) / (2 * positives), len(y) / (2 * negatives))
    coef = np.zeros(len(FEATURES))
    bias = 0.0
    for _ in range(epochs):
        logits = np.clip(x @ coef + bias, -500.0, 500.0)
        error = sample * (1.0 / (1.0 + np.exp(-logits)) - y)
        coef = np.clip(coef - lr * (x.T @ error / len(y) + l2 * coef), 0.0, None)
        bias -= lr * float(error.mean())
    return Weights.from_array(coef)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit MemWeight weights from training data.")
    parser.add_argument("train", help="JSONL file of training examples")
    args = parser.parse_args(argv)
    weights = fit_weights(load_examples(args.train))
    config = load_config()
    store = Store(config.db_path)
    try:
        save_weights(store, weights)
    finally:
        store.close()
    print(json.dumps({name: round(getattr(weights, name), 4) for name in FEATURES}))


if __name__ == "__main__":
    main()
