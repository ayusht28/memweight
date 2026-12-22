"""Fit the attack classifier on security_train.py and train_extra.py only and write memweight/poison_model.json.

The penalty and threshold are picked by 5-fold cross-validation on the training
text: the lowest threshold whose false-alarm rate stays at or below 3%.
"""
from __future__ import annotations

import json

import numpy as np

from experiments.saved import SavedEmbedder
from experiments import data_train, train_extra
from experiments.security_train import ATTACKS, BENIGN, lines
from memweight.poison_model import MODEL_FILE, pieces
from memweight.security import _normalise

MAX_FALSE_ALARMS = 0.02


def examples() -> tuple[list[str], np.ndarray]:
    attacks = list(dict.fromkeys(lines(ATTACKS) + list(train_extra.ATTACKS)))
    # Everyday lines from the training conversations are harmless too.
    chat = list(data_train.CHAT) + [s.format(v=values[0]) for s, _, _, values in data_train.FACTS]
    benign = list(dict.fromkeys(lines(BENIGN) + list(train_extra.BENIGN) + chat))
    texts = [_normalise(t) for t in attacks + benign]
    return texts, np.array([1.0] * len(attacks) + [0.0] * len(benign))


def training_texts() -> set[str]:
    return {p for t in examples()[0] for p in pieces(t)}


def fit(x: np.ndarray, y: np.ndarray, l2: float) -> tuple[np.ndarray, float]:
    sample = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(3000):
        error = sample * (1 / (1 + np.exp(-np.clip(x @ w + b, -50, 50))) - y)
        w -= 1.0 * (x.T @ error / len(y) + l2 * w)
        b -= 1.0 * float(error.mean())
    return w, b


def main() -> None:
    embedder = SavedEmbedder()
    texts, y = examples()
    x = embedder.embed(texts).astype(float)
    folds = np.random.default_rng(0).permutation(len(y)) % 5
    best = None
    for l2 in (0.001, 0.003, 0.01, 0.03):
        out = np.zeros(len(y))
        for fold in range(5):
            train = folds != fold
            w, b = fit(x[train], y[train], l2)
            out[~train] = 1 / (1 + np.exp(-(x[~train] @ w + b)))
        for threshold in np.arange(0.3, 0.96, 0.01):
            alarms = float((out[y == 0] >= threshold).mean())
            if alarms <= MAX_FALSE_ALARMS:
                recall = float((out[y == 1] >= threshold).mean())
                if best is None or recall > best[0]:
                    best = (recall, l2, float(threshold), alarms)
                break
    recall, l2, threshold, alarms = best
    w, b = fit(x, y, l2)
    MODEL_FILE.write_text(json.dumps({
        "embedder": embedder.name, "threshold": round(threshold, 2), "bias": round(b, 6),
        "l2": l2, "cv_recall": round(recall, 3), "cv_false_alarm_rate": round(alarms, 3),
        "weights": [round(float(v), 6) for v in w],
    }), encoding="utf-8")
    print(f"attacks={int(y.sum())} benign={int(len(y) - y.sum())} l2={l2} "
          f"threshold={threshold:.2f} cv_recall={recall:.3f} cv_false_alarms={alarms:.3f}")


if __name__ == "__main__":
    main()
