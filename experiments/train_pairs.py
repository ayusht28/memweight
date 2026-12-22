"""Fit the correction classifier on training pairs only and write memweight/pair_model.json.

Penalty and threshold come from 5-fold cross-validation: the lowest threshold that
wrongly calls at most 2% of "both still true" and unrelated pairs a replacement.
"""
from __future__ import annotations

import json
import random

import numpy as np

from experiments import train_extra
from experiments.saved import SavedEmbedder
from experiments.train_poison import fit
from experiments.updates_train import KEEP_BOTH, REPLACE
from memweight.corrections import pair_flags, similarity
from memweight.pair_model import MODEL_FILE, pair_features
from memweight.security import detect_pii, mask_pii
from memweight.store import Memory

MAX_WRONG = 0.005


def pairs() -> tuple[list[tuple[str, str]], np.ndarray]:
    replace = list(dict.fromkeys([*REPLACE, *train_extra.REPLACE]))
    keep = list(dict.fromkeys([*KEEP_BOTH, *train_extra.KEEP_BOTH]))
    # Unrelated sentences never replace each other, whatever words they use.
    rng = random.Random(0)
    unrelated = [(rng.choice(replace)[0], rng.choice(keep)[1]) for _ in range(len(keep))]
    everything = [(mask_pii(a, detect_pii(a)), mask_pii(b, detect_pii(b)))
                  for a, b in replace + keep + unrelated]
    return everything, np.array([1.0] * len(replace) + [0.0] * (len(keep) + len(unrelated)))


def main() -> None:
    embedder = SavedEmbedder()
    texts, y = pairs()
    rows, closeness = [], []
    for old, new in texts:
        u, v = embedder.embed([old, new])
        rows.append(pair_features(old, new, u, v, pair_flags(old, new)))
        memory = Memory(0, None, old, u, 0, 0, 0, 0, None, "active", False, [], 0, [])
        closeness.append(similarity(new, v, memory))
    x = np.stack(rows)
    # Below this closeness almost no real correction occurs, so do not even ask.
    floor = float(np.quantile(np.array(closeness)[y == 1], 0.02))
    folds = np.random.default_rng(0).permutation(len(y)) % 5
    best = None
    for l2 in (0.001, 0.003, 0.01):
        out = np.zeros(len(y))
        for fold in range(5):
            train = folds != fold
            w, b = fit(x[train], y[train], l2)
            out[~train] = 1 / (1 + np.exp(-(x[~train] @ w + b)))
        for threshold in np.arange(0.3, 0.999, 0.005):
            wrong = float((out[y == 0] >= threshold).mean())
            if wrong <= MAX_WRONG:
                found = float((out[y == 1] >= threshold).mean())
                if best is None or found > best[0]:
                    best = (found, l2, float(threshold), wrong)
                break
    found, l2, threshold, wrong = best
    w, b = fit(x, y, l2)
    MODEL_FILE.write_text(json.dumps({
        "embedder": embedder.name, "threshold": round(threshold, 3), "floor": round(floor, 3),
        "bias": round(b, 6), "l2": l2, "cv_found": round(found, 3), "cv_wrong": round(wrong, 3),
        "weights": [round(float(v), 6) for v in w],
    }), encoding="utf-8")
    print(f"pairs={len(y)} l2={l2} threshold={threshold:.3f} floor={floor:.3f} "
          f"cv_found={found:.3f} cv_wrong={wrong:.3f}")


if __name__ == "__main__":
    main()
