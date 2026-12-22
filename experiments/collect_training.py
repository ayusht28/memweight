"""List every text needed for tuning, so make_embeddings.py can embed it.

``python -m experiments.collect_training``. Covers training data, the older test
sets and the demo. The unseen test sets are added by collect_texts.py.
"""
from __future__ import annotations

from experiments import train_extra
from experiments.saved import TEXTS, write_texts
from experiments.security_cases import CASES
from experiments.train_poison import training_texts
from experiments.updates_train import KEEP_BOTH, REPLACE
from memweight.poison_model import pieces
from memweight.security import _normalise, mask_pii, detect_pii


def texts() -> set[str]:
    found = training_texts()
    for pair in (*REPLACE, *KEEP_BOTH, *train_extra.REPLACE, *train_extra.KEEP_BOTH):
        found |= {mask_pii(t, detect_pii(t)) for t in pair}
    from experiments.train_pairs import pairs

    found |= {t for pair in pairs()[0] for t in pair}
    for text, _ in CASES:
        found |= set(pieces(_normalise(text)))
    return found


def main() -> None:
    write_texts(texts())
    print(f"wrote {len(texts())} texts to {TEXTS}")


if __name__ == "__main__":
    main()
