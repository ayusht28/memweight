"""Write data/train.jsonl for ``python -m memweight.learning``, from TRAIN scenarios only.

``python -m experiments.make_training_file [--seed 0] [--embedder minilm|hash]``
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.generate import generate
from experiments.run_retrieval import CachedEmbedder, training_examples
from memweight.config import PROJECT_ROOT
from memweight.embeddings import get_embedder
from memweight.learning import save_examples

DEFAULT_OUT = PROJECT_ROOT / "data" / "train.jsonl"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embedder", choices=("minilm", "hash"), default="minilm")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    examples = training_examples(generate(args.seed), CachedEmbedder(get_embedder(args.embedder)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_examples(str(args.out), examples)
    positives = sum(e.label for e in examples)
    print(f"wrote {len(examples)} examples ({positives} positive) to {args.out}")


if __name__ == "__main__":
    main()
