"""Saved MiniLM vectors, so experiments can run without loading PyTorch.

1. ``python -m experiments.run_compare --collect`` records every text the experiment will embed.
2. ``experiments/make_embeddings.py`` turns that list into MiniLM vectors.
3. ``SavedEmbedder`` looks the vectors up during the real run.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from memweight.embeddings import HashEmbedder, MiniLMEmbedder

FOLDER = Path(__file__).resolve().parent / "embeddings"
TEXTS = FOLDER / "texts.json"
VECTORS = FOLDER / "vectors.npz"
HOW_TO = (
    "run: python -m experiments.run_compare --collect && "
    "python experiments/make_embeddings.py"
)


class RecordingEmbedder(HashEmbedder):
    """Remembers every text it is asked to embed (vectors themselves are unused)."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.seen.update(texts)
        return super().embed(texts)


class SavedEmbedder:
    """Looks up MiniLM vectors computed earlier. Unknown text is an error."""

    name = MiniLMEmbedder.name
    dim = MiniLMEmbedder.dim

    def __init__(self, path: Path = VECTORS) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"no saved embeddings at {path}; {HOW_TO}")
        with np.load(path, allow_pickle=False) as data:
            self.table = dict(zip(data["texts"].tolist(), data["vectors"]))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        missing = [t for t in texts if t not in self.table]
        if missing:
            raise KeyError(f"no saved embedding for {missing[0]!r}; {HOW_TO}")
        return np.stack([self.table[t] for t in texts])


def write_texts(texts: set[str], path: Path = TEXTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(texts), indent=0), encoding="utf-8")
