"""Shared helpers to turn training conversations into weight-learning examples."""
from __future__ import annotations


import numpy as np

from experiments.saved import SavedEmbedder
from memweight.config import Config
from memweight.embeddings import Embedder, cosine_scores, get_embedder
from memweight.learning import TrainingExample, fit_weights
from memweight.scoring import Weights, features
from memweight.service import MemoryService
from memweight.store import Store

NOW = 1_800_000_000.0
DAY = 86400.0


class CachedEmbedder:
    """Caches vectors, so each text is embedded once."""

    def __init__(self, inner: Embedder) -> None:
        self.inner, self.name, self.dim = inner, inner.name, inner.dim
        self.cache: dict[str, np.ndarray] = {}

    def embed(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.inner.embed(missing)))
        if not texts:
            return self.inner.embed([])
        return np.stack([self.cache[t] for t in texts])


def load(scenario: dict, embedder: CachedEmbedder) -> tuple[MemoryService, dict[str, int]]:
    service = MemoryService(Store(), embedder, Config())
    ids: dict[str, int] = {}
    for turn in scenario["turns"]:
        when = NOW - turn["days_ago"] * DAY
        added = service.add_memory(turn["text"], now=when, importance=turn["importance"])
        ids[turn["tid"]] = added.memory.message_id
        for _ in range(turn["access_count"]):
            service.store.record_access([added.memory.id], now=when)
    return service, ids


def training_examples(scenarios: list[dict], embedder: CachedEmbedder) -> list[TrainingExample]:
    """One example per (query, memory), from train scenarios only."""
    examples: list[TrainingExample] = []
    for scenario in (s for s in scenarios if s["split"] == "train"):
        service, ids = load(scenario, embedder)
        memories = service.store.list_memories()
        matrix = np.stack([m.embedding for m in memories])
        for query in scenario["queries"]:
            gold = {ids[t] for t in query["gold"]}
            relevance = cosine_scores(embedder.embed([query["q"]])[0], matrix)
            examples += [
                TrainingExample(features(m, float(r), NOW), int(m.message_id in gold))
                for m, r in zip(memories, relevance)
            ]
    return examples


def train(scenarios: list[dict], embedder: CachedEmbedder) -> Weights:
    return fit_weights(training_examples(scenarios, embedder))


def make_embedder(kind: str) -> Embedder:
    return SavedEmbedder() if kind == "saved" else get_embedder(kind)
