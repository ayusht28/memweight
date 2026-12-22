"""Write every dummy text the experiments embed to experiments/embeddings/texts.json.

``python -m experiments.collect_texts``. It runs the experiment once with a
recording embedder. Which texts get embedded does not depend on the vectors,
because cleanup never looks at them.
"""
from __future__ import annotations

from experiments import run_retrieval
from experiments.generate import SEEDS
from experiments.saved import TEXTS, RecordingEmbedder, write_texts
from memweight.config import Config
from memweight.demo import (
    DEMO_ATTACK, DEMO_NEW_FACT, DEMO_NEW_QUESTION, DEMO_PII, DEMO_QUESTIONS, load_demo,
)
from memweight.service import MemoryService
from memweight.store import Store

NOW = run_retrieval.NOW


def collect() -> set[str]:
    recorder = RecordingEmbedder()
    recorder.embed(["warm up"])
    embedder = run_retrieval.CachedEmbedder(recorder)
    for seed in SEEDS:
        run_retrieval.run_seed(seed, embedder)
    # The demo data, so tests can check the demo with real vectors.
    demo = MemoryService(Store(), recorder, Config())
    load_demo(demo, now=NOW)
    for text in (DEMO_NEW_FACT, DEMO_PII, DEMO_ATTACK):
        demo.add_memory(text, now=NOW)
    for question in (*DEMO_QUESTIONS, DEMO_NEW_QUESTION):
        demo.build_context(question, now=NOW, record=False)
    demo.run_forgetting(now=NOW)
    return recorder.seen


def main() -> None:
    texts = collect()
    write_texts(texts)
    print(f"wrote {len(texts)} texts to {TEXTS}")


if __name__ == "__main__":
    main()
