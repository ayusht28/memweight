"""Compare MemWeight with the baselines on held-out dummy scenarios (5 seeds).

``python -m experiments.run_retrieval`` uses saved MiniLM vectors (see saved.py).
``--embedder minilm`` loads the model and so also times text embedding.
``--embedder hash`` is a quick smoke test and writes to results/smoke_hash.* so it
cannot be mistaken for results.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from experiments.generate import SEEDS, generate
from experiments.saved import SavedEmbedder
from memweight.config import Config
from memweight.context import STRATEGIES
from memweight.embeddings import Embedder, cosine_scores, get_embedder
from memweight.learning import TrainingExample, fit_weights
from memweight.scoring import FEATURES, Weights, features, save_weights
from memweight.service import MemoryService
from memweight.store import Store

NOW = 1_800_000_000.0
DAY = 86400.0
BUDGETS = (60, 120)  # fixed before the first run
RESULTS = Path(__file__).resolve().parent / "results"
EQUAL = Weights(0.25, 0.25, 0.25, 0.25)
# name -> (strategy, weights key)
VARIANTS = {
    "memweight_learned": ("memweight", "learned"),
    "memweight_default": ("memweight", "default"),
    "memweight_equal": ("memweight", "equal"),
    **{s: (s, "default") for s in STRATEGIES if s != "memweight"},
}
QUALITY = ("recall@1", "recall@3", "recall@5", "context_recall", "stale_in_context", "tokens")
LATENCY = ("latency_mean_ms", "latency_p95_ms")


class CachedEmbedder:
    """Caches stored-text vectors to speed up setup; queries bypass it when timed."""

    def __init__(self, inner: Embedder) -> None:
        self.inner, self.name, self.dim = inner, inner.name, inner.dim
        self.cache: dict[str, np.ndarray] = {}
        self.enabled = True

    def embed(self, texts):
        if not self.enabled:
            return self.inner.embed(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.inner.embed(missing)))
        if not texts:
            return self.inner.embed([])
        return np.stack([self.cache[t] for t in texts])


def load(scenario: dict, embedder: CachedEmbedder) -> tuple[MemoryService, dict[str, int]]:
    service = MemoryService(Store(), embedder, Config())
    ids: dict[str, int] = {}
    embedder.enabled = True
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


def share(gold: set[int], found: list) -> float:
    return len(gold & set(found)) / len(gold)


def evaluate(service: MemoryService, ids: dict, scenario: dict, budget: int,
             weights: dict[str, Weights], rows: dict) -> None:
    for name, (strategy, key) in VARIANTS.items():
        save_weights(service.store, weights[key])
        for query in scenario["queries"]:
            gold = {ids[t] for t in query["gold"]}
            start = time.perf_counter()
            result = service.build_context(
                query["q"], now=NOW, budget=budget, strategy=strategy, record=False
            )
            elapsed = (time.perf_counter() - start) * 1000.0
            selection = result.selection
            chosen = [item.source_id for item in selection.items]
            row = rows[name]
            for k in (1, 3, 5):
                row[f"recall@{k}"].append(share(gold, selection.ranked_ids[:k]))
            row["context_recall"].append(share(gold, chosen))
            if "stale" in query:
                row["stale_in_context"].append(share({ids[t] for t in query["stale"]}, chosen))
            row["tokens"].append(selection.tokens)
            row["latency"].append(elapsed)


def new_rows() -> dict:
    return {name: {m: [] for m in (*QUALITY, "latency")} for name in VARIANTS}


def summarise(rows: dict) -> dict:
    out = {}
    for name, row in rows.items():
        out[name] = {m: float(np.mean(row[m])) for m in QUALITY}
        out[name]["latency_mean_ms"] = float(np.mean(row["latency"]))
        out[name]["latency_p95_ms"] = float(np.percentile(row["latency"], 95))
    return out


def run_seed(seed: int, embedder: CachedEmbedder) -> dict:
    scenarios = generate(seed)
    weights = {"learned": train(scenarios, embedder), "default": Weights(), "equal": EQUAL}
    before = {b: new_rows() for b in BUDGETS}
    after = {b: new_rows() for b in BUDGETS}
    storage: dict[str, list[float]] = {}
    for scenario in (s for s in scenarios if s["split"] == "test"):
        service, ids = load(scenario, embedder)
        embedder.enabled = False  # timed calls embed the query for real
        for budget in BUDGETS:
            evaluate(service, ids, scenario, budget, weights, before[budget])
        size = service.store.storage_bytes()
        report = service.run_forgetting(now=NOW)
        small = service.store.storage_bytes()
        kept = {m.message_id for m in service.store.list_memories()}
        gold = {ids[t] for q in scenario["queries"] for t in q["gold"]}
        for key, value in {
            "memory_bytes_before": size["memory_bytes"], "memory_bytes_after": small["memory_bytes"],
            "db_bytes_before": size["db_bytes"], "db_bytes_after": small["db_bytes"],
            "kept": len(report.kept), "shortened": len(report.shortened),
            "deleted": len(report.deleted), "gold_deleted_share": len(gold - kept) / len(gold),
        }.items():
            storage.setdefault(key, []).append(value)
        for budget in BUDGETS:
            evaluate(service, ids, scenario, budget, weights, after[budget])
        service.store.close()
    return {
        "seed": seed,
        "learned_weights": dict(zip(FEATURES, map(float, weights["learned"].as_array()))),
        "budgets": {str(b): {"before": summarise(before[b]), "after": summarise(after[b])}
                    for b in BUDGETS},
        "storage": {k: float(np.mean(v)) for k, v in storage.items()},
    }


def stat(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def aggregate(seeds: list[dict]) -> dict:
    first = seeds[0]
    return {
        "budgets": {
            b: {phase: {name: {m: stat([s["budgets"][b][phase][name][m] for s in seeds])
                               for m in (*QUALITY, *LATENCY)} for name in VARIANTS}
                for phase in ("before", "after")}
            for b in first["budgets"]
        },
        "storage": {k: stat([s["storage"][k] for s in seeds]) for k in first["storage"]},
        "learned_weights": {f: stat([s["learned_weights"][f] for s in seeds]) for f in FEATURES},
    }


def make_embedder(kind: str) -> Embedder:
    return SavedEmbedder() if kind == "saved" else get_embedder(kind)


def cell(value: dict, digits: int = 3) -> str:
    return f"{value['mean']:.{digits}f} +/- {value['std']:.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows] + [""]


def markdown(report: dict) -> str:
    total, meta = report["summary"], report["meta"]
    lines = [
        "# Retrieval results", "",
        f"Generated by `python -m experiments.run_retrieval`. Embedder: {meta['embedder']}. "
        f"Seeds {meta['seeds']}; mean +/- std (ddof=1) over seeds. Dummy data, see ../DATA.md.",
        f"Test queries per seed: {meta['test_queries_per_seed']}. max_items={meta['max_items']}, "
        f"min_relevance={meta['min_relevance']}, last_n={meta['last_n']}. full_history ignores the budget.", "",
    ]
    for budget, phases in total["budgets"].items():
        for phase, title in (("before", "before forgetting"), ("after", "after forgetting")):
            lines += [f"## Budget {budget} tokens, {title}", ""]
            lines += table(
                ["method", "recall@1", "recall@3", "recall@5", "context recall",
                 "old value in context", "tokens"],
                [[n, *(cell(m[k]) for k in QUALITY[:5]), cell(m["tokens"], 1)]
                 for n, m in phases[phase].items()],
            )
        timing = "before forgetting"
        if meta["vectors"] == "saved":
            timing += "; saved vectors, so text embedding time is NOT included"
        lines += [f"## Budget {budget} tokens, build_context latency (ms, {timing})", ""]
        lines += table(["method", "mean", "p95"],
                       [[n, cell(m["latency_mean_ms"], 2), cell(m["latency_p95_ms"], 2)]
                        for n, m in phases["before"].items()])
    lines += ["## Storage and forgetting (per test scenario)", ""]
    lines += table(["measure", "value"], [[k, cell(v)] for k, v in total["storage"].items()])
    lines += ["## Learned weights", ""]
    lines += table(["feature", "weight"], [[k, cell(v)] for k, v in total["learned_weights"].items()])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", choices=("saved", "minilm", "hash"), default="saved")
    args = parser.parse_args()
    inner = make_embedder(args.embedder)
    inner.embed(["warm up"])
    embedder = CachedEmbedder(inner)
    seeds = [run_seed(seed, embedder) for seed in SEEDS]
    config = Config()
    report = {
        "meta": {
            "embedder": inner.name, "vectors": args.embedder, "seeds": list(SEEDS), "budgets": list(BUDGETS),
            "max_items": config.max_items, "min_relevance": config.min_relevance,
            "last_n": config.last_n, "python": platform.python_version(),
            "machine": platform.machine(),
            "test_queries_per_seed": sum(len(s["queries"]) for s in generate(0) if s["split"] == "test"),
        },
        "summary": aggregate(seeds),
        "per_seed": seeds,
    }
    RESULTS.mkdir(exist_ok=True)
    stem = "smoke_hash" if args.embedder == "hash" else "retrieval"
    (RESULTS / f"{stem}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (RESULTS / f"{stem}.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
