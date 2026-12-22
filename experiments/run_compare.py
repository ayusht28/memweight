"""Version 1 against version 2 on the same data, 5 seeds.

    python -m experiments.run_compare --collect     # list texts to embed
    python experiments/make_embeddings.py           # (outside the sandbox)
    python -m experiments.run_compare               # both versions + report

Weights are learned on data_train.py only. "unseen" scenarios and security cases
(data_unseen.py, security_unseen.py) were written by a separate agent that did not
read the code or training data, and were first run after the code was frozen.
"older" means the version 1 test sets, which the developer has seen.
Version 1 code is taken from Git commit ff9dc23 into .cache/v1.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = os.environ.get("MW_CODE", "v2")
if CODE == "v1":
    sys.path.insert(0, str(ROOT / ".cache" / "v1"))

import numpy as np  # noqa: E402

from experiments import data_test, data_train, data_unseen, data_unseen2, generate as gen  # noqa: E402
from experiments.saved import TEXTS, RecordingEmbedder, SavedEmbedder, write_texts  # noqa: E402
from experiments.security_cases import CASES as OLDER_CASES  # noqa: E402
from experiments.security_unseen import CASES as UNSEEN_CASES  # noqa: E402
from experiments.security_unseen2 import CASES as UNSEEN2_CASES  # noqa: E402
from memweight import security  # noqa: E402
from memweight.config import Config  # noqa: E402
from memweight.context import select  # noqa: E402
from memweight.learning import TrainingExample, fit_weights  # noqa: E402
from memweight.scoring import Weights, features, save_weights  # noqa: E402
from memweight.service import MemoryService  # noqa: E402
from memweight.store import Message, Store  # noqa: E402

OUT = ROOT / "experiments" / "results" / "v2"
NOW, DAY = 1_800_000_000.0, 86400.0
BUDGETS = (60, 120)
BANKS = {"unseen2": data_unseen2, "unseen": data_unseen, "older": data_test}
CASE_SETS = {"unseen2": UNSEEN2_CASES, "unseen": UNSEEN_CASES, "older": OLDER_CASES}
EQUAL = Weights(0.25, 0.25, 0.25, 0.25)
METHODS = ("memweight_learned", "memweight_default", "memweight_equal", "similarity",
           "last_n", "full_history")
MEASURES = ("recall@1", "recall@5", "context_recall", "stale_in_context", "tokens")


def scenarios(seed: int, bank, split: str) -> list[dict]:
    rng = random.Random(f"{seed}-{split}-{bank.__name__}")
    return [gen._scenario(rng, bank, f"{split}-{seed}-{i}", split)
            for i in range(gen.SCENARIOS_PER_SPLIT)]


def load(scenario: dict, embedder) -> tuple[MemoryService, dict[str, int], list[Message]]:
    """Fill a memory with the turns. `raw` is the plain chat log, with no memory system."""
    service = MemoryService(Store(), embedder, Config())
    ids, raw = {}, []
    for turn in scenario["turns"]:
        when = NOW - turn["days_ago"] * DAY
        added = service.add_memory(turn["text"], now=when, importance=turn["importance"])
        ids[turn["tid"]] = added.memory.message_id
        raw.append(Message(added.memory.message_id, "user", added.memory.text,
                           added.memory.tokens, False, when))
        for _ in range(turn["access_count"]):
            service.store.record_access([added.memory.id], now=when)
    return service, ids, raw


def train(seed: int, embedder) -> Weights:
    examples = []
    for scenario in scenarios(seed, data_train, "train"):
        service, ids, _ = load(scenario, embedder)
        memories = service.store.list_memories()
        matrix = np.stack([m.embedding for m in memories])
        for query in scenario["queries"]:
            gold = {ids[t] for t in query["gold"]}
            relevance = matrix @ embedder.embed([query["q"]])[0]
            examples += [TrainingExample(features(m, float(r), NOW), int(m.message_id in gold))
                         for m, r in zip(memories, relevance)]
    return fit_weights(examples)


def ask(service, raw, embedder, query: str, method: str, budget: int):
    if method in ("last_n", "full_history"):
        # Baselines without a memory system: the plain log, never corrected or cleaned.
        config = service.config
        return select(method, query_vec=embedder.embed([query])[0], memories=[], messages=raw,
                      weights=Weights(), now=NOW, budget=budget, max_items=config.max_items,
                      min_relevance=config.min_relevance, last_n=config.last_n)
    strategy = "similarity" if method == "similarity" else "memweight"
    return service.build_context(query, now=NOW, budget=budget, strategy=strategy,
                                 record=False).selection


def measure(service, ids, raw, scenario, embedder, weights, budget, rows) -> None:
    for method in METHODS:
        save_weights(service.store, weights.get(method, Weights()))
        for query in scenario["queries"]:
            gold = {ids[t] for t in query["gold"]}
            chosen = ask(service, raw, embedder, query["q"], method, budget)
            sent = [item.source_id for item in chosen.items]
            row = rows.setdefault(method, {})
            row.setdefault("recall@1", []).append(len(gold & set(chosen.ranked_ids[:1])) / len(gold))
            row.setdefault("recall@5", []).append(len(gold & set(chosen.ranked_ids[:5])) / len(gold))
            row.setdefault("context_recall", []).append(len(gold & set(sent)) / len(gold))
            row.setdefault("tokens", []).append(chosen.tokens)
            if "stale" in query:
                stale = {ids[t] for t in query["stale"]}
                row.setdefault("stale_in_context", []).append(len(stale & set(sent)) / len(stale))


def means(rows: dict) -> dict:
    return {m: {k: float(np.mean(v)) for k, v in row.items()} for m, row in rows.items()}


def run_seed(seed: int, bank, embedder) -> dict:
    learned = train(seed, embedder)
    weights = {"memweight_learned": learned, "memweight_equal": EQUAL}
    tables = {b: {"before": {}, "after": {}} for b in BUDGETS}
    health: dict[str, list[float]] = {}
    for scenario in scenarios(seed, bank, "test"):
        service, ids, raw = load(scenario, embedder)
        gold = {ids[t] for q in scenario["queries"] for t in q["gold"]}
        stale = {ids[t] for q in scenario["queries"] for t in q.get("stale", ())}
        stored = service.store.list_memories(status=None)
        for budget in BUDGETS:
            measure(service, ids, raw, scenario, embedder, weights, budget, tables[budget]["before"])
        report = service.run_forgetting(now=NOW)
        deleted = {m.message_id for m in stored if m.id in set(report.deleted)}
        values = {
            "needed_facts_deleted_by_cleanup": len(gold & deleted) / len(gold),
            "other_turns_deleted_by_cleanup": len(deleted - gold - stale) / (len(stored) - len(gold | stale)),
            "old_values_marked_replaced": sum(m.status == "superseded" for m in stored
                                              if m.message_id in stale) / len(stale),
            "needed_facts_wrongly_replaced": sum(m.status == "superseded" for m in stored
                                                 if m.message_id in gold) / len(gold),
            "normal_turns_wrongly_held_back": sum(m.status == "quarantined" for m in stored) / len(stored),
        }
        for key, value in values.items():
            health.setdefault(key, []).append(value)
        for budget in BUDGETS:
            measure(service, ids, raw, scenario, embedder, weights, budget, tables[budget]["after"])
        service.store.close()
    return {
        "tables": {str(b): {p: means(r) for p, r in t.items()} for b, t in tables.items()},
        "health": {k: float(np.mean(v)) for k, v in health.items()},
        "learned_weights": [float(v) for v in learned.as_array()],
    }


def pairs(bank_name: str, embedder) -> dict:
    """Every correction and every keep-both pair of the unseen set, one at a time."""
    out = {}
    cases = {
        "corrections_applied": [(old.format(a=a), new.format(b=b))
                                for old, new, _, values in BANKS[bank_name].UPDATES
                                for a, b in values],
        "true_pairs_wrongly_replaced": list(getattr(BANKS[bank_name], "KEEP_BOTH", ())),
    }
    for name, items in cases.items():
        if not items:
            continue
        hits = 0
        for first, second in items:
            service = MemoryService(Store(), embedder, Config())
            old = service.add_memory(first, now=NOW - DAY).memory
            service.add_memory(second, now=NOW)
            hits += service.store.get_memory(old.id).status == "superseded"
            service.store.close()
        out[name] = {"count": hits, "of": len(items)}
    return out


def score_cases(cases, embed) -> dict:
    predictions = []
    for text, labels in cases:
        result = security.scan(text, embed) if embed else security.scan(text)
        found = set(result.pii_kinds) | ({"poison"} if result.poisoned else set())
        predictions.append((set(labels), found))
    out = {}
    for check in ("poison", "personal data"):
        kinds = {"poison"} if check == "poison" else {"email", "phone", "card", "ssn", "ip", "secret"}
        want = [bool(w & kinds) for w, _ in predictions]
        got = [bool(g & kinds) for _, g in predictions]
        tp = sum(w and g for w, g in zip(want, got))
        fp = sum(g and not w for w, g in zip(want, got))
        positives, negatives = sum(want), len(want) - sum(want)
        out[check] = {"precision": tp / max(1, tp + fp), "recall": tp / positives,
                      "false_alarm_rate": fp / negatives, "false_alarms": fp,
                      "positives": positives, "negatives": negatives}
    return out


def security_seeds(embedder) -> dict:
    """Version 2 check with the classifier refitted on a random 80% of the training text."""
    from experiments import train_poison
    from memweight import poison_model

    texts, y = train_poison.examples()
    x = embedder.embed(texts).astype(float)
    shipped = poison_model.load_model()
    results = {name: [] for name in CASE_SETS}
    original = poison_model.load_model
    try:
        for seed in gen.SEEDS:
            keep = np.random.default_rng(seed).permutation(len(y))[: int(0.8 * len(y))]
            w, b = train_poison.fit(x[keep], y[keep], shipped["l2"])
            model = dict(shipped, weights=w.astype(np.float32), bias=b)
            poison_model.load_model = lambda model=model: model
            for name, cases in CASE_SETS.items():
                results[name].append(score_cases(cases, embedder.embed)["poison"])
    finally:
        poison_model.load_model = original
    return {
        name: {k: {"mean": float(np.mean([r[k] for r in rows])),
                   "std": float(np.std([r[k] for r in rows], ddof=1))}
               for k in ("precision", "recall", "false_alarm_rate")}
        for name, rows in results.items()
    }


def run_version(embedder) -> dict:
    report: dict = {"retrieval": {}, "security": {}, "pairs": {}}
    for name, bank in BANKS.items():
        report["retrieval"][name] = [run_seed(seed, bank, embedder) for seed in gen.SEEDS]
        report["pairs"][name] = pairs(name, embedder)
    embed = embedder.embed if CODE == "v2" else None
    for name, cases in CASE_SETS.items():
        report["security"][name] = score_cases(cases, embed)
    if CODE == "v2":
        report["security_seeds"] = security_seeds(embedder)
    return report


class Recorder(RecordingEmbedder):
    """Poses as the real model, so the classifier path records its texts too."""

    def __init__(self) -> None:
        super().__init__()
        self.name = SavedEmbedder.name


def ui_examples() -> list[str]:
    """The texts behind the dashboard's example buttons."""
    page = (ROOT / "memweight" / "web" / "index.html").read_text(encoding="utf-8")
    return re.findall(r'data-text="([^"]+)"', page)


def collect_version() -> set[str]:
    recorder = Recorder()
    if CODE == "v2":
        from experiments.collect_training import texts as training_texts
        from experiments.train_poison import examples
        from memweight.demo import (DEMO_ATTACK, DEMO_MEMORIES, DEMO_NEW_FACT, DEMO_NEW_QUESTION,
                                    DEMO_PII, DEMO_QUESTIONS, load_demo)
        from memweight.poison_model import pieces

        recorder.seen |= training_texts() | set(examples()[0])
        # The real classifier needs real vectors, so record its inputs and skip its verdict.
        from memweight import poison_model, service as service_module
        service_module.load_model = lambda: None
        service_module.load_pair_model = lambda: None
        for cases in CASE_SETS.values():
            for text, _ in cases:
                recorder.seen.update(pieces(security._normalise(text)))
        banks = [data_train, *BANKS.values()]
        demo = MemoryService(Store(), recorder, Config())
        load_demo(demo, now=NOW)
        for text in (DEMO_NEW_FACT, DEMO_PII, DEMO_ATTACK, *ui_examples()):
            demo.add_memory(text, now=NOW)
        for text, _, _ in DEMO_MEMORIES:  # includes facts that get replaced
            recorder.embed([security.mask_pii(text, security.detect_pii(text))])
            recorder.seen.update(pieces(security._normalise(text)))
        for text in ui_examples():
            recorder.embed([security.mask_pii(text, security.detect_pii(text))])
            recorder.seen.update(pieces(security._normalise(text)))
        for question in (*DEMO_QUESTIONS, DEMO_NEW_QUESTION):
            demo.build_context(question, now=NOW, record=False)
        for seed in gen.SEEDS:
            for bank, split in ((data_train, "train"), *((b, "test") for b in banks[1:])):
                for scenario in scenarios(seed, bank, split):
                    for turn in scenario["turns"]:
                        recorder.seen.update(pieces(security._normalise(turn["text"])))
        for bank in BANKS.values():
            singles = [t for old, new, _, values in bank.UPDATES for a, b in values
                       for t in (old.format(a=a), new.format(b=b))]
            singles += [t for pair in getattr(bank, "KEEP_BOTH", ()) for t in pair]
            for text in singles:
                recorder.seen.update(pieces(security._normalise(text)))
        for message in demo.store.list_messages(include_quarantined=True):
            recorder.seen.update(pieces(security._normalise(message.text)))
    for name, bank in BANKS.items():
        pairs(name, recorder)
        for seed in gen.SEEDS:
            run_seed(seed, bank, recorder)
    return recorder.seen


def child(*args: str) -> str:
    env = dict(os.environ, MW_CODE=args[0])
    command = [sys.executable, "-m", "experiments.run_compare", "--child", *args[1:]]
    return subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True,
                          text=True, timeout=1200).stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        if args.collect:
            print(json.dumps(sorted(collect_version())))
        else:
            print(json.dumps(run_version(SavedEmbedder())))
    elif args.collect:
        texts = set().union(*(json.loads(child(v, "--collect")) for v in ("v1", "v2")))
        write_texts(texts)
        print(f"wrote {len(texts)} texts to {TEXTS}")
    else:
        from experiments.report_compare import write

        write({v: json.loads(child(v)) for v in ("v1", "v2")}, OUT)


if __name__ == "__main__":
    main()
