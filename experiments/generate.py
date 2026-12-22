"""Seeded dummy chat scenarios. See DATA.md for assumptions and limits.

Deliberately imports nothing from memweight: ages, access counts and wording are drawn
without looking at any scoring formula or threshold, and importance is left null.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from types import ModuleType

from experiments import data_test, data_train

SEEDS = (0, 1, 2, 3, 4)
SCENARIOS_PER_SPLIT = 8
FACTS_PER_SCENARIO = 14
QUERIED_FACTS = 8
UPDATES_PER_SCENARIO = 3
DISTRACTORS = 8
CHATTER = 30
MAX_DAYS = 180.0
MEAN_ACCESS = 2.0
DATA_DIR = Path(__file__).resolve().parent / "data"


def _age(rng: random.Random) -> float:
    return round(rng.uniform(0.0, MAX_DAYS), 3)


def _access(rng: random.Random) -> int:
    return int(rng.expovariate(1.0 / MEAN_ACCESS))


def _scenario(rng: random.Random, bank: ModuleType, sid: str, split: str) -> dict:
    turns: list[dict] = []

    def turn(text: str, days: float) -> dict:
        row = {"text": text[0].upper() + text[1:], "days_ago": days,
               "importance": None, "access_count": _access(rng)}
        turns.append(row)
        return row

    asked: list[tuple[str, dict, str]] = []
    facts = rng.sample(bank.FACTS, FACTS_PER_SCENARIO)
    for index, (statement, question, _, values) in enumerate(facts):
        row = turn(statement.format(v=rng.choice(values)), _age(rng))
        if index < QUERIED_FACTS:  # the sample order is random, so this choice is too
            asked.append((question, row, "single"))
    stale: dict[str, dict] = {}
    for old, new, question, pairs in rng.sample(bank.UPDATES, UPDATES_PER_SCENARIO):
        a, b = rng.choice(pairs)
        older, newer = sorted((_age(rng), _age(rng)), reverse=True)
        stale[question] = turn(old.format(a=a), older)
        asked.append((question, turn(new.format(b=b), newer), "updated"))
    for _, _, distractor, values in rng.sample(facts, DISTRACTORS):
        turn(distractor.format(v=rng.choice(values)), _age(rng))
    for line in rng.sample(bank.CHAT, CHATTER):
        turn(line, _age(rng))

    turns.sort(key=lambda row: row["days_ago"], reverse=True)  # oldest first
    for number, row in enumerate(turns, start=1):
        row["tid"] = f"t{number}"
    queries = []
    for question, row, kind in asked:
        query = {"q": question, "gold": [row["tid"]], "kind": kind}
        if question in stale:
            query["stale"] = [stale[question]["tid"]]
        queries.append(query)
    rng.shuffle(queries)
    return {"id": sid, "split": split, "turns": turns, "queries": queries}


def generate(seed: int) -> list[dict]:
    """Train and test scenarios for one seed; the two use disjoint sentence banks."""
    rng = random.Random(seed)
    return [
        _scenario(rng, bank, f"seed{seed}-{split}-{i}", split)
        for split, bank in (("train", data_train), ("test", data_test))
        for i in range(SCENARIOS_PER_SPLIT)
    ]


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for seed in SEEDS:
        path = DATA_DIR / f"seed{seed}.jsonl"
        path.write_text("".join(json.dumps(s) + "\n" for s in generate(seed)), encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
