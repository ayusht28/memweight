"""How often is the outdated fact among the three suggestions shown to the user?

``python -m experiments.measure_suggestions``: unseen2 scenarios, saved MiniLM vectors.
"""
from __future__ import annotations

import numpy as np

from experiments import data_unseen2
from experiments.generate import SEEDS
from experiments.run_compare import load, scenarios
from experiments.saved import SavedEmbedder
from memweight.corrections import suggest_replaced


def main() -> None:
    embedder = SavedEmbedder()
    rates = []
    for seed in SEEDS:
        hits = []
        for scenario in scenarios(seed, data_unseen2, "test"):
            service, ids, _ = load(scenario, embedder)
            memories = {m.message_id: m for m in service.store.list_memories(status=None)}
            for query in scenario["queries"]:
                for tid in query.get("stale", ()):
                    old, new = memories[ids[tid]], memories[ids[query["gold"][0]]]
                    if old.status == "superseded":
                        hits.append(1.0)  # already handled automatically
                        continue
                    older = [m for m in memories.values() if m.status == "active"
                             and m.id != new.id and m.created_at <= new.created_at]
                    found = suggest_replaced(new.text, new.embedding, older)
                    hits.append(float(old.id in {m.id for m in found}))
        rates.append(np.mean(hits))
    print(f"outdated fact replaced or suggested: {np.mean(rates):.3f} +/- {np.std(rates, ddof=1):.3f}")


if __name__ == "__main__":
    main()
