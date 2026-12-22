"""Draw docs/charts/*.png and the dashboard's results.json from results/v2/compare.json.

``python -m experiments.make_charts``. No numbers are typed in by hand.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from memweight.config import PROJECT_ROOT

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))

import matplotlib  # noqa: E402  (the cache folder must be set first)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results" / "v2"
CHARTS = PROJECT_ROOT / "docs" / "charts"
WEB = PROJECT_ROOT / "memweight" / "web" / "results.json"
BLUE, GREY = "#2b59c3", "#9aa5b8"
NAMES = {
    "memweight_learned": "MemWeight (learned weights)",
    "memweight_default": "MemWeight (default weights)",
    "memweight_equal": "MemWeight (equal weights)",
    "similarity": "Similarity only",
    "last_n": "Last N messages",
    "full_history": "Full history (no limit)",
}


def mean(seeds: list[dict], *path: str) -> float:
    values = []
    for seed in seeds:
        for key in path:
            seed = seed[key]
        values.append(seed)
    return float(np.mean(values))


def bars(name: str, title: str, labels: list[str], series: dict[str, list[float]]) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(labels) + 1.4), dpi=150)
    height = 0.8 / len(series)
    for index, (legend, values) in enumerate(series.items()):
        y = np.arange(len(labels)) + index * height - 0.4 + height / 2
        drawn = ax.barh(y, values, height, label=legend, color=(GREY, BLUE)[index])
        ax.bar_label(drawn, labels=[f"{v:.0%}" for v in values], padding=3, fontsize=8)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([])
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, 0.01), ncols=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS / name)
    plt.close(fig)


def main() -> None:
    data = json.loads((RESULTS / "compare.json").read_text(encoding="utf-8"))
    old, new = data["v1"], data["v2"]
    methods = list(NAMES)
    after = [mean(new["retrieval"]["unseen2"], "tables", "60", "after", m, "context_recall")
             for m in methods]
    before = [mean(new["retrieval"]["unseen2"], "tables", "60", "before", m, "context_recall")
              for m in methods]
    CHARTS.mkdir(parents=True, exist_ok=True)
    bars("methods.png", "Needed facts that were sent (unseen test, 60 tokens)",
         [NAMES[m] for m in methods], {"before cleanup": before, "after cleanup": after})

    health = lambda v, k: mean(v["retrieval"]["unseen2"], "health", k)  # noqa: E731
    poison = lambda v, k: v["security"]["unseen2"]["poison"][k]  # noqa: E731
    applied = lambda v: (v["pairs"]["unseen2"]["corrections_applied"]["count"]  # noqa: E731
                         / v["pairs"]["unseen2"]["corrections_applied"]["of"])
    rows = [
        ("Attacks caught", poison(old, "recall"), poison(new, "recall")),
        ("False alarms (lower is better)", poison(old, "false_alarm_rate"),
         poison(new, "false_alarm_rate")),
        ("Needed facts lost by cleanup (lower)", health(old, "needed_facts_deleted_by_cleanup"),
         health(new, "needed_facts_deleted_by_cleanup")),
        ("Corrections applied by itself", applied(old), applied(new)),
    ]
    bars("versions.png", "Version 1 against version 2 (unseen test)", [r[0] for r in rows],
         {"version 1": [r[1] for r in rows], "version 2": [r[2] for r in rows]})

    WEB.write_text(json.dumps({
        "note": "Measured on made-up test data that was not used to build the system. "
                "These are saved results, not your memories.",
        "charts": [
            {"title": "Needed facts sent", "note": "After cleanup, 60 token limit. Higher is better. "
             "Full history sends everything, with about ten times more text.",
             "rows": [{"label": NAMES[m], "value": round(v, 3)} for m, v in zip(methods, after)]},
            {"title": "Version 1 and version 2", "note": "Safety and upkeep on the same test.",
             "rows": [{"label": f"{label}: version {n}", "value": round(value, 3)}
                      for label, a, b in rows for n, value in (("1", a), ("2", b))]},
        ],
    }, indent=1), encoding="utf-8")
    print("wrote", CHARTS, "and", WEB)


if __name__ == "__main__":
    main()
