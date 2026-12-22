"""Draw docs/charts/*.png from the result files. No numbers are typed in by hand.

``python -m experiments.make_charts``
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from memweight.config import PROJECT_ROOT

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))

import matplotlib  # noqa: E402  (the cache folder must be set first)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
CHARTS = PROJECT_ROOT / "docs" / "charts"
BLUE, ORANGE = "#257de0", "#f47230"  # validated pair for a white background
INK, MUTED = "#191919", "#666666"
NAMES = {
    "memweight_learned": "MemWeight (learned weights)",
    "memweight_default": "MemWeight (default weights)",
    "memweight_equal": "MemWeight (equal weights)",
    "similarity": "Similarity only",
    "last_n": "Last N messages",
    "full_history": "Full history (no limit)",
}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": INK, "axes.edgecolor": "#cccccc", "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 150,
})


def bars(ax, labels: list[str], series: list[tuple], limit: float, fmt: str) -> None:
    """Horizontal bars. series = (legend label, values, errors or None, colour)."""
    height = 0.7 / len(series)
    for number, (label, values, errors, colour) in enumerate(series):
        where = [i + (number - (len(series) - 1) / 2) * height for i in range(len(labels))]
        ax.barh(where, values, height * 0.9, xerr=errors, color=colour, label=label,
                error_kw={"ecolor": MUTED, "capsize": 2, "lw": 1})
        for y, value, error in zip(where, values, errors or [0] * len(values)):
            ax.text(value + error + limit * 0.01, y, fmt.format(value), va="center",
                    fontsize=8.5, color=INK)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, limit * 1.14)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)


def column(phase: dict, metric: str) -> tuple[list[float], list[float]]:
    return ([phase[n][metric]["mean"] for n in NAMES],
            [phase[n][metric]["std"] for n in NAMES])


def save(figure, name: str) -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    figure.savefig(CHARTS / name, bbox_inches="tight")
    plt.close(figure)


def retrieval_charts(report: dict, budget: str = "60") -> None:
    phases = report["summary"]["budgets"][budget]
    labels = list(NAMES.values())

    figure, axes = plt.subplots(2, 1, figsize=(8, 6.4), layout="constrained")
    for ax, metric, title in (
        (axes[0], "recall@1", "Needed fact ranked first (recall@1)"),
        (axes[1], "context_recall", f"Needed facts actually sent, {budget}-token budget"),
    ):
        values, errors = column(phases["before"], metric)
        bars(ax, labels, [("", values, errors, BLUE)], 1.0, "{:.2f}")
        ax.set_title(title, loc="left", fontsize=11)
    figure.supxlabel("share of needed facts (mean of 5 seeds, lines show std)",
                     fontsize=9, color=MUTED)
    save(figure, "recall.png")

    figure, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    values, errors = column(phases["before"], "tokens")
    bars(ax, labels, [("", values, errors, BLUE)], max(values), "{:.0f}")
    ax.set_title(f"Tokens sent per question ({budget}-token budget)", loc="left", fontsize=11)
    save(figure, "tokens.png")

    figure, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    bars(ax, labels, [
        ("Before cleanup", *column(phases["before"], "context_recall"), BLUE),
        ("After cleanup", *column(phases["after"], "context_recall"), ORANGE),
    ], 1.0, "{:.2f}")
    ax.set_title(f"Needed facts sent, before and after cleanup ({budget} tokens)",
                 loc="left", fontsize=11)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    save(figure, "cleanup.png")


def security_chart(report: dict) -> None:
    checks = report["checks"]
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    bars(ax, list(checks), [
        ("Precision (flags that were right)", [c["precision"] for c in checks.values()], None, BLUE),
        ("Recall (real cases caught)", [c["recall"] for c in checks.values()], None, ORANGE),
    ], 1.0, "{:.2f}")
    ax.set_title("Security checks on the hand-written test set", loc="left", fontsize=11)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    save(figure, "security.png")


def main() -> None:
    retrieval_charts(json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8")))
    security_chart(json.loads((RESULTS / "security.json").read_text(encoding="utf-8")))
    print(f"wrote charts to {CHARTS}")


if __name__ == "__main__":
    main()
