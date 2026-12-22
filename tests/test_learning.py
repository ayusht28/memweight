"""Phase 4: weight learning."""
from __future__ import annotations

import json

import numpy as np
import pytest

from experiments import make_training_file
from experiments.generate import generate
from memweight import learning
from memweight.learning import TrainingExample, fit_weights, load_examples, save_examples
from memweight.scoring import Features, Weights, load_weights
from memweight.store import Store


def data(signal: int, n: int = 400, seed: int = 0) -> list[TrainingExample]:
    rng = np.random.default_rng(seed)
    rows = rng.random((n, 4))
    return [TrainingExample(Features(*map(float, r)), int(r[signal] > 0.8)) for r in rows]


@pytest.mark.parametrize("signal", range(4))
def test_recovers_informative_feature(signal):
    w = fit_weights(data(signal)).as_array()
    assert int(np.argmax(w)) == signal and w[signal] > 0.7
    assert (w >= 0).all() and w.sum() == pytest.approx(1)


def test_deterministic():
    assert fit_weights(data(0)) == fit_weights(data(0))


def test_only_negative_signal_gives_default():
    examples = [TrainingExample(Features(v, v, v, v), int(v < 0.5)) for v in (0.1, 0.2, 0.8, 0.9)]
    assert fit_weights(examples) == Weights()


@pytest.mark.parametrize("examples", [[], data(0)[:1], [TrainingExample(Features(0, 0, 0, 0), 1)] * 3])
def test_needs_both_classes(examples):
    with pytest.raises(ValueError):
        fit_weights(examples)


def test_round_trip(tmp_path):
    path = str(tmp_path / "t.jsonl")
    save_examples(path, data(0, 10))
    assert load_examples(path) == data(0, 10)


GOOD = dict(relevance=0.5, recency=0.5, importance=0.5, frequency=0.0, label=1)


@pytest.mark.parametrize("change", [
    {"label": 2}, {"label": 0.5}, {"label": True}, {"relevance": 1.5}, {"recency": -0.1},
    {"importance": "0.3"}, {"frequency": float("nan")}, {"relevance": None},
])
def test_bad_values(tmp_path, change):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({**GOOD, **change}) + "\n")
    with pytest.raises(ValueError):
        load_examples(str(path))


@pytest.mark.parametrize("line", ["[1,2]", "not json", json.dumps({"label": 1})])
def test_bad_lines(tmp_path, line):
    path = tmp_path / "t.jsonl"
    path.write_text(line + "\n")
    with pytest.raises(ValueError):
        load_examples(str(path))


def test_cli_saves_weights(tmp_path, monkeypatch, capsys):
    train, db = str(tmp_path / "t.jsonl"), str(tmp_path / "m.db")
    save_examples(train, data(2))
    monkeypatch.setenv("MEMWEIGHT_DB", db)
    learning.main([train])
    printed = json.loads(capsys.readouterr().out)
    assert load_weights(Store(db)).importance == pytest.approx(printed["importance"], abs=1e-4)


def test_make_training_file_uses_train_scenarios_only(tmp_path):
    out = tmp_path / "train.jsonl"
    make_training_file.main(["--embedder", "hash", "--out", str(out)])
    train = [s for s in generate(0) if s["split"] == "train"]
    examples = load_examples(str(out))
    # Replaced facts are not candidates, so there can be slightly fewer than queries x turns.
    most = sum(len(s["queries"]) * len(s["turns"]) for s in train)
    assert 0.9 * most <= len(examples) <= most
    assert sum(e.label for e in examples) == sum(len(q["gold"]) for s in train for q in s["queries"])
    fit_weights(examples)
