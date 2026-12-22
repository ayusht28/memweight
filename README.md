# MemWeight

A small memory for chatbots. Instead of sending the whole conversation every
time, it keeps short facts about you and sends only a few useful ones with each
question.

It is a student research prototype: Python, SQLite, a web dashboard and an
optional local chatbot model. **All test data is made up.** It was built with the
help of AI agents (Claude Code), which wrote the code, the test data and these
documents.

## Features

- Picks facts by relevance, recency, importance and use, within a token limit.
- Compares that with "similarity only", "last N messages" and "full history",
  and says in plain words why each fact was chosen.
- **Forgetting is complete:** the fact, its older versions, its embedding and
  the sentences in the chat log that mention it are all erased.
- **Corrections:** a replaced fact is kept as inactive history and never sent.
  Detection is weak (see below), so every fact has a "Correct" button and new
  facts offer one-click "Replaces this".
- Hides personal data (email, phone, card, ID number, IP address, passwords)
  before saving.
- Holds back text that tries to give the chatbot orders.
- Dashboard with light and dark mode, phone layout, example buttons and keyboard
  support. No files are loaded from other websites.

## Setup

You need Python 3.12. In the project folder:

```bash
./start.sh            # or ./start.sh --reset for fresh demo data
```

Then open http://127.0.0.1:8000. The first run installs packages into `.venv/`
and downloads the MiniLM text model into `.cache/`, so it needs the internet
once. [DEMO.md](DEMO.md) is a five-minute tour.

`./start.sh` uses `data/demo-v2.db`. For your own empty memory run
`.venv/bin/python -m memweight.api` (stored in `data/memweight.db`).

| variable | meaning | default |
|---|---|---|
| `MEMWEIGHT_DB` | database for `python -m memweight.api` | `data/memweight.db` |
| `MEMWEIGHT_EMBEDDER` | `minilm`, or `hash` (no model, much cruder, no trained checks) | `minilm` |
| `MEMWEIGHT_HOST`, `MEMWEIGHT_PORT` | where the dashboard listens | `127.0.0.1`, `8000` |
| `MEMWEIGHT_OLLAMA_MODEL` | a local Ollama model for replies; empty means none | empty |

There is no login. Keep it on your own computer.

## Results

"Unseen" test data was written by a separate AI agent that never saw the code or
the training data, and was run once after the code was frozen. Version 1 and
version 2 ran on the same data.

![Version 1 against version 2](docs/charts/versions.png)

| on the unseen test | version 1 | version 2 |
|---|---|---|
| attacks caught (recall) | 4% | 69% |
| attack flags that were right (precision) | 100% | 95% |
| false alarms on harmless text | 0 of 216 | 3 of 216 |
| needed facts lost by cleanup | 11.6% | 6.8% |
| needed facts sent after cleanup, 60 tokens | 75% | 80% |
| corrections applied automatically | 0 of 40 | 3 of 40 |
| true facts wrongly replaced | 0 of 40 | 1 of 40 |

Refitting the attack classifier on 5 random 80% samples of its training text gave
recall 0.667 +/- 0.011 and precision 0.940 +/- 0.007.

### Methods compared

Unseen test, 5 random seeds, 60-token limit, before cleanup. Full history has no
limit.

| method | needed fact ranked first | needed facts sent | tokens |
|---|---|---|---|
| MemWeight, learned weights | 0.539 +/- 0.033 | 0.845 +/- 0.021 | 55 |
| Similarity only | 0.461 +/- 0.027 | 0.839 +/- 0.015 | 55 |
| MemWeight, default weights | 0.434 +/- 0.035 | 0.818 +/- 0.027 | 56 |
| MemWeight, equal weights | 0.241 +/- 0.033 | 0.664 +/- 0.027 | 55 |
| Last N messages | 0.023 +/- 0.011 | 0.082 +/- 0.019 | 54 |
| Full history | 0.023 +/- 0.011 | 1.000 | 621 |

![Methods](docs/charts/methods.png)

**Read this honestly:** the simple method, *similarity only*, sends the needed
facts about as often as MemWeight. Learned weights rank the right fact first
more often on this set, but on the first unseen set they did not (0.593 against
0.616). The extra signals have not been shown to matter. Choosing facts at all
saves about 90% of the text compared with full history, and misses some facts.

All tables, including 120 tokens and the older test sets:
[experiments/results/v2/compare.md](experiments/results/v2/compare.md).
Version 1's own results are in `experiments/results/v1/`.

## Limits

- **Automatic correction detection mostly fails** on wording it has not seen
  (3 of 40). On the unseen chats, the outdated fact was either replaced or
  offered as a one-click suggestion 47% of the time. Otherwise use "Correct".
- About 3 in 10 unseen attacks get through. The attack check is a filter, not a
  guarantee. It understands little except English.
- Forgetting removes sentences that share a distinctive word with the forgotten
  fact, so some harmless chat history can go too. A paraphrase saved as its own
  memory ("peanuts make me ill") stays until you forget it as well. Copies you
  made elsewhere, or disk blocks of deleted temporary files, are not covered.
- Model replies are shown but never stored.
- Cleanup still loses some needed facts.
- Personal data checks miss spelled-out forms ("name at example dot com") and do
  not detect names or addresses. Do not type real secrets.
- Token counts are approximate (words and punctuation).
- All data is made up, English, short, and written by AI. Recency and use counts
  are random in it, so their value could not be tested.
- The page has **not** been viewed in a real browser and `./start.sh` has not
  been run through to a listening server during development (the sandbox blocks
  ports). The page's JavaScript is tested against the real API with a stand-in.
- Reply quality was not measured.

## How it works

1. **Save.** Text is checked for attacks and personal data. From chat, only
   sentences that look like facts about you become memories.
2. **Correct.** The same sentence, a new value for "my X is", a change word plus
   a close match, or a small trained classifier can mark an older fact replaced.
3. **Choose.** `score = w1*relevance + w2*recency + w3*importance + w4*frequency`
   (defaults .55 .15 .20 .10). Best facts are added up to the limit.
4. **Forget.** Cleanup ignores the question. It deletes old, unimportant, unused
   facts, drops replaced history after 90 days, and trims filler words.

The two classifiers are logistic regressions on MiniLM vectors, saved as
`memweight/poison_model.json` and `pair_model.json`.

## Tests and experiments

```bash
.venv/bin/python -m pytest -q                       # no model needed
.venv/bin/python -m experiments.run_compare --collect   # list dummy texts
.venv/bin/python experiments/make_embeddings.py         # MiniLM vectors
.venv/bin/python -m experiments.train_poison            # retrain attack check
.venv/bin/python -m experiments.train_pairs             # retrain correction check
.venv/bin/python -m experiments.run_compare             # old against new
.venv/bin/python -m experiments.measure_suggestions
.venv/bin/python -m experiments.make_charts
```

`run_compare` reads version 1 from Git. Once: `mkdir -p .cache/v1 && git archive
ff9dc23 memweight | tar -x -C .cache/v1`.

To fit the four weights from the training chats:
`python -m experiments.make_training_file`, then
`python -m memweight.learning data/train.jsonl`.

More: [REPORT.md](REPORT.md), [DECISIONS.md](DECISIONS.md),
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/REVIEW.md](docs/REVIEW.md).
