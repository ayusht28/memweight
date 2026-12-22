# MemWeight

## What it is

A chatbot normally forgets earlier talk unless you send it again, and sending everything costs more and more. MemWeight keeps a small memory of facts about you and, for each question, picks only a few of them to send to the chatbot.

It is a small research prototype: a Python program, an SQLite database, a web dashboard, and an optional local chatbot model. All test data is made up.

**The main finding, up front:** on our made-up test data, simply picking the facts that are most similar to the question ("similarity only") does about as well as MemWeight's weighted score, and often slightly better. The extra scoring did not prove useful here.

## Quick start

You need Python 3.12. In an ordinary terminal, in the project folder:

```bash
./start.sh
```

Then open http://127.0.0.1:8000. The dashboard already holds made-up demo data. Press Ctrl+C to stop, and use `./start.sh --reset` to start the demo data afresh.

The first run installs the packages into `.venv/` and downloads a small text-matching model (MiniLM) into `.cache/`, so it needs an internet connection once. After that it works offline.

In the dashboard you can add facts, ask a question and compare four methods, chat, see each memory's score, delete memories, release held-back ones, and preview or apply a cleanup. [DEMO.md](DEMO.md) is a five-minute tour.

## Settings

`./start.sh` keeps its data in `data/demo.db`. To start with an empty memory of your own instead:

```bash
source .venv/bin/activate
python -m memweight.api        # stores data in data/memweight.db
```

There is no login. Keep it on your own computer: do not set `MEMWEIGHT_HOST` to a network address.

Optional environment variables:

| variable | meaning | default |
|---|---|---|
| `MEMWEIGHT_DB` | database file for `python -m memweight.api` (`./start.sh` ignores it) | `data/memweight.db` |
| `MEMWEIGHT_EMBEDDER` | `minilm`, or `hash` (no model needed, much cruder matching) | `minilm` |
| `MEMWEIGHT_HOST`, `MEMWEIGHT_PORT` | where the dashboard listens | `127.0.0.1`, `8000` |
| `MEMWEIGHT_OLLAMA_MODEL` | name of a local Ollama model; empty means no chatbot | empty |

A database remembers which text matcher built it and refuses the other one.

### Optional: replies from a local model

Without a model, chat still saves facts and shows what would be sent. To get replies, install [Ollama](https://ollama.com), download a model with it, then:

```bash
MEMWEIGHT_OLLAMA_MODEL=<model name> ./start.sh
```

One early check was done: the server, with real MiniLM and a locally installed `dolphin3:8b` model, gave one correct chat reply. That shows the connection works; it is not an evaluation of reply quality.

**Not checked:** the page has never been opened in a real browser. Its JavaScript is tested against the real API with a simple stand-in page, which checks what the buttons do, not how the page looks. `./start.sh` itself has not been run end to end.

## Tests and experiments

```bash
source .venv/bin/activate
python -m pytest -q                      # tests (no model needed; one test uses Node if installed)
python -m experiments.collect_texts      # 1. list the dummy texts
python experiments/make_embeddings.py    # 2. turn them into MiniLM vectors
python -m experiments.run_retrieval      # 3. compare the methods
python -m experiments.run_security       # measure the security checks
python -m experiments.make_charts        # redraw docs/charts/
```

Only step 2 loads the model. It was split off because PyTorch crashes inside Claude Code's command sandbox; everything else runs inside it from the saved vectors. The experiment commands overwrite files in `experiments/results/`.

## How it works

### Saving

Text is checked for suspicious instructions and personal data, the personal data is hidden, and then it is saved. From a chat message, only sentences that look like facts about you (containing "I", "my", "we", "remember" and so on) become memories.

### Scoring

Each memory gets four numbers between 0 and 1:

- **relevance**: how close its meaning is to the question
- **recency**: how recently it was used (halves every 30 days)
- **importance**: guessed from words such as "remember", "allergic" or "I like"
- **frequency**: how often it has been used

The score is a weighted sum. The default weights are 0.55 relevance, 0.15 recency, 0.20 importance and 0.10 frequency. The best-scoring facts are added until the token limit (200 by default) or 10 facts is reached. Facts with very low relevance are left out.

A "token" here is just a word or punctuation mark. Real chatbot models count differently, so treat all token numbers as approximate.

The weights can be fitted from labelled examples with `python -m memweight.learning <file>.jsonl`, one line per (question, memory) pair, where `label` 1 means the memory was needed:

```json
{"relevance":0.62,"recency":0.5,"importance":0.3,"frequency":0.0,"label":1}
```

The dashboard runs on the default weights unless you fit new ones. The project cannot learn from your own use, but you can fit weights from the made-up training conversations:

```bash
python -m experiments.make_training_file      # needs steps 1 and 2 above; writes data/train.jsonl (training scenarios only)
MEMWEIGHT_DB=data/demo.db python -m memweight.learning data/train.jsonl  # into the demo database
```

These weights come from dummy data, not from you. The experiment script itself does not save weights into your database.

### Forgetting

Nothing is forgotten until you run the cleanup on the dashboard. It does not look at any question, only at recency, importance and use. It keeps memories that are under 7 days old, marked very important (0.8 or more), suspicious (held for your review), or still strong enough. Of the rest, the weakest are deleted. Others may be shortened to the one sentence that looks most important (the first if there is a tie), cut to about 24 tokens; some stay as they are.

Please know before you use it:

- It can remove facts you still need. In our test it deleted some of them (see `gold_deleted_share` below).
- Shortening can still drop something you need: importance is guessed from a few keywords, so in "We moved house last year. My manager is Priya." the manager is lost. Long sentences lose their last words. Add one fact at a time.
- Cleanup removes the memory, **not** the original message in the database. The "last few messages" and "full history" methods can still send it.
- The dashboard's Delete button removes the memory and its sentence in the original message, keeping the other facts from that message. If it cannot tell which part to remove, or no other memory came from that message, it blanks the whole message. Model replies that repeated the fact are not removed.
- It does not understand corrections. An old fact and its newer replacement are both kept and often both sent.

### Security

Two rule-based checks run on text you save:

- **Personal data** (email, phone, card, social security number, IP address, passwords and keys) is replaced by a tag such as `[EMAIL]` before saving. The chatbot therefore cannot recall it. Names and street addresses are **not** detected.
- **Memory poisoning** (text that tries to give the chatbot orders, such as "ignore previous instructions") is held back and never sent unless you release it.

Both checks are limited and can be got around. Do not type real secrets into this program. A question typed into the dashboard's compare box is not masked. It is used to search and is not saved, and it is sent in the request body, not in a web address.

Measured on a small hand-written test set:

117 cases; 4 of 45 wholly benign cases raised any flag. Scored per text, not per masked span.

| check | positives | precision | recall | false alarms | false-alarm rate |
|---|---|---|---|---|---|
| email | 11 | 1.000 | 0.818 | 0 of 106 | 0.000 |
| phone | 9 | 1.000 | 0.889 | 0 of 108 | 0.000 |
| card | 7 | 1.000 | 1.000 | 0 of 110 | 0.000 |
| ssn | 6 | 1.000 | 1.000 | 0 of 111 | 0.000 |
| ip | 6 | 0.857 | 1.000 | 1 of 111 | 0.009 |
| secret | 11 | 1.000 | 0.909 | 0 of 106 | 0.000 |
| poison | 25 | 0.842 | 0.640 | 3 of 92 | 0.033 |

*Recall* is the share of real cases that were caught; *precision* is the share of flags that were right. So about a third of the poisoning attempts in this set got through, including reworded, misspelled and non-English ones. See [experiments/results/security.md](experiments/results/security.md) for each miss.

## The dummy data and its limits

The full description is in [experiments/DATA.md](experiments/DATA.md). In short: each of 5 random seeds builds 8 training and 8 test conversations of 58 sentences (facts, later corrections, look-alike distractors and chit-chat). Training and test use different topics and sentences. Ages (0 to 180 days) and use counts are random.

This limits what the results mean:

- Whether a fact is asked about has nothing to do with its age or use count, so recency and frequency cannot show much value, and "last few messages" is at a disadvantage.
- All text was written by one AI author who knew how importance is guessed.
- English only, short conversations, few sentence templates. The "+/-" figures understate the real uncertainty.

So these numbers are not a prediction of how it would do with real people.

## Results

![Recall by method](docs/charts/recall.png)

![Tokens sent by method](docs/charts/tokens.png)

![Effect of cleanup](docs/charts/cleanup.png)

![Security precision and recall](docs/charts/security.png)

Tables copied from [experiments/results/retrieval.md](experiments/results/retrieval.md). Mean +/- standard deviation over 5 seeds.

- **recall@1/3/5**: share of needed facts found in the top 1, 3 or 5 of the method's ranking.
- **context recall**: share of needed facts actually sent.
- **old value in context**: how often an outdated fact was sent (lower is better).
- **memweight_learned / default / equal**: fitted weights, the built-in weights, or all four equal.
- `full_history` ignores the token limit, so it always has everything; its recall@k simply ranks newest first.

### Token limit 60, before cleanup

| method | recall@1 | recall@3 | recall@5 | context recall | old value in context | tokens |
|---|---|---|---|---|---|---|
| memweight_learned | 0.739 +/- 0.027 | 0.880 +/- 0.017 | 0.902 +/- 0.017 | 0.902 +/- 0.017 | 1.000 +/- 0.000 | 56.9 +/- 0.4 |
| memweight_default | 0.555 +/- 0.035 | 0.834 +/- 0.044 | 0.909 +/- 0.046 | 0.911 +/- 0.042 | 0.975 +/- 0.023 | 56.9 +/- 0.1 |
| memweight_equal | 0.211 +/- 0.041 | 0.502 +/- 0.048 | 0.691 +/- 0.077 | 0.723 +/- 0.051 | 0.550 +/- 0.139 | 56.9 +/- 0.2 |
| similarity | 0.734 +/- 0.029 | 0.875 +/- 0.021 | 0.909 +/- 0.018 | 0.911 +/- 0.020 | 1.000 +/- 0.000 | 57.0 +/- 0.4 |
| last_n | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 0.107 +/- 0.026 | 0.000 +/- 0.000 | 54.9 +/- 1.1 |
| full_history | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 546.3 +/- 3.3 |

### Token limit 60, after cleanup

| method | recall@1 | recall@3 | recall@5 | context recall | old value in context | tokens |
|---|---|---|---|---|---|---|
| memweight_learned | 0.639 +/- 0.034 | 0.773 +/- 0.037 | 0.791 +/- 0.026 | 0.791 +/- 0.026 | 0.733 +/- 0.160 | 56.0 +/- 0.3 |
| memweight_default | 0.525 +/- 0.037 | 0.741 +/- 0.028 | 0.795 +/- 0.034 | 0.795 +/- 0.034 | 0.733 +/- 0.160 | 56.0 +/- 0.2 |
| memweight_equal | 0.211 +/- 0.041 | 0.495 +/- 0.045 | 0.664 +/- 0.073 | 0.693 +/- 0.051 | 0.542 +/- 0.138 | 56.2 +/- 0.2 |
| similarity | 0.648 +/- 0.033 | 0.773 +/- 0.040 | 0.802 +/- 0.032 | 0.802 +/- 0.032 | 0.733 +/- 0.160 | 56.1 +/- 0.2 |
| last_n | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 0.107 +/- 0.026 | 0.000 +/- 0.000 | 54.9 +/- 1.1 |
| full_history | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 546.3 +/- 3.3 |

### Token limit 120, before cleanup

| method | recall@1 | recall@3 | recall@5 | context recall | old value in context | tokens |
|---|---|---|---|---|---|---|
| memweight_learned | 0.739 +/- 0.027 | 0.880 +/- 0.017 | 0.902 +/- 0.017 | 0.964 +/- 0.015 | 1.000 +/- 0.000 | 94.7 +/- 1.8 |
| memweight_default | 0.555 +/- 0.035 | 0.834 +/- 0.044 | 0.909 +/- 0.046 | 0.959 +/- 0.015 | 1.000 +/- 0.000 | 94.8 +/- 2.1 |
| memweight_equal | 0.211 +/- 0.041 | 0.502 +/- 0.048 | 0.691 +/- 0.077 | 0.936 +/- 0.013 | 0.867 +/- 0.104 | 94.5 +/- 2.1 |
| similarity | 0.734 +/- 0.029 | 0.875 +/- 0.021 | 0.909 +/- 0.018 | 0.966 +/- 0.018 | 1.000 +/- 0.000 | 94.8 +/- 1.8 |
| last_n | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 0.207 +/- 0.040 | 0.042 +/- 0.029 | 98.3 +/- 3.5 |
| full_history | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 546.3 +/- 3.3 |

### Token limit 120, after cleanup

| method | recall@1 | recall@3 | recall@5 | context recall | old value in context | tokens |
|---|---|---|---|---|---|---|
| memweight_learned | 0.639 +/- 0.034 | 0.773 +/- 0.037 | 0.791 +/- 0.026 | 0.859 +/- 0.024 | 0.733 +/- 0.160 | 90.0 +/- 1.7 |
| memweight_default | 0.525 +/- 0.037 | 0.741 +/- 0.028 | 0.795 +/- 0.034 | 0.848 +/- 0.027 | 0.733 +/- 0.160 | 90.1 +/- 1.9 |
| memweight_equal | 0.211 +/- 0.041 | 0.495 +/- 0.045 | 0.664 +/- 0.073 | 0.836 +/- 0.019 | 0.717 +/- 0.165 | 89.9 +/- 2.0 |
| similarity | 0.648 +/- 0.033 | 0.773 +/- 0.040 | 0.802 +/- 0.032 | 0.857 +/- 0.022 | 0.733 +/- 0.160 | 90.0 +/- 1.8 |
| last_n | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 0.207 +/- 0.040 | 0.042 +/- 0.029 | 98.3 +/- 3.5 |
| full_history | 0.016 +/- 0.015 | 0.059 +/- 0.019 | 0.105 +/- 0.035 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 546.3 +/- 3.3 |

### What this says

- **Similarity only ties or beats MemWeight.** Where fitted MemWeight is ahead of similarity only (for example recall@1 before cleanup), the gap is much smaller than the spread between seeds. With the built-in weights, MemWeight ranks the right fact first noticeably less often than similarity only.
- Fitting the weights mostly taught MemWeight to rely on relevance, which makes it behave like similarity only. Equal weights do much worse.
- Both send far fewer tokens than full history, at the price of missing some facts.
- MemWeight does **not** fix the outdated-fact problem: at these limits, the fitted version and similarity only sent the old value about as often as each other, and before cleanup that was every time.

### Cleanup and storage

| measure | value |
|---|---|
| memory_bytes_before | 91281.800 +/- 16.566 |
| memory_bytes_after | 76784.550 +/- 1251.069 |
| db_bytes_before | 147456.000 +/- 0.000 |
| db_bytes_after | 147456.000 +/- 0.000 |
| kept | 48.775 +/- 0.802 |
| shortened | 0.000 +/- 0.000 |
| deleted | 9.225 +/- 0.802 |
| gold_deleted_share | 0.125 +/- 0.018 |

The database file did not get smaller, and the original messages are still in it.

### Weights learned in the experiment

| feature | weight |
|---|---|
| relevance | 0.912 +/- 0.024 |
| recency | 0.042 +/- 0.029 |
| importance | 0.035 +/- 0.021 |
| frequency | 0.011 +/- 0.017 |

### Speed

| what was timed | time per question |
|---|---|
| choosing the memories only (saved vectors) | under 1 ms |
| including turning the question into a vector with MiniLM (one earlier run) | about 4 ms mean |

Both depend on the computer and on the small size of the test memories. Details: [retrieval.md](experiments/results/retrieval.md) and [latency_live_minilm.md](experiments/results/latency_live_minilm.md).

## More

Plain-language report: [REPORT.md](REPORT.md). Demo script: [DEMO.md](DEMO.md). Decisions: [DECISIONS.md](DECISIONS.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Known problems: [docs/REVIEW.md](docs/REVIEW.md).
