# MemWeight plan

A weighted memory system for AI chatbots. Python 3.12, FastAPI, SQLite,
MiniLM embeddings, a plain HTML dashboard, and optional Ollama.

## Team (Ruflo swarm, hierarchical, 8 agents, at most 3 running at once)

| Agent | Owns (only this agent edits these) |
|---|---|
| queen | PLAN.md, PROGRESS.md, requirements.txt, .gitignore, git |
| architect | docs/ARCHITECTURE.md |
| database | memweight/config.py, memweight/embeddings.py, memweight/store.py |
| backend | memweight/scoring.py, forgetting.py, context.py, learning.py, service.py, api.py, llm.py |
| security | memweight/security.py |
| frontend | memweight/web/ |
| tester | tests/, experiments/ |
| reviewer | README.md, docs/REVIEW.md |

`memweight/__init__.py` is created once by the queen.
Problems found by tester or reviewer go back to the file's owner.

## Phases

1. Plan and design.
2. Storage and search: SQLite tables, embeddings, top-k search.
3. Scoring and forgetting: score = w1*relevance + w2*recency +
   w3*importance + w4*frequency; keep / shorten / delete; token budget.
4. Weight learning: fit w1..w4 on training data only.
5. Security: personal data and memory poisoning detection.
6. Dashboard: memories, scores, tokens saved.
7. Experiments and README: compare MemWeight with full history,
   last N messages and similarity only.

## Experiment rules (added by the user)

- MemWeight, last N and similarity only get the same token budget.
  Full history is the uncapped reference and reports its real token use.
- Run 5 random seeds; report mean and standard deviation.
- Also run MemWeight with equal weights, to see if learning helps.
- Report precision, recall and false alarms for the security checks.
- Dummy data must not be designed around the scoring formula. The README
  explains how it was made and its limits.
- If a simpler method wins, say so plainly.

## Done means

- Each phase has tests that pass, a PROGRESS.md update and a Git commit.
- Measured on held-out test data: recall@k, tokens used, storage size, speed.
- Every reported number comes from a script anyone can run again.

## Safety limits

- Files stay inside this folder, including the venv and model cache.
- Dummy data only. No push. .claude, .mcp.json and notify.json untouched.
