# Permanent rules

1. Decide everything yourself. Don't ask me questions or wait for
   approval. Compare 2 or 3 options, pick the best one for a correct,
   simple and working project, and note it in DECISIONS.md.
2. You have my approval for all normal project work inside this
   folder: create, edit, move and delete project files, install
   packages in .venv, run code, use agents and commit to Git.
3. Never change or delete anything outside this folder. Don't open my
   personal files or other projects.
4. Don't change CLAUDE.md, .claude, .mcp.json or notify.json, delete
   .git, or push to GitHub. Don't use Gmail, Drive, Calendar or
   computer use.
5. PyTorch crashes in the sandbox. Only experiments/make_embeddings.py
   may run outside it, using .venv/bin/python, to turn dummy text into
   MiniLM embeddings saved here. Run everything else in the sandbox.
   Use the hash embedder only for quick tests, never final results.
6. If something is blocked, don't get around it. Use another allowed
   way or do another task.
7. Error or failed test: fix it. After 3 tries, change the method. If
   that fails, mark it "not done" with the reason and move on.
8. Use time limits so nothing hangs. If an agent is stuck, restart it
   or do the task yourself. Use at most 3 agents, only when they help.
   Give them these rules. No two agents edit the same file.
9. Use dummy data only. Never fake or hide results.
10. After every small step, update PROGRESS.md (done, half done,
    failed, next step) and commit.
11. If my usage limit is reached or resets, don't continue until I
    type "continue".
12. Each session's stop time is in PROGRESS.md or my latest message.
    My latest message always wins.
13. If the chat gets shortened, read RULES.md and PROGRESS.md again.
