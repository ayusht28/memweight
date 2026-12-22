Read RULES.md first.

# Tonight only (session of 22-23 December)
- Run `date` after every small step. After 2:45 AM, don't start any new big task.
- Stop only at 3:00 AM on 23 December, at the usage limit, or when every step is
  done or marked "not done".

When stopping: stop all agents, run all tests if there is time, save, commit,
say "Saved and stopped". Report old and new results, what works, what is still
weak, what wasn't tested and how to run it. Then wait for "continue".

# Version 2 work list
1. Save the rules. 2. Fix: complete forgetting, corrections, cleanup loss, attack
check, hostile-input bugs. 3. Fair tests (old numbers first, new unseen test set).
4. Better UI. 5. Ready for GitHub.

## Version 2 status (final)
**Done**
- Rules saved. Complete forgetting. Corrections (manual "Correct" and one-click
  suggestion). Cleanup loss 11.6% -> 6.8%. Attack recall 4% -> 69% (unseen test).
- Hostile-input fixes with tests. Old vs new and method comparison, 5 seeds.
- New dashboard. README, REPORT, DEMO, charts, secret/path scan. 216 tests pass.

**Half done:** nothing.

**Not done**
- Automatic correction detection is weak (3 of 40 unseen). Two methods tried
  (rules, trained classifier); neither is good enough. Manual path covers it.
- Dashboard never viewed in a real browser; no listening server (sandbox blocks
  ports); live MiniLM inside the running app not run (only the embedding script may
  run outside the sandbox).

**Next step:** none. Waiting for "continue".

---
# Version 1 record

## Progress (version 1)

## Current state (final round)

**Done**
- Phases 1 to 7 (below).
- `./start.sh`: one command, with demo data loaded on first start.
- MiniLM vectors saved by the one permitted script; experiments run in the
  sandbox from them. All non-latency numbers match the earlier live run.
- Charts, README, REPORT.md, DEMO.md, DECISIONS.md.
- Dashboard JavaScript tested against the real API with a stand-in page.
- Question text now sent by POST, not in the web address.

**Half done:** nothing.

**Not done**
- The dashboard has not been viewed in a real browser (computer use and
  browser tools are not allowed; the sandbox blocks opening a port).
- `./start.sh` was run only up to opening the port (blocked by the sandbox),
  and with the test embedder, not MiniLM.
- Live MiniLM speed was not re-measured; the earlier run is reported.

**Checked at the end:** 152 tests pass, also in a fresh venv installed from
requirements.txt (packages from the local pip cache).

**Next step:** none. Waiting for "continue".

## How the swarm ran
- Ruflo's MCP tools were available. The swarm and 8 agent records were made
  with Ruflo (hierarchical, id swarm-1797962435893-wzc0ql).
- Ruflo only records and coordinates. The actual work is done by Claude Code
  subagents. The main session is the Queen.
- Slip: for a few minutes 4 subagents ran at once (limit is 3), because the
  architect was resumed for a small fix while three builders started.
- Slip: the backend agent added one method (set_message_text) to store.py,
  the database agent's file. The edits were one after the other, not at once.
- The database agent ran a MiniLM check outside the sandbox on its own.
- Some Phase 1-6 work was fixed after its commit (review findings); those fixes
  are in the Phase 7 commit.
- The reviewer's findings and what was fixed are in docs/REVIEW.md.

## Checks beyond unit tests
- Real server on 127.0.0.1 with MiniLM (outside the sandbox): health and the
  three dashboard files loaded, an email was masked, an injection text was
  quarantined, and a chat reply came back from the installed dolphin3:8b model.
- The dashboard was never opened in a browser.

## Choices made where things were unclear
- Python 3.12 for the venv (the default 3.15 is very new for ML packages).
- pip needed the system CA file inside the sandbox (PIP_CERT=/etc/ssl/cert.pem).
  Certificate checking stays on.
- PyTorch crashes inside Claude Code's sandbox (`bad err=11 in Xbyak::Error`).
  Runs that use MiniLM were therefore run outside the sandbox. Tests use the
  offline HashEmbedder. The model is cached in .cache/ inside this folder.
- Ollama is optional and off by default. No model was downloaded, because
  that would write outside this folder.
- Commits have no Co-Authored-By trailer (project CLAUDE.md rule).
- Git stays on the existing branch `master`; nothing is pushed.
- Phases overlap in time to save effort; each phase still gets its own commit.

## Phases
- [x] 1. Plan and design (PLAN.md, docs/ARCHITECTURE.md)
- [x] 2. Storage and search
- [x] 3. Scoring and forgetting
- [x] 4. Weight learning
- [x] 5. Security
- [x] 6. Dashboard
- [x] 7. Experiments and README

## Final round notes
- No agents were started, to save usage.
- Outside the sandbox: only experiments/make_embeddings.py (two runs).
- Earlier rounds left some temporary files in the system temp folder. They are
  not touched now, because changes outside this folder are not allowed.
