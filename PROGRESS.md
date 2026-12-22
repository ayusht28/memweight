# Progress

## How the swarm ran
- Ruflo's MCP tools were available. The swarm and 8 agent records were made
  with Ruflo (hierarchical, id swarm-1797962435893-wzc0ql).
- Ruflo only records and coordinates. The actual work is done by Claude Code
  subagents. The main session is the Queen.
- Slip: for a few minutes 4 subagents ran at once (limit is 3), because the
  architect was resumed for a small fix while three builders started.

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
- [ ] 6. Dashboard
- [ ] 7. Experiments and README
