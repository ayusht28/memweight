# MemWeight review

Checked by reading the code and by small scripts with the offline `HashEmbedder`. 148 tests pass. The reviewer did not run MiniLM or a live server. The lead reports one smoke check of the server with real MiniLM and `dolphin3:8b` (one correct chat reply, not an evaluation). The dashboard has not been opened in a browser.

## Open: correctness and security

| sev | owner | where | problem |
|---|---|---|---|
| High | backend | `memweight/service.py:174-182` | Cleanup deletes the memory but keeps the message text, so `full_history` and `last_n` can still send it. With no memory id left, the user cannot delete that text from the dashboard. |
| Medium | backend | `memweight/forgetting.py:40-52` | Shortening keeps one sentence, chosen by keyword importance, and can still lose facts: "We moved house last year. My manager is Priya." keeps only the first. Word truncation can cut off a value at the end. |
| Low | backend, frontend | `memweight/api.py:149`, `memweight/web/app.js:180` | The compare question is still in a GET URL, unmasked. It is no longer logged, but can remain in browser history or developer tools. |
| Low | backend | `memweight/api.py:212`, `memweight/config.py:40` | No authentication. A non-loopback `MEMWEIGHT_HOST` exposes everything, and the Host check can be passed by sending `Host: localhost`. |

Fixed since the first review: shortening no longer always keeps the first sentence (the allergy example is now kept); the access log is off; deleting a fact keeps sibling facts' text; `llm.py` escapes `<` and `>` in stored context.

## Experiments

Fair: train and test use separate sentence banks; weights are fitted on train scenarios only; MemWeight, similarity and last-N share the budget, item cap and relevance floor (last-N has no relevance filter by design). No train/test leakage found.

Limits on the claims:

- **No advantage shown.** Fitted MemWeight and similarity only are within seed-to-seed spread everywhere, and similarity is often slightly ahead. The fitted relevance weight is about 0.91. Default weights are clearly worse at recall@1.
- **Recency and frequency cannot help on this data** (they are random with respect to the questions; see DATA.md). No multi-use history is simulated.
- **Outdated facts** (tester/backend): at both budgets the old value is sent every time before forgetting for fitted MemWeight and similarity. The drop after forgetting comes from age-based deletion, not from handling corrections.
- **"Shorten" never ran** (tester): `shortened` is 0.000. Every turn is one short sentence, so the shorten branch is unmeasured.
- **Forgetting costs recall** (backend): `gold_deleted_share` is 0.125 and recall drops after it. `db_bytes` does not change and message text is kept, so "storage saved" covers memory rows only.
- `full_history` recall@k ranks newest first, so it only repeats last-N and should not be read as a quality score.
- Poisoning recall is 0.640 on the security set, with a small hand-written sample. The set's header says it was written without reading the detector; the reviewer cannot verify that.

## Against PLAN.md

- **Weight learning is limited** (backend/tester): `experiments.make_training_file` plus `memweight.learning` now works, but the weights come from dummy data. There is no feedback collection from real use, so by default the app runs the built-in weights, which rank worse than similarity at recall@1.
- **Keep / shorten / delete**: present, but shorten is untested by the experiments and lossy (above).
- Storage, search, token budget, security checks, dashboard and baselines are present. The dashboard was reviewed by reading only.
