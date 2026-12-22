# MemWeight review (version 2)

216 tests pass. Checked by tests, probe scripts and saved MiniLM vectors. Not checked: a
real browser, a listening server, live MiniLM inside the running app, a model reply.

## Open problems

| sev | where | problem |
|---|---|---|
| High | `corrections.py` | Automatic correction detection found 3 of 40 on unseen pairs. Relies on the user ("Correct", "Replaces this"). |
| High | `security.py`, `poison_model.py` | 31% of unseen attacks get through. |
| Medium | `forgetting.py` | Cleanup still deletes 6.8% of needed facts on the unseen test. |
| Medium | `service.py` | A paraphrase saved as its own memory survives "Forget". A chat sentence that only repeats words shared with other memories can survive too. |
| Low | `service.py` | Forgetting can remove harmless chat sentences that share a distinctive word. |
| Low | `security.py` | Personal data: about 1 in 6 flags are wrong on the unseen set; spelled-out forms can be missed. |
| Low | `api.py` | No login. Safe only on 127.0.0.1. |
| Low | `scoring.py` | Default weights rank worse than learned ones; recency and frequency are unproven. |

## Fixed in version 2

- Forgotten facts came back from the chat log and model replies.
- Old values of corrected facts were sent.
- `{"dry_run": "no"}` ran a real cleanup; unknown fields were ignored.
- Blank-looking text was saved; no request size limit.
- "password is written on the fridge" was masked as a password.
- "Correct" on a held-back item followed by "Restore" would have released it.
- Tests failed in a fresh clone (missing `.cache/`).
- Shortening could drop facts.
