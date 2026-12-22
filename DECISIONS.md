# Decisions

Each entry: what was decided, and why.

## Earlier work (phases 1-7)
- SQLite plus brute-force search in numpy. Small data, fewer moving parts.
- Personal data is masked before saving. Raw values never reach the database.
- Suspicious text is quarantined, not deleted, so a person can check it.
- Forgetting ignores the question asked. A fact must not be deleted only
  because it is off topic right now.
- Security rules are not tuned against the held-out test cases. Tuning on them
  would make the measured scores meaningless.

## Final round (from 22 Dec, 23:56)
- No extra agents. The work left is small and agents cost usage.
- Only `experiments/make_embeddings.py` runs outside the sandbox. It reads a
  list of texts and writes their vectors, and imports no project code. The
  list is built inside the sandbox first.
- Experiments use those saved MiniLM vectors. Speed with live MiniLM cannot be
  re-measured inside the sandbox, so the earlier real run is kept and labelled.
- The raw chat log is still not touched by cleanup. The "last N" and "full
  history" baselines need it. The dashboard Delete button does blank it.
- Question text moves from the web address (GET) to the request body (POST),
  so typed personal data does not stay in browser history.
- `./start.sh` is the one command. It loads dummy data into its own database
  (`data/demo.db`) when that is empty.
- pytest temporary files go to `.cache/` so tests stay inside this folder.
- Never ask the user anything. Anything that would need permission is done
  another allowed way or marked "not done".
- Temporary files and caches go in `.cache/` inside the project. Any agent
  started from here gets the same two rules.

## Choices with options (one line each)
- Check the dashboard: browser (not allowed here) / read the code only / run the real app.js in Node with a minimal fake page against the real API. Picked Node: it tests behaviour, not looks.
- Charts: matplotlib / hand-written SVG / tables only. Picked matplotlib: well known, little code, readable PNG files.
- Demo data: pre-built database file / load on first start / manual script. Picked load on first start: nothing binary in Git and dates stay fresh.
- Speed numbers: time the permitted embedding script / report selection time only / selection time plus the labelled earlier live run. Picked the last: honest and keeps that script to embeddings only.
- App default weights: keep .55/.15/.20/.10 / switch to learned values / learn at start-up. Picked keep: the experiments report these as "default"; DEMO.md shows how to load learned weights.

## Version 2 (23 Dec)
- Complete forgetting: stop keeping a chat log / re-check the log at send time / scrub the log when a fact is forgotten. Picked scrubbing: the baselines keep working and the text is really gone from disk.
- A forgotten fact's sentence, any sentence using a word only that fact used, its older versions and exact copies are all removed. Some harmless history may go too.
- Model replies are no longer stored: they can rephrase a fact, so they cannot be scrubbed reliably.
- Corrections: similarity threshold only (cannot tell "allergic to nuts" from "allergic to eggs") / local LLM (off by default) / rules: same sentence, same single-value slot, or a change word plus closeness. Picked the rules. Closeness = cosine + 0.5 x word overlap, threshold 0.70, chosen on updates_train.py (25 of 32 corrections found, 1 of 35 true pairs wrongly replaced).
- A replaced fact stays as inactive history, can be restored, and cleanup drops it after 90 days.
- Cleanup loss: lower the delete threshold (keeps junk too) / better importance estimate / no cleanup (0% loss, saves nothing). Picked the estimate: first-person lasting statements count more, passing remarks and requests less. On training data needed facts deleted fell from 10.2% to 2.5% while other turns deleted rose from 17.9% to 19.8%.
- Shortening now only removes filler words. Dropping sentences lost facts, and left them in the chat log.
- Attack check: more regex only / local LLM judge / small classifier on MiniLM sentence vectors plus the rules. Picked the classifier: handles rewording, tiny, trained only on security_train.py with a 3% false-alarm cap under cross-validation.
- Hostile input: the API now rejects unknown fields and converted types (before, `{"dry_run": "no"}` really deleted), blank-looking text and bodies over 64 KB.
- A real server could not be opened (the sandbox blocks ports), so the real app is driven in-process.
- Round 1 on the unseen set: corrections 0 of 28, attack recall 0.81, false alarms 0.057 (results/v2/round1). Options: accept it / tune against that set (no longer a fair test) / write more training data only and measure again on a second unseen set. Picked the third.
- Dashboard: a framework / server-built pages / plain HTML, CSS and JavaScript. Kept plain: no build step, no outside files.
- Because automatic detection can miss, every memory has a "Correct" button that always replaces it.
- Round 2 training: 301 + 300 correction pairs, 251 attacks and 458 harmless lines from a second agent (train_extra.py).
- Corrections that have no change word: more rules / trained pair classifier on top of the rules. On the new training pairs the rules alone found 12%; picked the classifier. It only looks at the closest fact, and unrelated pairs are in training. Threshold allows 0.5% wrong on training pairs, because hiding a true fact is worse than keeping an old one (training chats: 82% of old values replaced, 1.6% of needed facts wrongly replaced).
- Attack classifier now capped at 2% false alarms in cross-validation (was 3%), and training-chat lines were added as harmless examples.
- Third agent (reviewer) ran past its time limit without reporting; stopped it and did the edge-case review directly.
- Ruflo swarm tools were not used: they only record coordination and write outside the needed files.
- CLAUDE.md is left untracked and listed in .gitignore. Commits carry no Co-Authored-By trailer (project rule).
- Git history holds the author's commit email. Rewriting history is destructive, so it is left for the user to decide.
