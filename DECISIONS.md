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
