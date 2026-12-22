# How the dummy data was made

`generate(seed)` (generate.py) builds 8 train and 8 test scenarios per seed. All text is
hand-written and invented. Train uses data_train.py (cooking, garden, cycling, office);
test uses data_test.py (music, travel, sailing, study). No sentence, topic set or persona
is shared, so weights learned on train are tested on unseen wording.

Each scenario has 58 turns: 14 facts (8 of them asked about), 3 facts that are later
corrected (old and new turn; the question wants the new one), 8 similar distractor
sentences and 30 chit-chat lines. Questions are written to paraphrase the fact.

Every turn, gold or not, gets its age from the same uniform 0 to 180 days and its access
count from the same distribution (integer part of an exponential with mean 2). Importance
is null, so the system's own keyword estimate is used. The generator does not import the
scoring or forgetting code.

The one intended difference: a correction is always newer than the fact it replaces.

## Limits

- Because age and access count do not depend on whether a fact is asked about, recency and
  frequency carry almost no information here (recency only separates corrections). Real
  users probably ask more about recent and often-used facts. This data therefore cannot
  show whether those two features help, and it is unfavourable to last-N.
- Access time equals creation time; no access history is simulated.
- Templates are few (20 facts and 6 corrections per split), English only, one sentence per
  turn, one gold turn per question, and only user turns. Real chat is longer and messier.
- Both banks were written by the same author (an AI agent that had read the architecture,
  including the importance keywords). Some facts contain words such as "remember",
  "allergic" or "prefer" and many do not, but the wording is not a sample of real chat.
- Scenarios are short (about 58 turns), so results say nothing about large memories.
- Test scenarios within a seed reuse the same templates with different slot values and
  ages, so the seeds are not independent samples of language; the standard deviation
  understates the uncertainty.

The security set (security_cases.py) is separate, small and hand-written; its figures are
indicative only.

## Added in version 2

- `updates_train.py`, `security_train.py`: training text written by the main AI agent.
- `train_extra.py`: more training text from a second agent.
- `data_unseen.py`, `security_unseen.py`: first unseen set, from a third agent that read
  no project file. Training text was added after its scores were seen, so it is not clean.
- `data_unseen2.py`, `security_unseen2.py`: second unseen set from the same agent, run
  once after the code was frozen. Same generator and limits as above (random ages and use
  counts). Both unseen banks have KEEP_BOTH pairs for measuring wrong replacements.
- The developer had read `data_test.py` and `security_cases.py` before version 2, so
  results on them are not a fair test.
