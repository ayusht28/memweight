# MemWeight: project report

## The problem

A chatbot does not remember earlier talk by itself. The easy fix is to send the
whole conversation again with every question. That gets longer and more
expensive each time, and old personal details or hostile instructions travel
along with it.

The question for this project: **can we keep a small memory and send only the
useful facts?** And does a score built from four signals choose better than
simply picking the most similar facts?

## The method

1. **Save.** Each fact is checked for personal data and attacks, then stored in
   SQLite with an *embedding*: a list of 384 numbers from the MiniLM model that
   places similar meanings close together.
2. **Score.** For a question, every memory gets
   `score = w1*relevance + w2*recency + w3*importance + w4*frequency`.
3. **Select.** The best memories are added until a token limit is reached.
   A "token" here is a word or punctuation mark.
4. **Forget.** A second score, which ignores the question, decides whether to
   keep, shorten or delete a memory.
5. **Learn.** The four weights are fitted from examples with logistic
   regression: for each question and memory, was this memory needed?

### How it was tested

All data is made up. Each run builds training conversations and separate test
conversations with different topics and sentences. Weights are learned on the
training part only. Everything was repeated with 5 random seeds, and the tables
show the mean and the standard deviation (how much the runs differ).

MemWeight was compared with three other methods: **similarity only**, **last N
messages**, and **full history**. The first two get the same token limit as
MemWeight. Full history has no limit.

## Results

With a 60-token limit, before any cleanup:

| method | needed fact ranked first | needed facts sent | tokens |
|---|---|---|---|
| MemWeight, learned weights | 0.739 ± 0.027 | 0.902 ± 0.017 | 56.9 |
| MemWeight, default weights | 0.555 ± 0.035 | 0.911 ± 0.042 | 56.9 |
| MemWeight, equal weights | 0.211 ± 0.041 | 0.723 ± 0.051 | 56.9 |
| Similarity only | 0.734 ± 0.029 | 0.911 ± 0.020 | 57.0 |
| Last N messages | 0.016 ± 0.015 | 0.107 ± 0.026 | 54.9 |
| Full history | 0.016 ± 0.015 | 1.000 | 546.3 |

![Recall by method](docs/charts/recall.png)

**What this means**

- **The simpler method is as good.** Similarity only matches MemWeight. The
  extra three signals did not help on this data.
- **Learning the weights helps compared with guessing them.** It learned to put
  0.91 of the weight on relevance, which is nearly the same as similarity only.
- **Choosing memories saves a lot of text:** about 57 tokens instead of 546,
  while still sending about 90% of the needed facts.
- **Old facts are a problem.** When a fact had been corrected, the old version
  was also sent, every time, by both learned MemWeight and similarity.
- **Forgetting has a price.** Cleanup removed 16% of memory size (text and
  vectors) but also 12.5% of the facts the questions needed. The database file
  did not get smaller.
- **Shortening never happened** in the tests, because the facts were already
  short. So it is not measured.
- **Speed:** choosing memories takes under 1 ms; including turning the question
  into numbers it was about 4 ms in one earlier run.

## Security

Two rule-based checks were tested on 117 hand-written examples.

- **Personal data** (email, phone, card, ID number, IP address, passwords) is
  replaced by a tag before saving. Precision was 0.86 to 1.00 and recall 0.82
  to 1.00, depending on the type.
- **Memory poisoning** (text that tries to order the chatbot around) is held
  back. Precision 0.84, recall **0.64**, 3 false alarms in 92 other texts.

*Precision* means: of the things flagged, how many were right. *Recall* means:
of the real cases, how many were caught.

![Security results](docs/charts/security.png)

Recall of 0.64 means about one attack in three gets through. Rewording,
misspelling or using another language is enough. This is a helpful filter, not
a guarantee. The rules were not changed after seeing these test cases.

## Limits

- **The data is invented** and was written by one AI author who knew how the
  importance rule works.
- **Recency and frequency had no chance to help.** In the data, how old or how
  often used a fact is has nothing to do with whether it is asked about. Real
  use may differ, so this does not show those signals are useless.
- Short conversations, English only, few sentence patterns. The 5 seeds share
  sentence patterns, so the real uncertainty is larger than shown.
- Token counts are approximate.
- No reply quality was measured.
- The dashboard was never looked at in a real browser.

## Future work

1. Test on real, consented chat data where recent facts really matter more.
2. Detect corrections, so a new fact replaces the old one.
3. Detect poisoning with a trained model and test it on a larger set.
4. Protect facts that are rarely used but important, so cleanup loses fewer.
5. Learn weights from real feedback ("was this memory useful?").
