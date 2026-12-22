# MemWeight: project report

## The problem

A chatbot does not remember earlier talk by itself. The easy fix is to send the
whole conversation again with every question. That gets longer and costs more
each time, and old personal details or planted instructions travel with it.

The question: **can we keep a small memory and send only the useful facts?**

## The idea

1. Save each fact with an *embedding*: a list of 384 numbers from a small model
   (MiniLM) that puts similar meanings close together.
2. For a question, give every fact a score from four things: how well it
   matches, how recent it is, how important it looks and how often it was used.
3. Send the best facts until a size limit is reached. A "token" is roughly a word.
4. Now and then, forget old facts that do not matter.

It was compared with three simpler ways: **similarity only** (just the matching
part), **last N messages** and **full history**.

## What was wrong with version 1

- A deleted fact could still come back from the saved chat.
- When a fact was corrected, the old one was sent too.
- Cleanup threw away 1 in 8 facts that were needed.
- The attack check missed a third of attacks, and much more on new wording.
- Some bad input was accepted. The word "no" sent to the cleanup address was
  read as "false" and really deleted things.

## How it was tested

All data is made up. There are three separate piles:

- **Training data**, used to choose settings and train the two small classifiers.
- **First unseen set.** It showed that corrections failed (0 of 28). More
  training data was then added, so this set stopped being a fair test.
- **Second unseen set**, written by an agent that never saw the code, and run
  once after everything was frozen. The numbers below come from it.

Version 1 and version 2 ran on the same data, with 5 random seeds. "+/-" shows
how much the runs differ.

## Results: old and new

| measure | version 1 | version 2 |
|---|---|---|
| attacks caught | 4% | 69% |
| false alarms | 0 of 216 | 3 of 216 |
| needed facts lost by cleanup | 11.6% | 6.8% |
| needed facts sent after cleanup | 75% | 80% |
| corrections noticed automatically | 0 of 40 | 3 of 40 |
| personal data found | 92% | 92% (not changed) |

![Old and new](docs/charts/versions.png)

## Results: which way of choosing is best?

With a 60-token limit, before cleanup:

| method | needed fact ranked first | needed facts sent | tokens |
|---|---|---|---|
| MemWeight, learned weights | 0.539 +/- 0.033 | 0.845 +/- 0.021 | 55 |
| Similarity only | 0.461 +/- 0.027 | 0.839 +/- 0.015 | 55 |
| MemWeight, default weights | 0.434 +/- 0.035 | 0.818 +/- 0.027 | 56 |
| MemWeight, equal weights | 0.241 +/- 0.033 | 0.664 +/- 0.027 | 55 |
| Last N messages | 0.023 +/- 0.011 | 0.082 +/- 0.019 | 54 |
| Full history | 0.023 +/- 0.011 | 1.000 | 621 |

**The simple method is about as good.** Similarity only sends the needed facts as
often as MemWeight. Learned weights put the right fact first more often here, but
not on the first unseen set. I would not claim the four-part score is better.

What clearly helps is choosing at all: about 55 tokens instead of 621, while
still sending most needed facts. Taking just the last messages fails.

## What I learned

- **Test data you have seen is too kind.** Version 1 reported 64% of attacks
  caught. On wording written by someone else it caught 4%.
- **Corrections are hard.** "I moved to Goa" replaces "I live in Pune". "I am
  also allergic to eggs" does not replace "allergic to nuts". Telling these apart
  needs real understanding, which word rules and small vectors do not have. So
  the program lets the person decide: a "Correct" button, and a suggestion when a
  new fact looks like an update (the old fact was found this way, or replaced
  automatically, 47% of the time).
- **Forgetting means everywhere.** Removing a row is not enough if the same words
  sit in the chat log or in a saved reply.

## Limits

- Data is invented, short, in English, and written by AI agents.
- In it, how old or how often used a fact is has no link to what gets asked, so
  those two signals had no fair chance.
- 3 in 10 new attacks still get through.
- No reply quality was measured, and the page was never viewed in a real browser.

## Next steps

1. Use a local language model to judge corrections, and measure it.
2. Get real, consented chat data where recent facts matter more.
3. Try the page with real people.

This project was built with the help of AI agents.
