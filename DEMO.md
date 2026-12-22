# Five-minute demo

Before you start: run `./start.sh --reset`, wait for the address, and open
http://127.0.0.1:8000. The steps were checked with real MiniLM through the
program, but not in a real browser, so do one practice run.

## Minute 1: what is in memory

- Say: "A chatbot forgets. Sending the whole history gets expensive."
- Show the cards: 15 memories in use, 1 held back, 2 replaced.
- In Memories, press **Replaced**: "coffee" and "Priya" are old facts that newer
  ones took over. They are never sent.

## Minute 2: choosing what to send

- Under "compare four methods", press **Food**. Set the token limit to 30. Compare.
- MemWeight sends the peanut allergy and explains why. Last few messages does not.
- Say: "On our tests, similarity alone does about as well as the full score."

## Minute 3: corrections

- Press **A corrected fact** and Compare: Daniel is sent, Priya never.
- Under "Add a fact", press **A correction** (Anita), then **Add fact**.
  The message says it replaced Daniel.
- Say the weakness: "It only notices simple corrections. For the rest there is a
  Correct button." Show it on any memory.

## Minute 4: safety and forgetting

- Press **Personal data**, Add fact: saved as `[EMAIL]`.
- Press **An attack**, Add fact: it is held back.
- Say: "It caught 69% of new attacks in our test. It is a filter, not a shield."
- Press **Forget** on the peanut allergy, confirm, then compare **Food** again.
  It is gone from every method, including full history.

## Minute 5: cleanup and results

- Press **Preview cleanup**, read the list, then **Apply cleanup**.
- Scroll to **Test results**, or open `docs/charts/versions.png`.
- Press the **Theme** button to show dark mode.

## Extra: replies from a local model

Stop the app, then start it with a model you already have in Ollama:

```bash
MEMWEIGHT_OLLAMA_MODEL=<model name> ./start.sh
```
