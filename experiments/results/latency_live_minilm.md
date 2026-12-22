# Speed with live MiniLM (includes embedding the question)

Measured once, in an earlier real run of `run_retrieval` (commit e4a245a) that loaded
MiniLM and embedded each question while timing. Copied from that run's JSON, not
re-measured: MiniLM cannot run inside the sandbox. Machine-dependent.
Re-measure with `python -m experiments.run_retrieval --embedder minilm`.

## Token limit 60

| method | mean ms | p95 ms |
|---|---|---|
| memweight_learned | 3.72 +/- 1.00 | 5.01 +/- 1.53 |
| memweight_default | 3.65 +/- 1.09 | 5.02 +/- 1.96 |
| memweight_equal | 3.83 +/- 1.15 | 5.17 +/- 2.17 |
| similarity | 4.07 +/- 1.21 | 5.37 +/- 2.32 |
| last_n | 3.97 +/- 1.13 | 5.13 +/- 2.04 |
| full_history | 3.76 +/- 1.30 | 5.11 +/- 2.30 |

## Token limit 120

| method | mean ms | p95 ms |
|---|---|---|
| memweight_learned | 4.06 +/- 1.40 | 5.36 +/- 2.23 |
| memweight_default | 4.22 +/- 1.41 | 5.36 +/- 2.40 |
| memweight_equal | 4.13 +/- 1.32 | 5.44 +/- 2.62 |
| similarity | 3.93 +/- 1.37 | 5.26 +/- 2.24 |
| last_n | 3.88 +/- 1.33 | 5.21 +/- 2.28 |
| full_history | 4.01 +/- 1.29 | 5.16 +/- 2.29 |
