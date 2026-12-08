# Patch 0004: DFlash2 drafter in NVFP4 (`--exp df_fp4=2`), 8 Dec 2026

`--exp df_fp4=N` rounds the DFlash2 drafter's Q8_0 projections to NVFP4 at load with upstream's own `nvfp4p::from_q8`
(1: MLP, 2: + attention, 3: + fc). It changes only the drafts; the model checks every drafted token, so answers are unchanged.
The same idea was in our previous recipe (v1 patch 0008) and was lost in the rebase. Default in `serve/spark.json`: `df_fp4=2`.

## Two independent A/Bs on two Sparks, mean tok/s of code / prose / chat / other

| Spark | Rounds | Without | With `df_fp4=2` | Change |
|---|---|---|---|---|
| spark-worker (2,000 MHz clock cap), greedy, 7 interleaved rounds (tune-pass1/2) | 7 + 7 | 176.3 / 103.0 / 119.2 / 91.6 (avg 122.5) | 178.5 / 106.0 / 121.5 / 96.2 (avg 125.5) | +2.4%, won 6 of 7 pairs |
| spark-head (no cap), greedy, F F B B F F B | 4 + 3 | 183.4 / 105.5 / 122.2 / 98.0 (avg 127.3) | 185.8 / 105.9 / 125.3 / 98.2 (avg 128.8) | +1.2% |
| spark-head, sampled, same rounds | 4 + 3 | 177.3 / 101.6 / 120.6 / 95.0 (avg 123.6) | 177.1 / 107.3 / 120.2 / 99.2 (avg 126.0) | +1.9% |

A small gain (+1-2%) that showed up on both machines. Prose and other languages gain most. Per-round spread is about ±4%.

**Same answers:** greedy text of the 22 held-out prompts identical with and without (`det.txt`: base vs df_fp4 22/22,
df_fp4 across restarts 22/22; spark-worker 22/22 too).

## Excluded run

The first spark-head round (`round 1`, arm B, and `text-B.json`) ran while a 48 GB copy of the model file filled the page
cache: Basalt found only 13.5 GiB of free memory, streamed 7.6 GiB of experts from the SSD (`warning: the whole complement
does not fit in RAM`), wrote at 131 tok/s code, and its greedy text differed from every later run (0/22). Every later start
had all experts resident and agreed 22/22. Another reason to keep 10+ GB of RAM free (main README, Notes).

## Heat

spark-head has no clock cap. A 30K-token prompt-reading test reached 88 °C there and our heat guard stopped it, so this A/B
skipped the prompt-reading part (the drafter does not run during prompt reading) and waited for the GPU to cool below 62 °C
before each round.

Scripts: `ab4.sh`, `ab4b.sh` (rounds), `det.sh` (identity). Raw: `oneuser.jsonl`, `text-*.json`, `pf.jsonl` (base only).
