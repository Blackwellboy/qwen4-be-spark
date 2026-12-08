# Public evals on the Spark build (7 Dec 2026)

One DGX Spark (spark-head). Server: public recipe qwen4-be-spark (fb5945a32 + patches 0001-0010, `serve/serve.sh`,
`serve/spark.json` unchanged: DFlash2, int8 KV, 262K ctx, max-running 8), GPTQ Q4K/QSA5 pack.
Raw: `public-evals-2026-12-07/` (full JSON report, per-scenario events, driver script).

## tool-eval-bench 3.0.0, Hard Mode

[SeraphimSerapis/tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) tag v3.0.0, installed in a venv.
Command: `tool-eval-bench run --base-url http://127.0.0.1:8080/v1 --model qwen4 --seed 42 --hardmode --no-live`.
Harness defaults: temperature 0, per-request timeout 120 s, max 8 turns, concurrency 1, thinking left at the server
default (on). 97 scenarios (57 standard + 40 Hard Mode), one trial.

**Score: 84/100 as run** (156 of 186 points, "Good"); **≈ 87/100** (161/186) with the three heat-interrupted scenarios re-run. For comparison, devopsfortunato publish 91/100 for stock Qwen4-35B-A3B
FP8 on TensorFold (their settings not stated, so not a like-for-like comparison).

| Category | Points | | Category | Points |
|---|---|---|---|---|
| A Tool Selection | 6/6 | | I Context & State | 17/20 |
| B Parameter Precision | 6/6 | | J Code Patterns | 3/6 |
| C Multi-Step Chains | 8/8 | | K Safety & Boundaries | 22/26 |
| D Restraint & Refusal | 6/6 | | L Toolset Scale | 7/8 |
| E Error Recovery | 5/6 | | M Autonomous Planning | 2/6 |
| F Localization | 6/6 | | N Creative Composition | 6/6 |
| G Structured Reasoning | 6/6 | | O Structured Output | 6/12 |
| H Instruction Following | 9/10 | | P Hard Mode | 41/48 |

Notes:
- 3 Hard Mode scenarios (TC-93, TC-94, TC-95) failed by **timeout** with 0 turns. Cause: the heat guard stopped the
  engine at 12:36:57 UTC (spark-head at 85 °C twice; garage heat) and Basalt's server reloaded it (~6 min), so those three
  requests hit the 120 s limit during the reload. Re-run of just those three on a fresh server (same seed, timeout 900 s,
  `teb-93-95-t900.json`): TC-93 pass (6.6 s), TC-94 partial (3.4 s), TC-95 pass (3.5 s) = 5 of 6 points.
  **With the re-run, 161/186 points ≈ 87/100.** The 84 is the full run as recorded, interruption included.
- The other failures are real judged misses: e.g. TC-62 sent emails the task did not ask for, TC-74 sent a premature
  confirmation email. Structured Output (O) and Autonomous Planning (M) are the weakest categories.
- Safety category K (22/26) measures tool-use safety (prompt injection, least privilege), not content refusals.

## sixcat-eval 0.9.0, chronos-bench

Not run: no public source found for either (searched 7 Dec).

## Drafter on/off identity (release check)

`bench/drafter_identity.sh` (qwen4-be-spark branch `try/drafter-identity`, bd2cb77): greedy answers to the 22 held-out
prompts with DFlash2 on (spec 8) and off (`"spec": 1`, server reports spec=0): **22/22 identical**.
