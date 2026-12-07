# Re-measured claims, 7 Dec 2026 (GPTQ file)

Every number below was measured again on 7 Dec 2026 on a **clean build of this repo** (`./build.sh`, Basalt `fb5945a32` +
patches 0001-0010) serving the published file `Qwen4-35B-A3B-BE-Spark-GPTQ-Q4K-QSA5-DFlash2.basalt`
(sha256 `3a5546f0...81ec`, the Hugging Face file) with `serve/serve.sh` and the published `serve/spark.json`, on one DGX
Spark. Exact build, file hash and host settings: [`raw/environment.txt`](raw/environment.txt). Raw results: [`raw/`](raw/).
The driver that ran them: [`scripts/run.sh`](scripts/run.sh) (phases `oneuser:gptq users longctx needle kl:gptq`).

Every request carries a unique tag (no prompt cache or repeated answer can help). Medians, with ranges across runs.

## Claim vs measured

| Claim (before 7 Dec) | Measured 7 Dec | Verdict |
|---|---|---|
| One user, code 169-176 tok/s | greedy 181 (171-182), sampled 172 (168-175) | holds (range 168-182) |
| One user, prose 101-107 | greedy 99 (96-104), sampled 99 (97-102) | **too high**: 96-104 |
| One user, chat 115 | greedy 116 (115-120), sampled 116 (115-120) | holds (115-120) |
| KL 0.073 / same top token 90.0% | KLD 0.0732 / 89.99% (PPL 6.2174 vs BF16 6.1765) | holds, reproduced to 4 digits |
| GSM8K 195/200, MMLU-Pro 161/200 | 195/200, 161/200 | holds (same-night run, clean build) |
| 8 users ~184-197 total | 192, 192 | holds |
| 16 users 216-224, 64 users ~305 | 194-196 and 192-193 with the published settings | **does not hold for `spark.json`**: see below |
| Long prompts (earlier figures were from another build, not this file) | 127 at 1.6K, 119 at 30K, 113 at 116K, 109 at 216K | first numbers for this file (longest prompt 216K, not 240K) |
| Prompt reading ~4,000 tok/s | 4,390 at 30K, 4,140 at 116K, 3,910 at 216K | holds from 30K up |
| Needles at 32K/128K/240K | 3/3 at 34-35K (2 of 2), 3/3 at 138K (2 of 2), 3/3 at 262K, 2/3 at 252K (answer cut by the script's 60-token cap mid-code) | 17 of 18 codes returned |
| (next night) 240K row, 240K needles, soak | 104 tok/s at 234K; 3/3 at 249K and 258K; 2 h soak, 1,735 requests, 0 errors | see [below](#added-the-next-night-a-full-240k-row-more-240k-needles-a-2-hour-soak) |

## One user (`bench/oneuser.py`, 4 runs per mode, 1 round each)

Thinking off, 400-token answers, held-out prompts; median per kind per run. [`raw/oneuser.jsonl`](raw/oneuser.jsonl)

| Mode | Code | Prose | Chat | Other languages |
|---|---|---|---|---|
| greedy | 181 (171-182) | 99 (96-104) | 116 (115-120) | 98 (87-100) |
| sampled (T 1.0, top-p 0.95, top-k 20) | 172 (168-175) | 99 (97-102) | 116 (115-120) | 93 (89-94) |

## Many users (`bench/users.py 1 8 16 64`, two sessions of two repeats)

Total tok/s = all tokens / wall time from the first request to the last token. [`raw/users.jsonl`](raw/users.jsonl)

| Users | 1 | 8 | 16 | 64 |
|---|---|---|---|---|
| Total tok/s | 173-179 | 192 | 194-196 | 192-193 |
| Per-user writing speed | 188-195 | 26-27 | 26-27 | 26-27 |

With the published `max-running: 8`, Basalt runs 8 conversations at a time and queues the rest, so the total stays at about
192 from 8 users up. The earlier 216-224 (16 users) and ~305 (64 users) were measured with `max-running: 64` and a 64K
context on an earlier build, not with the published settings. For several users, see the README's Many users section.

## Long prompts (`bench/longctx.py ... 2000 32000 128000 240000`)

8 requests per length (4 tasks x 2), default sampling, 1,000-token answers, thinking off. The script's length target
undershoots on this corpus (Basalt's own source files), so actual prompt lengths are shown.
[`raw/longctx.json`](raw/longctx.json)

| Prompt (tokens) | Writing speed, median (range) | First word | Prompt reading |
|---|---|---|---|
| 1,552 | 127 (90-174) | 0.6 s | (too short to time) |
| 29,578 | 119 (90-170) | 6.6 s | 4,390 tok/s |
| 116,363 | 113 (88-146) | 28.1 s | 4,140 tok/s |
| 216,258 | 109 (83-150) | 55.4 s | 3,910 tok/s |

By task at 216K: code 142, table 132, prose 89, story 83 (the drafter guesses text it can copy from the prompt better).

## Needles (`bench/needle.py`, 3 made-up codes at 10%, 50% and 90% depth)

[`raw/needle.jsonl`](raw/needle.jsonl). 34,309 and 35,289 tokens: 3/3, 3/3. 138,193 and 138,117: 3/3, 3/3. 261,667: 3/3.
251,544: 2/3; the third code was being written when the script's 60-token answer cap ended the reply (the model listed the
codes with labels), so this is a cap artefact rather than a recall miss, but it is counted as a miss.

## Quality

- **KL vs our BF16 model** (`basalt/tools/ppl_gate.py`, wikitext-2, 32 x 512, int8 KV, as in `quality/kl.sh`):
  KLD mean 0.07321, median 0.02310, p99 0.754; same top-1 89.99%. [`raw/kl-report.txt`](raw/kl-report.txt),
  [`raw/kl-rows.tsv`](raw/kl-rows.tsv)
- **GSM8K** 195/200 (thinking on, greedy) and **MMLU-Pro** 161/200 (seeded 200-item sample, thinking off, greedy), from
  [`scripts/qual.py`](scripts/qual.py); per-item answers in `raw/gsm8k-gptq.jsonl` and `raw/mmlupro-gptq.jsonl`.

## Added the next night: a full 240K row, more 240K needles, a 2-hour soak

Same clean build (patches 0001-0010), same file and `spark.json`, one Spark; `run.sh ... longctx240 needle240`, then
`soak:7`.

**Long prompts at ~240K** (`longctx240`, 8 requests, 4 tasks x 2, 1,000-token answers). [`raw/longctx-240k.json`](raw/longctx-240k.json)

| Prompt (tokens) | Writing speed, median (range) | First word, median (range) | Prompt reading |
|---|---|---|---|
| 234,455 (227,116-257,059) | 104 (84-149) | 60.5 s (57.9-67.8) | about 3,900 tok/s |

By task: code 132, table 128, prose 92, story 84.

**Needles at ~240K** (`needle240`, 4 runs): 3/3 at 249,354 and 3/3 at 258,012 tokens. The other two runs never reached the
model: `needle.py` sizes its prompt at 3.3 characters per token, those two shuffles came out above the 262,144-token
context with the answer, and the server rejected them (HTTP 400, as it should; it never truncates). So 6 of 6 codes from
the 2 runs that fit; together with the first night, every needle run that fit the context returned all three codes,
apart from the one 60-token-cap cut above. Rows with `"extra": true` in [`raw/needle.jsonl`](raw/needle.jsonl).

**Soak, stopped early at 2 h 03 min** (planned 7 h; the room the Spark sits in got too hot, so we stopped it by hand.
It did not fail). [`scripts/soak.py`](scripts/soak.py): one user (code / prose / chat / structured / other languages,
greedy or sampled, thinking on 30% of the time), 8-user bursts, and long prompts of 8K-240K tokens, every request with a
unique tag. Raw: [`raw/soak-requests.jsonl`](raw/soak-requests.jsonl) (every request),
[`raw/soak-monitor.jsonl`](raw/soak-monitor.jsonl) (memory and GPU every 10 s), [`raw/soak-events.jsonl`](raw/soak-events.jsonl).

- 1,735 requests, **0 errors, 0 crashes, no restarts**.
- One user, thinking off, median tok/s: code 176 greedy / 163 sampled, prose 96 / 97, chat 120 / 115, other languages
  97 / 94, structured 197 / 184. Greedy code in hour 1 vs hour 2: 176 vs 177 (no slowdown).
- 8-user bursts (132): total 194 tok/s median (188-200).
- Long prompts: 8K (29) 147 tok/s, 32K (16) 103, 64K (29) 98, 128K (22) 95, 200-245K (3) 136; prompt reading
  4,000-4,300 tok/s up to 128K and about 3,750 at 200-245K.
- Memory: server RSS 45.6 GB at the start, 45.9 GB at the end (+0.24 GB over 2 h, flat in the second hour); available
  memory 46.7-51.3 GB the whole time; swap unchanged.
- GPU: median 85 C, peak 92 C. 14 of 739 samples were above 90 C, never two in a row, so the soak's heat stop (two
  samples in a row above 90 C) never fired. This Spark sat in a warm room; a cooler room should run lower.

`soak.py` fixes made on the first run (it had only been tried against a mock server): the server-memory column matched
the soak script's own process and missed the engine; two Unicode-table source files (about 1 character per token)
threw the long-prompt sizing off, so files that are over 20% digits are now skipped and the size correction is limited to
15% per step; the ~240K prompts now aim 8% low and retry once 10% shorter on a 400, because the corpus varies about +-8%
in characters per token and 240K + 8% + the answer passes the 262,144 context.

## Not measured yet

The Sparks were needed for other work before these could run; the scripts are here so anyone can run them:

- **A full 6-8 h soak** (the run above stopped at 2 h): `run.sh ... soak:7`.
- **What happens without `max-running: 8`** (watchdog stops the server before memory runs out): `run.sh ... maxrun`.
- **One-user speed on a second Spark** (machine-to-machine spread): `run.sh ... oneuser:gptq`.
- **16/64 users with `max-running: 64`, 64K context** (the setting of the old many-user numbers): `run.sh ... users64`.
