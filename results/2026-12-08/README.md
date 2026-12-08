# Our decode work on upstream Basalt main (7-8 Dec 2026)

Aaron approved the rebase route: move our decode work onto upstream Basalt main, to get upstream's faster prompt reading
while keeping our decode speed. Published as the recipe on 8 Dec 2026 (tag v1-fb5945a32 is the previous one).
- **Code:** `qwen4-be-spark` branch `try/upstream-rebase` (Basalt `1a2f6c94` + patches 0001-0003, `pack/make-h2.sh`).
- **Machines:**
  - GPU runs on spark-worker.
  - Decode profiles on spark-head, before it went to the public evals.
  - Builds and pack conversion on spark-build's CPU.

## 1. Why upstream decodes 18-20% slower (nsys, 6 greedy one-user requests, spark-head)

Kernel time per call, upstream main against our release on the same prompts:

| Part of a decode window | Release (R) | Upstream, our new pack (U) | Upstream, release pack (UR) |
|---|---|---|---|
| Routed experts, per layer | `native_gu_multi` 102 µs + `down_sub8` 47 µs | tensor-core `gate_up_tma` 127 µs + `down_tma` 81 µs | same as U |
| GDN middle, per layer | `k_mid` Q4_K triple, ~108 µs | `k_mid` int8 rows, ~134 µs | generic `k_mid`, ~85 µs, plus `dense_tc` |
| Hyper-connection read | `hc_fused` (hc8), ~37 µs | FP8 mix, 4 kernels, ~80 µs combined | `hc_fused` |
| Head, per window | Q8_0 bit-plane screen + rows | exact int8 head, 2.24 ms | Q8_0 screen |
| Drafter | Q8_0 weights, subset head | Q8_0 weights, int8 top-k over the listed vocabulary | BF16 weights, full 248K-row Q8_0 head logits (2.4 ms/draft) |

Whole set of 6 requests: R 18.9 s, UR 23.5 s, U 25.5 s.

Per patch of our old series 0001-0010:

| Patch | On upstream main |
|---|---|
| 0001 faster DFlash 2 (Q8_0 drafter weights at load, draft head over a subset) | **Superseded** for packs from upstream's converter: the drafter is stored as Q8_0, and an int8 head drafts from the pack's listed vocabulary plus context rows. With an old pack (BF16 drafter, Q8_0 head) upstream drafts over the full head: the main cost in UR. |
| 0002 QSA query split, unrolled 2048-wide GDN gates | Gates: **ported** (same bits). The query split is gated on 128+ SMs upstream (GB10 has 48), so it was a no-op on the Spark anyway. |
| 0003, 0006, 0009 planar q80p head | **Upstreamed**: `q80p` planes at 2048 are on by default for a Q8_0 head. The int8 head (new packs) has no screen; **ported as a choice** (`--exp head_q8`, patch 0002 here). |
| 0004 balanced prefill chunks | **Upstreamed** (`chunk_plan.hpp`). |
| 0005 TMA streaming NVFP4 experts | **Upstreamed**, but upstream runs it at **every** window size. On GB10 that is the largest regression: one-user windows were faster on the grouped kernels. **Gate restored** (`--exp tile_min`, patch 0003 here). |
| 0007 2-bit MTP draft-head copy | Not used (DFlash 2 recipe). Not ported. |
| 0008 DFlash 2 growing-subset head, NVFP4 drafter | **Superseded** (see 0001). |
| 0010 GDN mid-chain Q4_K/Q5_K triples | **Ported** (same bits as the generic kernel). |

The new pack's int8 dense projections cost decode time: 1.42 GB a window against about 0.75 GB as GPTQ Q4_K/Q5_K. Hence
pack H2, which reads prompts with int8 rows and decodes from the GPTQ blocks.

## 2. Determinism (the U / J restart problem)

`detprobe.sh` (22 held-out prompts, greedy):

| Setting | Same server, twice | After a restart | Drafter off, twice |
|---|---|---|---|
| U (upstream, new pack) | 7/22 | 4/22 | **22/22** |
| U with `--reproducible` | 6/22 | 9/22 | 22/22 |

So the output changes within one server too, only when drafting. Fixed draft-policy costs (`--reproducible`) do not help.
The verify window's bits depend on the window, and the drafts vary.

Bisect on pack H2 (same int8 dense and head sections, hyper-connections as hc8 instead of hc_fp8), same server twice:

| Pack / gates | Identical | 6-request wall |
|---|---|---|
| H2, upstream defaults | **22/22** | 25.3 s |
| H2 + `dec_gguf` | 22/22 | 20.7 s |
| H2 + `dec_gguf,head_q8` | 22/22 | 20.1 s |
| H2 + `dec_gguf,head_q8,tile_min=9` | 22/22 | **18.7 s** |
| U (hc_fp8) on the rebase build | 14/22 | 24.8 s |
| U + `tile_min=9` | 8/22 | 23.1 s |

The non-determinism comes with the FP8 hyper-connection section (`hc_fp8`). Its decode read has a separate route for
windows of 1-2 tokens; the pinned commit `1a2f6c94` itself changed that route. Pack H2 keeps the hc8 int8 rows, as the
release does, and is reproducible.

## 3. Release against the candidate, first A/B (spark-worker, 3 interleaved rounds, R N | N R | R N)

- **R:** release binary (fb5945a32 + 0001-0010), release GPTQ pack, `serve/spark.json` settings.
- **N:** upstream `1a2f6c94` + patches 0001-0003, pack H2, `--exp dec_gguf=1,head_q8=1,tile_min=9`.
- The GPU peaked at 72°C.

Prompt reading (`pf.py`, 2 runs a size a round, median):

| | R | N | Change |
|---|---|---|---|
| ~30K tokens | 4,284 tok/s | 6,458 tok/s | **+51%** |
| ~120K tokens | 4,058 tok/s | 6,165 tok/s | **+52%** |

One-user decode (`oneuser.py`, tok/s, median of 3 rounds):

| | code | prose | chat | other |
|---|---|---|---|---|
| R greedy | **175.2** | 96.6 | 118.4 | **94.1** |
| N greedy | 170.0 | **103.4** | **120.3** | 90.8 |
| R sampled | **170.7** | 97.1 | 112.9 | 94.6 |
| N sampled | 169.1 | **101.5** | **119.6** | **94.7** |

Per-round code, greedy: R 178.2 / 172.4 / 175.2, N 172.3 / 170.0 / 167.2. Prose and chat are ahead. Code is 1-3% behind.

Determinism in the same A/B (`greedy_text.py`, 22 prompts, each arm restarted every round): R 22/22 and N 22/22 across
the 3 restarts. R against N: 0/22 identical (different weights for the dense projections in prompt reading).

KL against BF16 (wikitext-2, 32 chunks, `tools/ppl_gate.py`, int8 KV):

| | KLD mean | same top-1 | PPL (base 6.1765) |
|---|---|---|---|
| R | 0.07321 | 89.99% | 6.2174 |
| N | 0.07363 | 89.72% | **6.2078** |

R reproduces the release card. N is within noise: lower PPL, a hair higher KLD.

## 4. Decode tuning on N (`scripts/tune.sh`, configs interleaved, greedy, medians)

Where N still spends more per window than R (nsys, same 6 requests):
- `gdn_commit_dyn` (the commit is one kernel now, where R had two).
- A separate `dense_tc` for each GDN layer's output projection, about 0.9 ms a window. Upstream #849 (9c51e137) moved
  `ssm_out` out of the mid chain on GPUs under 160 SMs, so solo and batch windows give a GDN row the same bits.

Against that, N has cheaper head screening (1.9 vs 2.8 ms a window) and drafter top-k (0.42 vs 0.58 ms), and higher
code acceptance.

Upstream's other decode switches, each on top of `dec_gguf=1,head_q8=1,tile_min=9`:

| Config | Rounds | code | prose | chat | other |
|---|---|---|---|---|---|
| base | 2 | 175.4 | 101.2 | 117.8 | 92.7 |
| `gu_rows2=1` | 2 | 169.5 | 104.4 | 118.0 | 91.3 |
| `commit_early=1` | 2 | 179.7 | 103.5 | 121.8 | 93.8 |
| `hc_pf_next=1` | 2 | 172.0 | 99.3 | 119.0 | 92.3 |
| `head_pf=16` | 2 | 176.2 | 102.7 | 123.8 | 97.9 |
| `ple_side_ar=1` | 2 | 179.8 | 102.2 | 120.8 | 95.8 |
| base | 3 | 172.0 | 104.2 | 120.6 | 96.7 |
| `commit_early=1` | 3 | 172.7 | 105.8 | 119.0 | 93.3 |
| `commit_early=1,head_pf=16` | 3 | 170.3 | 103.9 | 118.7 | 95.4 |
| `commit_early=1,head_pf=16,ple_side_ar=1` | 3 | 171.9 | 103.2 | 121.9 | 94.1 |

None of them helps beyond the noise. The base config swings 172-177 on code from one sweep to the next. `tile_min`:
9 is best (4, 5 and 6 are slower on code; `data/tune/tilemin.jsonl`).

A trial gate `--exp mid_out=1` put the output projection back in the mid chain, as in the release. Over 3 rounds:
code 170.8 against 177.1 base; prose 106.3 against 103.1; chat 122.8 against 121.0. So it is no faster, and it changes
output bits. It is **not** in the series (parked as branch `try-midout` in the spark-build tree).

The candidate config stays `dec_gguf=1,head_q8=1,tile_min=9`.

## 5. Quality, soak, needles (N; spark-worker)

Quality (`bench/qual/qual.py`, the release's item sets, greedy). Release numbers from
`qwen4-be-spark/results/2026-12-07/raw`, copied to `data/release-ref`:

| | Release (R) | Candidate (N) | Only R right / only N right |
|---|---|---|---|
| MMLU-Pro, seeded 200, thinking off | 161 | 159 | 14 / 12 (sign test p ≈ 0.85) |
| GSM8K 200, thinking on | 195 | 195 | 2 / 2 |

So quality is held: MMLU-Pro is 2 lower, well inside noise (upstream's own pack scored 169 on the same set).

Soak (`scripts/soak.py`, 1.5 h, mixed solo requests, 8-user bursts, long prompts to 239K tokens):
- 1,319 requests, **0 errors**, no restarts.
- Solo decode medians: code 172, struct 180, chat 116, prose 103, long-context 102 tok/s.
- No slowdown: solo median 123.6 tok/s in the first 20 minutes, 129.9 in the last 20.
- 8-user bursts: 238 tok/s total (median).
- GPU peaked at 70°C. Server RSS went 43.9 → 45.0 GB; no swap growth (229 MiB throughout).

Needles (`bench/needle.py`, three codes at 10/50/90% depth, int8 KV, `data/needle-N.jsonl`):

| Prompt size | N | Release (same script, its own runs) |
|---|---|---|
| 133-141K tokens | 5 runs: 3 got 3/3, 2 got "2/3" | 2 runs, 3/3 each |
| 223-257K tokens | 4 runs, 3/3 each | 4 runs: 3 got 3/3, 1 got "2/3" |

Every "2/3", on both sides, is the script's 60-token answer cap cutting off the third code mid-string (`1445-s`,
`3553`; the release's `264`), not a missed needle. Recall is full on both.
- Three runs aimed at 236K overran the 262,144 context (278,650 tokens: the script's 3.3 characters a token runs
  short on this corpus) and were refused with a clear error. They were re-run at a 210K target.

Left-over measurements (same item sets):

| Arm | MMLU-Pro 200 | GSM8K 200 |
|---|---|---|
| Release (R) | 161 | 195 |
| N (candidate) | 159 | 195 |
| UR (upstream, release pack) | 160 | 195 |
| U (upstream, its pack) | 169 (earlier run) | **197** |
| J | 162 (earlier run) | **198** |

## 6. Second A/B and the six-round totals (R vs N, orders R N | N R | R N, then N R | R N | N R)

Prompt reading, median of 12 runs a size: R 4,275 / 4,048 tok/s, N 6,477 / 6,165 tok/s at ~30K / ~120K: **+52% / +52%**.

One-user decode, median of 6 rounds (tok/s):

| | code | prose | chat | other |
|---|---|---|---|---|
| R greedy | 174.8 | 96.9 | 118.5 | 94.4 |
| N greedy | 172.7 (−1.2%) | **103.6 (+6.9%)** | 119.5 (+0.9%) | 95.3 (+1.0%) |
| R sampled | 170.1 | 96.2 | 112.6 | 93.3 |
| N sampled | 170.3 (+0.1%) | **100.2 (+4.2%)** | **117.9 (+4.8%)** | 92.8 (−0.6%) |

Code, greedy, per round: R 178.2 / 172.4 / 175.2 / 179.0 / 173.7 / 174.4; N 172.3 / 170.0 / 167.2 / 177.5 / 176.2 /
173.0. The rounds overlap, and the gap is smaller than the base config's swing between sweeps (172-177).

Determinism: each arm restarted 6 times; greedy answers identical on **22/22** prompts across all 6, for both R and N.

## 7. Against the success bar

| Bar | Result |
|---|---|
| Prefill beats release at 30K and 120K | **Yes**, +52% at both |
| One-user decode beats release (code, prose, chat; greedy and sampled; 3+ rounds) | Prose and chat ahead. **Code at parity, not ahead**: −1.2% greedy, +0.1% sampled over 6 rounds, inside run-to-run noise |
| Quality held | Yes: MMLU-Pro 159 vs 161 (14/12 split), GSM8K 195 vs 195, KL equal, needles full |
| 1-2 h soak | Yes: 1.5 h, 1,319 requests, 0 errors, no slowdown, 70°C max |
| Determinism fixed | Yes: pack H2 (hc8, not hc_fp8) is 22/22 within a server and across 6 restarts |

What would move code: the GDN commit kernel (1.30 vs 1.12 ms a window) and the split `ssm_out` launch. Putting the
projection back in the chain did not help (section 4). Neither is a quick port.

Recipe on the branch: `build.sh` (Basalt `1a2f6c94` + patches 0001-0003), `pack/make-h2.sh`, `serve/spark.json` with
`--exp dec_gguf=1,head_q8=1,tile_min=9`. Scripts: `scripts/` here (`abrb.sh`, `tune.sh`, `post.sh`, `after.sh`,
`needles*.sh`, `detprobe.sh`, `qdet.sh`, `soak.py`).
