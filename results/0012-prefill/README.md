# Patch 0012 trial: MoE combine folded into the hyper-connection write (spark-node, 7 Dec 2026)

Branch only; not part of the public recipe. Full write-up with the survey: findings repo,
`spark/prefill/FIX-2026-12-07.md` (branch `findings`).

**What 0012 does.** It replaces `moe_combine` + `gr_write_norm_rs` on the MoE half with one kernel,
`moe_write_norm_rs`. That kernel sums each token's expert rows once and writes R plus the next half's norm
image. The arithmetic is the same and runs in the same order, so the bits are identical.
- The unit test `prefill_moe_write_test` checks R, the row scales and the BF16 image bitwise, at T = 1 to 30,720 with 8 and 10 picks.
- The fused write puts its outputs past the MoE inputs in the shared scratch region. The default spot overlaps Dm; upstream had to fix the same bug in 97c10413a.
- Turn it off at run time with `BASALT_P12_COMBINE=0`.

**Result.** The output is identical to the release build, and the speed is unchanged.

| | release (R) | 0012 (P) | P vs R |
|---|---|---|---|
| prefill ~30K (8 runs each, median) | 4,264 tok/s | 4,253 | -0.25% |
| prefill ~120K (8 runs each, median) | 4,061 | 4,055 | -0.14% |
| greedy text, 22 held-out prompts (4 P runs x 4 R runs) | | 16 of 16 pairs identical | |
| greedy text after long prompts (12K / 47K / 160K tokens, 2 questions each) | | 16 of 16 pairs identical (6/6) | |
| one-user greedy, code / prose / chat / other (4 rounds, mean) | 181.3 / 100.0 / 117.6 / 99.2 | 179.2 / 100.0 / 117.1 / 94.7 | other -4.5% (see below) |

- Arms were interleaved over 4 rounds (R P, P R, R P, P R) on one server start per arm and round. The GPU ran at 50-69 °C, with no heat pauses.
- In nsys on one ~125K-token prompt (`prof.sh`), `moe_combine` and the MoE half's `gr_write_norm_rs` took 3.75 s in total. The fused kernel took 3.68 s, measured per token: about 0.2% of a 31 s read.
- Both versions are DRAM-bound. The fused kernel moves about 10% fewer bytes, but it reaches lower bandwidth than the two simple kernels (about 219 vs 233 GB/s in the unit test).
- The decode "other" figure is two low P rounds (93.4 and 90.4). The tokens are the same in both arms, and the patch touches only prompt-chunk kernels, so this is most likely noise. It was not re-run.

**Recommendation:** do not merge. The patch is lossless but brings no gain.

Files:
- `ab12.sh`: the A/B driver.
- `pf.jsonl`, `oneuser.jsonl`, `temps.jsonl`, `ab.log`: raw results.
- `text-*.json`, `long-*.json`: the greedy answers.
- `kernels-*.csv`, `prof.sh`, `prof.jsonl`: the nsys kernel summaries.
- `bench/greedy_long.py`: the long-prompt identity check.
