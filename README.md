# Qwen4 35B Blackwell Edition on one DGX Spark

> **Branch `try/upstream-rebase` (7 Dec 2026): a candidate under test, not the published recipe.** Basalt main `1a2f6c94`
> plus patches 0001-0003 here, serving pack H2 (`pack/make-h2.sh`: the GPTQ pack plus int8 copies for prompts).
> Measurements: findings repo `spark/rebase/`. The numbers below are the published recipe's (branch `main`).

The fastest one-user setup we have found for our uncensored Qwen4-35B-A3B ("Blackwell Edition", BE) on **a single NVIDIA
DGX Spark (GB10, TP1)**: the [Basalt](https://github.com/jesdga95/basalt) engine with ten patches, a model file with the
DFlash2 block drafter built in, and the settings a Spark needs.

Model file: [BlackwellBoy/Qwen4-35B-A3B-BE-Spark](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-Spark) on Hugging Face.

## Headline numbers (one DGX Spark, one user)

| File | Code | Prose | Chat | KL vs our BF16 | Same top token |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B-BE-Spark-GPTQ-Q4K-QSA5-DFlash2.basalt`** (45.9 GB) | **169-176 tok/s** | **96-104** | 115 | **0.073** | **90.0%** |

Clean build of this recipe, 7 Dec (2 rounds, greedy): 176 code / 101 prose / 115 chat. Re-measured 7 Dec (4 runs each,
greedy and sampled): code 168-182, prose 96-104, chat 115-120; prose was listed as 101-107 before
([results/2026-12-07](results/2026-12-07/)). The 30 DeltaNet layers are GPTQ Q4_K
and the 10 full-attention layers GPTQ Q5_K, with GPTQ calibrated on our own model's answers: Q6_K's accuracy at almost Q4_K's
speed. For comparison (builds not published): plain Q6_K dense KL 0.067 / 89.9%, 156-166 code / 88-94 prose; plain Q4_K
dense KL 0.102 / 87.4%, 165-186 / 96-101. Needs patch 10.

Routed experts are NVFP4 and shared experts Q6_K. Greedy, thinking off, 400-token answers, **a different prompt every request**. Ranges are
across rounds with different prompts. Basalt is built for one user; see [Many users](#many-users).

Quality: GSM8K 195/200 (thinking on, greedy), MMLU-Pro 161/200 (seeded 200-item sample, greedy).

Long prompts (sampled, 1,000-token answers, median of 8): 127 tok/s at 1.6K tokens, 119 at 30K, 113 at 116K, 109 at 216K;
prompt reading 3,900-4,400 tok/s from 30K up. Three-needle recall: 3/3 at 35K and 138K (2 of 2 each), 3/3 at 262K,
2/3 at 252K (answer cut by the 60-token cap).

Several users at once, published settings (`max-running: 8`, total tok/s): 8 users 192, 16 users 194-196, 64 users
192-193 (requests past 8 wait their turn).

All 7 Dec measurements, raw data and scripts: [results/2026-12-07](results/2026-12-07/).

## Quick start

On a DGX Spark with CUDA 13.0:

```sh
git clone https://github.com/Blackwellboy/qwen4-be-spark && cd qwen4-be-spark
./build.sh                                   # Basalt fb5945a32 + patches/0001-0010, sm_121
hf download BlackwellBoy/Qwen4-35B-A3B-BE-Spark Qwen4-35B-A3B-BE-Spark-GPTQ-Q4K-QSA5-DFlash2.basalt --local-dir models
host/tune-host.sh                            # optional, recommended: vm.compaction_proactiveness=0
serve/serve.sh models/Qwen4-35B-A3B-BE-Spark-GPTQ-Q4K-QSA5-DFlash2.basalt 8080
```

OpenAI-compatible API at `http://127.0.0.1:8080/v1`, model name `qwen4`. Thinking is on by default; turn it off per request
with `"chat_template_kwargs": {"enable_thinking": false}`.

Settings (`serve/spark.json`): `drafter: dflash2`, `exp: q80p_2048=1` (planar 2048-wide head), `ple-io: ram` (n-gram table
in RAM, 2-3% faster, ~20 GB RAM), int8 KV, 262,144 context, and `max-running: 8`. **Tuned for one Spark (TP1):** `max-running: 8` sizes the KV cache to fit
the Spark's 128 GB with full 262K context (Basalt's default is sized for bigger machines).

## What the patches do

Applied to Basalt `fb5945a32` they give a source tree identical to the one measured.

1. Both drafters on one card; a faster DFlash2 drafter
2. Single-row QSA query split and unrolled 2048-wide GDN gates (same output bits)
3. 4+4 planar q80p LM head with a draft-seeded exact threshold
4. Balanced prefill chunks when the head chunk is declined
5. TMA+MMA streaming NVFP4 grouped experts (batched rows)
6. The planar head beside the MTP and DFlash2 drafters
7. A 2-bit draft-head copy at 2048 wide
8. DFlash2 drafts from a growing subset of the head, its weights in NVFP4
9. A tight threshold for the planar head's longer lists (fixes a 4% slowdown on sampled requests)
10. Fused DeltaNet kernels for all-Q4_K and all-Q5_K layers (the GPTQ pack's fast path)

Patches 2-5 port commits from `Maxrio9/basalt` (branch `qwen4-nvfp4-gb10`, MIT, by Maxrio9 and Nipale-ai); the rest are ours.
Basalt is MIT (`patches/LICENSE-basalt-MIT`).

## How we benchmark (and how to check us)

- **One user:** `bench/oneuser.py URL MODEL [--mode greedy|sampled] [--think]` runs held-out prompts (code, prose, chat,
  other languages) that were never used for tuning. Every request gets a unique tag, so prompt caches and repeated answers
  cannot help. Speed = tokens after the first / time from the first to the last token, timed on the Spark itself. Median per
  kind; run two rounds and compare builds within a round.
- **Many users:** `bench/users.py URL MODEL 1 8 16 64` sends N different prompts at once; total = all tokens / wall time from
  the first request to the last token (includes queueing and first-token wait), median of two repeats.
- **Quality:** `quality/kl.sh` (KL and top-1 against the BF16 model on wikitext-2, 32 x 512 tokens; the BF16 reference is
  computed with llama.cpp, so cross-engine rounding is included), plus GSM8K and MMLU-Pro.
- Single-prompt tests that repeat one prompt (like sparkDash) read higher: the same build scores 245 code there.

## Many users

Basalt runs one model copy and its DFlash2 path does not batch well (43 tok/s per user at 4 users). For several users on one
Spark, use [qwen4-be-spark-multi](https://github.com/Blackwellboy/qwen4-be-spark-multi): Hibana with our
[NVFP4 weights](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4), 70 tok/s per user at 4 users and 60 at 8. Use Basalt for one user.

## Notes

- At about 30K tokens, greedy output with any drafter on (also in unmodified Basalt) can differ from no-drafter output after
  some hundred characters; short prompts match exactly.
- Text only (vision off in our tests).

## Credits

Blackwell Edition is BlackwellBoy's own build name, not an NVIDIA or Qwen release. Weights:
[BlackwellBoy/Qwen4-35B-A3B-BE-Spark](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-Spark) (Spark packs),
from [BlackwellBoy/Qwen4-35B-A3B-BE](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE). Thanks to:
- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B (Apache-2.0).
- [p-e-w](https://github.com/p-e-w/heretic) for Heretic, and davetha for published trials.
- [jesdga95](https://github.com/jesdga95/basalt) and the Basalt authors (MIT).
- [Maxrio9](https://github.com/Maxrio9) and Nipale-ai for the GB10 kernel work in patches 2-5.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for the DFlash2 drafter.
- NVIDIA Model Optimizer (NVFP4), llama.cpp (BF16 reference and importance tooling), and the GPTQ authors (Frantar et al.).

Scripts in this repo: Apache-2.0 (`LICENSE`). Patches: MIT, like Basalt.
