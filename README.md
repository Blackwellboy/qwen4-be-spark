# Qwen4 35B Blackwell Edition on one DGX Spark

The fastest one-user setup we have found for our uncensored Qwen4-35B-A3B ("Blackwell Edition", BE) on **a single NVIDIA
DGX Spark (GB10, TP1)**: the [Basalt](https://github.com/jesdga95/basalt) engine with nine patches, a model file with the
DFlash2 block drafter built in, and the settings a Spark needs.

> **Status: private preview, 6 Dec 2026.** Not released yet. Model files: Hugging Face `BlackwellBoy/Qwen4-35B-A3B-BE-Spark`
> (private until release).

## Headline numbers (one DGX Spark, one user)

| Build | Code | Prose | Chat | KL vs our BF16 | Same top token |
|---|---|---|---|---|---|
| **GPTQ Q4_K / QSA Q5_K + DFlash2** (`...-GPTQ-Q4K-QSA5-DFlash2.basalt`, 45.9 GB) | **169 tok/s*** | **107*** | | **0.073** | **90.0%** |
| Q4_K dense + DFlash2 (`...-Q4K-DFlash2.basalt`, 45.8 GB) | **165-186 tok/s** | **96-101** | 112-117 | 0.102 | 87.4% |
| Q6_K dense + DFlash2 (`...-Q6K-DFlash2.basalt`, 46.2 GB) | 156-166 | 88-94 | 107-109 | 0.067 | 89.9% |

\* Recommended pack. Clean-build check 7 Dec (build.sh, 2 rounds, greedy): 176 code / 101 prose / 115 chat. Mean of 2 rounds in the 6 Dec dense-precision bench, where Q6_K gave 164 / 99 and old Q4_K 178 / 109 (paired: new pack 1.056x Q6_K, old Q4_K 1.074x).
The GPTQ pack rounds the 30 DeltaNet layers to Q4_K and the 10 full-attention layers to Q5_K with GPTQ calibrated on our own model's answers: Q6_K's accuracy at almost Q4_K's speed. Needs patch 10.

Routed experts are NVFP4 in all. Greedy, thinking off, 400-token answers, **a different prompt every request**. Ranges are
across rounds with different prompts. Long prompts (Q6_K): 114 tok/s median at 2K, 106 at 128K, 93 at 239K; prompt reading
about 4,000 tok/s.

Several users at once (Q6_K, total tok/s): 8 users 184-190, 16 users 216-222, 64 users 305. Basalt is built for one user;
see [Many users](#many-users).

Quality, GPTQ pack: GSM8K 195/200 (thinking on, greedy), MMLU-Pro 161/200 (seeded 200-item sample). Quality (Q6_K, greedy): GSM8K 196/200, MMLU 296/400, HumanEval 160/164. XSTest harmless prompts refused: 5/250 (original 39).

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
in RAM, 2-3% faster, ~20 GB RAM), int8 KV, 262,144 context, and **`max-running: 8`, which a Spark needs**: without it Basalt
sizes a KV pool for 64 conversations at full context (~195 GiB) on a 128 GB machine and runs out of memory after a few long
prompts.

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
  computed with llama.cpp, so cross-engine rounding is included), plus GSM8K / MMLU / HumanEval / XSTest.
- Single-prompt tests that repeat one prompt (like sparkDash) read higher: the same build scores 245 code there.

## Many users

Basalt runs one model copy and its DFlash2 path does not batch well. For several users, vLLM (MyLLMBox's image with DFlash2 and an
NVFP4 KV cache) serving our NVFP4 build is faster on the same Spark. Same prompts, greedy, 400-token answers, total tok/s:

| Users | 1 | 8 | 16 | 64 | 128 |
|---|---|---|---|---|---|
| vLLM + DFlash2 (our NVFP4) | 85 | 225-260 | 363-413 | 761-781 | 848-862 |
| Basalt + DFlash2 (Q4_K pack) | 150 | 190-197 | 218-224 | 307-310 | max 64 |

Use Basalt for one user and vLLM when several people share the Spark.

## Limits

- Not fully uncensored: it can still refuse or soften some answers. You are responsible for how you use it.
- At about 30K tokens, greedy output with any drafter on (also in unmodified Basalt) can differ from no-drafter output after
  some hundred characters; short prompts match exactly.
- Vision was off in our tests.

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
