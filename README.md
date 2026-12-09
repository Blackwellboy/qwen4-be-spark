# Qwen4 35B Blackwell Edition on one DGX Spark

> **Taking over this project?** See [HANDOFF.md](HANDOFF.md) ("Handoff for Aaron's agent").


The fastest one-user setup we have found for our uncensored Qwen4-35B-A3B ("Blackwell Edition", BE) on **a single NVIDIA
DGX Spark (GB10, TP1)**: the latest [Basalt](https://github.com/jesdga95/basalt) engine with three patches, a model file
with the DFlash2 block drafter built in, and the settings a Spark needs.

Model file: [BlackwellBoy/Qwen4-35B-A3B-BE-Spark](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-Spark) on Hugging Face.

**New on 8 Dec 2026:** rebuilt on upstream Basalt `1a2f6c94`. Prompt reading is **52% faster** (6,477 vs 4,275 tok/s at
30K tokens), prose +4-7%, chat +1-5%, code the same, quality the same. Later the same day, patch 0004 (drafter in NVFP4) added
another 1-2% with identical answers. The previous recipe (Basalt `fb5945a32` + ten
patches, GPTQ pack) is kept as tag [`v1-fb5945a32`](https://github.com/Blackwellboy/qwen4-be-spark/tree/v1-fb5945a32).

## Headline numbers (one DGX Spark, one user)

| | Code | Prose | Chat | Prompt reading 30K / 120K | KL vs our BF16 | Same top token |
|---|---|---|---|---|---|---|
| **This recipe** (`Qwen4-35B-A3B-BE-Spark-H2.basalt`, 47.9 GB) | **170-177 tok/s** | **100-104** | **118-120** | **6,477 / 6,165 tok/s** | 0.074 | 89.7% |
| Previous recipe (v1, GPTQ pack) | 170-175 | 96-97 | 113-119 | 4,275 / 4,048 | 0.073 | 90.0% |

Measured with patches 0001-0003 (patch 0004 adds 1-2%, see below). Same Spark, six interleaved rounds of both builds (median per kind, greedy and sampled), greedy, thinking off,
400-token answers, **a different prompt every request**:

| tok/s | Code | Prose | Chat | Other languages |
|---|---|---|---|---|
| This recipe, greedy | 172.7 | **103.6** | 119.5 | 95.3 |
| Previous, greedy | 174.8 | 96.9 | 118.5 | 94.4 |
| This recipe, sampled | 170.3 | **100.2** | **117.9** | 92.8 |
| Previous, sampled | 170.1 | 96.2 | 112.6 | 93.3 |

Code is level: the rounds overlap (172-177 for this recipe from one sweep to the next).

Quality, same item sets as before: GSM8K 195/200 (thinking on, greedy; previous 195), MMLU-Pro 159/200 (seeded 200-item
sample, greedy; previous 161, difference within noise). Three-needle recall full at 133-141K and 223-257K tokens.
Greedy answers identical across 6 server restarts (22/22 prompts).

Stability: 1.5-hour soak, 1,319 requests (solo, 8-user bursts, prompts up to 239K tokens), 0 errors, no slowdown,
server memory 43.9 -> 45.0 GB. 8 users at once: 238 tok/s total.

tool-eval-bench 3.0 Hard Mode (previous recipe, 7 Dec): about 87/100
([details](results/2026-12-07/PUBLIC-EVALS.md)).

All 8 Dec measurements, raw data and scripts: [results/2026-12-08](results/2026-12-08/).

## Quick start

On a DGX Spark with CUDA 13.0:

```sh
git clone https://github.com/Blackwellboy/qwen4-be-spark && cd qwen4-be-spark
./build.sh                                   # Basalt 1a2f6c94 + patches/0001-0004, sm_121
hf download BlackwellBoy/Qwen4-35B-A3B-BE-Spark Qwen4-35B-A3B-BE-Spark-H2.basalt --local-dir models
host/tune-host.sh                            # optional, recommended: vm.compaction_proactiveness=0
serve/serve.sh models/Qwen4-35B-A3B-BE-Spark-H2.basalt 8080
```

Keep the model file on a local disk (not a network share). OpenAI-compatible API at `http://127.0.0.1:8080/v1`, model
name `qwen4`. Thinking is on by default; turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`.

Settings (`serve/spark.json`): `drafter: dflash2`, `exp: dec_gguf=1,head_q8=1,tile_min=9,df_fp4=2` (below), `ple-io: ram`
(n-gram table in RAM, ~20 GB), int8 KV, 262,144 context, `vision: dynamic` (images on, below), and `max-running: 8`. **Tuned for one Spark (TP1):**
`max-running: 8` sizes the KV cache to fit the Spark's 128 GB with full 262K context.

## The model file (pack H2)

`Qwen4-35B-A3B-BE-Spark-H2.basalt` is the v1 GPTQ pack plus extra copies made by upstream Basalt's converter from our BE
NVFP4 checkpoint (`pack/make-h2.sh`):
- the dense projections also as int8 rows: **prompts** read these (the fast path behind the 52%), while **answers** decode
  from the GPTQ Q4_K/Q5_K blocks (`dec_gguf=1`), which are faster one token at a time;
- the output head also as int8 rows for the drafter's top-k; the verify head keeps the Q8_0 bit-plane screen (`head_q8=1`);
- the DFlash2 drafter stored as upstream stores it (Q8_0).

The hyper-connections stay int8 (hc8). Upstream's FP8 form made greedy output change from run to run on GB10 with the
drafter on; with H2 it is identical across restarts.

## What the patches do

Applied to Basalt `1a2f6c94` they give a source tree identical to the one measured.

1. Fused DeltaNet mid-chain kernels for all-Q4_K and all-Q5_K layers, and unrolled 2048-wide GDN gates (same output bits)
2. `--exp head_q8` / `dec_gguf`: a pack holding two forms keeps both (Q8_0 verify head and GPTQ decode beside the int8 rows)
3. `--exp tile_min=N`: decode windows under N tokens stay on the grouped expert kernels (upstream runs the tensor-core
   kernels at every size, which cost one-user decode about 18% on GB10)
4. `--exp df_fp4=N` (added 8 Dec): the DFlash2 drafter's projections in NVFP4 instead of Q8_0, made at load. Drafts only,
   answers unchanged (22/22 identical); +1-2% in two A/Bs on two Sparks, mostly prose and other languages
   ([details](results/2026-12-08/df_fp4/))

Most of the previous ten patches are now upstream (planar head, balanced prompt chunks, TMA streaming experts) or
superseded by upstream's drafter path. Ports of the GB10 kernel work by Maxrio9 and Nipale-ai are in upstream and patch 1.
Basalt is MIT (`patches/LICENSE-basalt-MIT`).

## How we benchmark (and how to check us)

- **One user:** `bench/oneuser.py URL MODEL [--mode greedy|sampled] [--think]` runs held-out prompts (code, prose, chat,
  other languages) that were never used for tuning. Every request gets a unique tag, so prompt caches and repeated answers
  cannot help. Speed = tokens after the first / time from the first to the last token, timed on the Spark itself. Median per
  kind; compare builds within a round.
- **Prompt reading:** `bench/pf.py` (fresh log-style prompts, 4-token answers, timed at the first token).
- **Many users:** `bench/users.py URL MODEL 1 8 16 64` sends N different prompts at once; total = all tokens / wall time.
- **Quality:** `quality/kl.sh` (KL and top-1 against the BF16 model on wikitext-2), plus GSM8K and MMLU-Pro.
- **Release checks:** `bench/greedy_text.py` (greedy answers to 22 held-out prompts, compared across restarts or builds) and
  `bench/drafter_identity.sh` (the same with the drafter on and off).
- Single-prompt tests that repeat one prompt (like sparkDash) read higher than ours.

## Images

Images are on (`"vision": "dynamic"`, added 9 Dec): send them as OpenAI `image_url` parts (base64 or a URL). The encoder holds
no memory at rest and borrows room only while it reads a picture. Measured on one Spark, vision on vs off, arms off/on/off/on:
- Text speed unchanged (greedy code 180-188 vs 178-187 tok/s, prose 103-104 vs 106), about 1 GB more RAM in use, greedy text
  identical (22/22).
- `bench/imgtest.py` (pictures with known answers: a code written in the image, three shapes and colours in order, counting
  7 dots, a bar chart, a table, a description, and the same picture after a 199,591-token prompt): **7/7 correct**. Small
  pictures answer in about 0.5 s; the long one in 32 s.

Details: [results/2026-12-09/vision](results/2026-12-09/vision/). Set `"vision": "off"` for text only.

## Many users

Basalt runs one model copy and its DFlash2 path does not batch well. For several users on one Spark, use
[qwen4-be-spark-multi](https://github.com/Blackwellboy/qwen4-be-spark-multi): Hibana with our
[NVFP4 weights](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4), 70 tok/s per user at 4 users and 60 at 8. Use Basalt for one user.

## Notes

- **Heat and memory on long runs.** Long or busy runs heat the Spark: ours reached 85-92 °C under sustained load in a warm
  room. We stop runs above 88 °C; keep air moving around the box. Prompts near 230K tokens occasionally stalled for ~25 s
  when free RAM was down to ~1 GB (page cache from reading the model file); dropping the page cache once the server is up
  removed it: `sync; echo 1 | sudo tee /proc/sys/vm/drop_caches`. Keep 10+ GB of RAM free. One user has reported hard
  freezes at 78K-219K tokens with the GPU at ~90 °C; if that happens, lower `max-context` (e.g. 131072), improve cooling,
  and please send us the kernel log (`journalctl -k -b -1`) and Basalt's `engine.log`.
- At long prompts, greedy output with a drafter on can differ from no-drafter output after some hundred characters (also in
  unmodified Basalt); short prompts match exactly.

## Credits

Blackwell Edition is BlackwellBoy's own build name, not an NVIDIA or Qwen release. Weights:
[BlackwellBoy/Qwen4-35B-A3B-BE-Spark](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-Spark) (Spark packs),
from [BlackwellBoy/Qwen4-35B-A3B-BE](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE). Thanks to:
- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B (Apache-2.0).
- [p-e-w](https://github.com/p-e-w/heretic) for Heretic, and davetha for published trials.
- [jesdga95](https://github.com/jesdga95/basalt) and the Basalt authors (MIT).
- [Maxrio9](https://github.com/Maxrio9) and Nipale-ai for the GB10 kernel work.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for the DFlash2 drafter.
- NVIDIA Model Optimizer (NVFP4), llama.cpp (BF16 reference and importance tooling), and the GPTQ authors (Frantar et al.).

Scripts in this repo: Apache-2.0 (`LICENSE`). Patches: MIT, like Basalt.
