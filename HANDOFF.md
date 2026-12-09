# Handoff for Aaron's agent

Written 9 Dec 2026, 10:47pm AEDT, when Aaron's Claude usage ran out. The master handoff (private) lives in
Blackwellboy/qwen4-dense-weight-quant, branch `findings`, HANDOFF.md. Read it first if you have access.

## What this repo is
The public one-Spark, one-user recipe: upstream Basalt `1a2f6c94` + patches 0001-0004 (0004 = DFlash2 drafter in NVFP4), the BE-Spark pack with the DFlash2 drafter built in, vision on (`"vision": "dynamic"`). Model: HF BlackwellBoy/Qwen4-35B-A3B-BE-Spark.

## Current state
- main `6d9b5b3` is current and is what ships. About 179 tok/s code one user.
- Basalt v0.7.2 was tested 9 Dec and did **not** win (prompt reading +5%, writing -2-3%; its DMTP drafter is worse than DFlash2). Recipe unchanged.
- DFlash2 + prompt-lookup second drafter: already on by default in Basalt (`suffix-draft` 3); +5% on copy-heavy edits, nothing on prose. Keep the default.
- The uncensoring edit may switch from our Heretic s6t149 edit to Spellbreaker's (benthecarman, MIT): it passed the MMLU gate, but **nothing is published until a DeepSWE coding check of it holds up** (running overnight 9-10 Dec). If it lands, this repo's packs, credits and numbers get updated.

## Open PRs
None.

## What's running
Nothing from this repo. The maintainer's own Sparks run the benchmarks.

## Next steps
1. If the Spellbreaker DeepSWE check passes and Aaron says go: rebuild the pack (GPTQ H2 recipe, calibration from the new model's own answers), re-check DFlash2 acceptance, update the HF card and this README.
2. Remaining speed lead: cheaper wide verify windows (tile_min, grouped kernels) for copy-heavy work.
3. Only change the recipe if a build wins on both prompt reading and writing.

## Rules
- Nothing new goes public (repo changes, Hugging Face uploads, posts) without the owner's explicit yes.
- Quote measured numbers only, and say how they were measured. No refusal figures on public cards.
- No weights, secrets, private hostnames, IPs or home paths in this repo.
- Measure every change the same way: KL / top-1 against our own BF16, and one-user tok/s on held-out prompts (2+ rounds).
- Hardware: stop any job if a Spark goes over 88 °C; keep the 2,000 MHz clock cap until cooling is fixed.
