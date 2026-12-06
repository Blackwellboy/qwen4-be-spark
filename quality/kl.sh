#!/usr/bin/env bash
# KL divergence of a build against the BF16 model, on wikitext-2 (32 chunks of 512 tokens).
# Step 1 (once, CPU is fine): the BF16 reference logits with llama.cpp.
#   llama-perplexity -m qwen4-be-bf16.gguf -f wiki.test.raw -c 512 --chunks 32 -b 512 --kl-divergence-base bf16-wiki32.kld
# Step 2: score the .basalt build against it with Basalt's own gate (int8 KV, the Spark decode path):
#   python3 basalt/tools/ppl_gate.py --model BUILD.basalt --base bf16-wiki32.kld --chunks 32 --out rows.tsv
# Our results are in results.txt (first block Q6_K, second Q4_K).
echo "see the comments in this file"; exit 0
