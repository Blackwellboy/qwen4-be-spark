#!/usr/bin/env bash
# Pack H2 for the upstream-rebase engine: the published GPTQ pack plus, from our BE NVFP4 checkpoint's BF16 tensors,
#  - the dense projections as int8 rows beside the GGUF Q4_K/Q5_K/Q6_K copies (prompts read the int8 rows; decode reads
#    the GGUF blocks with --exp dec_gguf=1),
#  - the head as int8 rows beside the Q8_0 head (the DFlash 2 drafter's top-k reads them; the target's verify head keeps
#    the Q8_0 bit planes with --exp head_q8=1),
#  - the DFlash 2 drafter rounded as upstream stores it (Q8_0 projections).
# The hyper-connections stay the pack's hc8 int8 rows: --hc-fp8 is left out on purpose (the engine refuses hc_fp8 beside
# the dense pool's copy, and with hc_fp8 greedy output changed from run to run on GB10).
# CPU only, ~10 min, ~50 GB free disk. usage: pack/make-h2.sh GPTQ.basalt CHECKPOINT_DIR DRAFTER_DIR OUT.basalt
set -euo pipefail
GPTQ="$1"; CK="$2"; DR="$3"; OUT="$4"
HERE="$(cd "$(dirname "$0")/.." && pwd)"; PY="$HERE/.venv/bin/python3"; CONV="$HERE/basalt/tools/convert/convert.py"
TMP="$OUT.h1"; cp --reflink=auto "$GPTQ" "$TMP"
"$PY" "$CONV" --checkpoint "$CK" --dense-i8 both --into "$TMP" --undo-dir "$OUT.undo" --workers 8
"$PY" "$CONV" --checkpoint "$CK" --splice "$TMP" --head-i8 --drafter "$DR" --out "$OUT" --workers 8
rm -rf "$TMP" "$OUT.undo"; ls -la "$OUT"
