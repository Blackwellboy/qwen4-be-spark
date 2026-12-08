#!/bin/bash
# Pack H (hybrid): the release GPTQ pack (Q4_K GDN / Q5_K QSA dense, Q8_0 head, hc8, our NVFP4 experts) plus, from our
# BE NVFP4 checkpoint's BF16 tensors, the dense projections as int8 rows beside the GGUF copies (prompts read them),
# the head as int8 rows beside the Q8_0 head (the drafter's top-k reads them) (hyper-connections stay the pack's hc8 int8 rows: the engine refuses hc_fp8 beside the dense pool's copy); the DFlash 2
# drafter rounded as upstream stores it. Upstream converter at 1a2f6c94. usage: convH.sh CKPT DRAFTER
set -e
CK=$1; DR=$2; B=$HOME/rebase/basalt; PY=$HOME/rebase/venv/bin/python; P=$HOME/rebase/packs
t(){ echo "$(date +%T) $*"; }
cp --reflink=auto $P/gptq.basalt $P/H1.basalt
t dense-i8-both; nice -n 10 $PY $B/tools/convert/convert.py --checkpoint $CK --dense-i8 both --into $P/H1.basalt --undo-dir $P/undo-H1 --workers 8
t head-hc-drafter; nice -n 10 $PY $B/tools/convert/convert.py --checkpoint $CK --splice $P/H1.basalt --head-i8 --drafter $DR --out $P/H2.basalt --workers 8
rm -f $P/H1.basalt; rm -rf $P/undo-H1
t H2_DONE; ls -la $P
