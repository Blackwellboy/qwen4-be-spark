#!/usr/bin/env bash
# Build Basalt for one DGX Spark (GB10, CUDA 13.0, sm_121) with this repo's patches.
# Upstream: github.com/jesdga95/basalt (MIT) at fb5945a32, plus patches/0001-0010 and 0012 (branch try/0012-prefill;
# 0011 is not on this branch; 0012 is on trial, see results/0012-prefill; turn it off at run time with BASALT_P12_COMBINE=0).
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
[ -d basalt ] || git clone https://github.com/jesdga95/basalt basalt
cd basalt
git am --abort 2>/dev/null || true
git checkout -q -f fb5945a32
git -c user.name=build -c user.email=build@localhost am -q "$HERE"/patches/*.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build build -j"$(nproc)"
python3 -m venv "$HERE/.venv" && "$HERE/.venv/bin/pip" install -q -r requirements.txt   # venv: Ubuntu 24.04 blocks system pip (PEP 668)
echo "built: $HERE/basalt/bin/basalt"
