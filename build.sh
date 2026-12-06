#!/usr/bin/env bash
# Build Basalt for one DGX Spark (GB10, CUDA 13.0, sm_121) with this repo's patches.
# Upstream: github.com/jesdga95/basalt (MIT) at fb5945a32, plus patches/0001-0009.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
[ -d basalt ] || git clone https://github.com/jesdga95/basalt basalt
cd basalt
git checkout -q fb5945a32
git -c user.name=build -c user.email=build@localhost am -q "$HERE"/patches/*.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build build -j"$(nproc)"
pip install -q -r requirements.txt
echo "built: $HERE/basalt/bin/basalt"
