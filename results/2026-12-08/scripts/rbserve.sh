#!/usr/bin/env bash
# Serve one arm with the release spark.json settings. usage: rbserve.sh TREE PACK PORT ['"key": value, ...' extra engine keys]
# TREE: a Basalt source tree with bin/basalt and .venv (release or upstream build).
set -euo pipefail
TREE="$(readlink -f "$1")"; PACK="$(readlink -f "$2")"; PORT="$3"; EXTRA="${4:-}"
CFG="$(mktemp --suffix=.json)"
cat > "$CFG" <<J
{ "version": 2,
  "models": [{ "alias": "qwen4", "model": "$PACK", "gpu": "0",
               "max-context": 262144, "kv": "int8", "vision": "off", "max-running": 8 }],
  "engine": { "drafter": "dflash2", "ple-io": "ram"${EXTRA:+, $EXTRA} },
  "server": { "host": "127.0.0.1", "port": $PORT } }
J
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
export PATH="$TREE/.venv/bin:/usr/local/cuda/bin:$PATH"
exec "$TREE/bin/basalt" serve --config "$CFG"
