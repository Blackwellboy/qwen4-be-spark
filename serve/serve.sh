#!/usr/bin/env bash
# Start the Spark build. usage: serve/serve.sh /path/to/Qwen4-35B-A3B-BE-Spark-GPTQ-Q4K-QSA5-DFlash2.basalt [port]
set -euo pipefail
PACK="$(readlink -f "${1:?path to the .basalt file}")"; PORT="${2:-8080}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"; BIN="${BASALT_BIN:-$HERE/basalt/bin/basalt}"
[ -x "$BIN" ] || { echo "basalt binary not found at $BIN (run ./build.sh, or set BASALT_BIN)"; exit 1; }
[ "$(cat /proc/sys/vm/compaction_proactiveness)" = 0 ] || echo "note: vm.compaction_proactiveness is not 0; see host/tune-host.sh"
CFG="$(mktemp --suffix=.json)"
sed -e "s#/models/Qwen4-35B-A3B-BE-Spark-GPTQ-Q4K-QSA5-DFlash2.basalt#$PACK#" -e "s#\"port\": 8080#\"port\": $PORT#" "$HERE/serve/spark.json" > "$CFG"
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
[ -d "$HERE/.venv" ] && export PATH="$HERE/.venv/bin:$PATH"
exec "$BIN" serve --config "$CFG"
