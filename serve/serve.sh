#!/usr/bin/env bash
# Start the Spark build. usage: serve/serve.sh /path/to/Qwen4-35B-A3B-BE-Spark-H2.basalt [port]
set -euo pipefail
PACK="$(readlink -f "${1:?path to the .basalt file}")"; PORT="${2:-8080}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"; BIN="${BASALT_BIN:-$HERE/basalt/bin/basalt}"
[ -x "$BIN" ] || { echo "basalt binary not found at $BIN (run ./build.sh, or set BASALT_BIN)"; exit 1; }
[ "$(cat /proc/sys/vm/compaction_proactiveness)" = 0 ] || echo "note: vm.compaction_proactiveness is not 0; see host/tune-host.sh"
CFG="$(mktemp --suffix=.json)"
trap 'rm -f "$CFG"' EXIT
python3 - "$HERE/serve/spark.json" "$PACK" "$PORT" > "$CFG" <<'PYTHON'
import json, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
port = int(sys.argv[3])
if not 1 <= port <= 65535:
    sys.exit("port must be in 1..65535")
cfg["models"][0]["model"] = sys.argv[2]
cfg["server"]["port"] = port
json.dump(cfg, sys.stdout)
PYTHON
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
[ -d "$HERE/.venv" ] && export PATH="$HERE/.venv/bin:$PATH"
exec "$BIN" serve --config "$CFG"
