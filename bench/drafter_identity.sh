#!/bin/bash
# Release check: greedy answers to the 22 held-out prompts must be identical with the drafter on (release config)
# and off (--spec 1: no speculation). usage, from the recipe root after ./build.sh:
#   bench/drafter_identity.sh PACK OUTDIR
# Starts its own servers on port 8080 (setsid; stopped by process-group kill). Prints {"identical": N, "of": 22}.
set -u
R="$(cd "$(dirname "$0")/.." && pwd)"; PACK=$1; OUT=$2; mkdir -p "$OUT"; URL=http://127.0.0.1:8080
PY=$R/.venv/bin/python3; [ -x "$PY" ] || PY=python3
OFF=$OUT/serve-off; mkdir -p "$OFF/serve"; cp "$R/serve/serve.sh" "$OFF/serve/"; ln -sfn "$R/.venv" "$OFF/.venv"; ln -sfn "$R/basalt" "$OFF/basalt"
sed 's/"drafter": "dflash2"/"drafter": "dflash2", "spec": 1/' "$R/serve/spark.json" > "$OFF/serve/spark.json"
grep -q '"spec": 1' "$OFF/serve/spark.json" || { echo "could not add spec 1 to spark.json"; exit 2; }
run() { # run NAME SERVE_SH
  setsid "$2" "$PACK" 8080 > "$OUT/serve-$1.log" 2>&1 < /dev/null & local sp=$!
  for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break
      kill -0 $sp 2>/dev/null || { echo "server $1 died"; return 1; }; sleep 5; done
  "$PY" "$R/bench/greedy_text.py" $URL qwen4 "$OUT/$1.json"
  kill -TERM -- -$sp 2>/dev/null; for i in $(seq 30); do kill -0 -- -$sp 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$sp 2>/dev/null; sleep 5; }
run on "$R/serve/serve.sh" && run off "$OFF/serve/serve.sh" && "$PY" "$R/bench/greedy_text.py" --cmp "$OUT/on.json" "$OUT/off.json"
