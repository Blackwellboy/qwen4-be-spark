#!/bin/bash
# Decode tuning on pack H2: per config, oneuser greedy 1 round; configs interleaved over ROUNDS rounds.
# usage: tune.sh NAME 'exp list' [NAME 'exp list' ...]
RB=$HOME/rb; OUT=$RB/tune; mkdir -p $OUT; PORT=8099; URL=http://127.0.0.1:$PORT; PY=$RB/rel/.venv/bin/python3
temp(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
SP=; down(){ [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SP 2>/dev/null; SP=; sleep 5; for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done; }
trap 'down; exit 1' INT TERM
cd $RB/bench; declare -a N E; while [ $# -gt 0 ]; do N+=("$1"); E+=("$2"); shift 2; done
for r in $(seq ${ROUNDS:-2}); do for i in "${!N[@]}"; do
  while [ "$(temp)" -gt 84 ]; do sleep 20; done
  T=${TREE:-$RB/rb}; P=${PACK:-$RB/packs/H2.basalt}
  setsid $RB/scripts/rbserve.sh $T $P $PORT "\"exp\": \"${E[$i]}\"${XTRA:+, $XTRA}" > $OUT/serve-${N[$i]}-$r.log 2>&1 < /dev/null & SP=$!
  for j in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
  $PY oneuser.py $URL qwen4 --mode greedy --rounds 1 2>/dev/null | tail -1 | sed "s/^{/{\"cfg\": \"${N[$i]}\", \"round\": $r, /" | tee -a $OUT/tune.jsonl
  down; done; done; echo TUNE_DONE
