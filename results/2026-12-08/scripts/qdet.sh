#!/bin/bash
# Quick determinism check: one server, the 22 held-out prompts twice (a1 a2), plus six.py speed. usage: qdet.sh NAME TREE PACK ['extra engine keys']
NAME=$1; TREE=$2; PACK=$3; EXTRA=${4:-}; RB=$HOME/rb; OUT=$RB/qdet/$NAME; mkdir -p $OUT; PORT=8098; URL=http://127.0.0.1:$PORT
PY=$RB/rel/.venv/bin/python3; B=$RB/bench
temp(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
setsid $RB/scripts/rbserve.sh $TREE $PACK $PORT "$EXTRA" > $OUT/serve.log 2>&1 < /dev/null & SP=$!
down(){ kill -TERM -- -$SP 2>/dev/null; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done; kill -KILL -- -$SP 2>/dev/null
  for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done; }
trap 'down; exit 1' INT TERM
for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break; kill -0 $SP 2>/dev/null || { echo "$NAME serve died"; exit 1; }; sleep 5; done
cd $B
for r in a1 a2; do [ "$(temp)" -gt 85 ] && { echo "$NAME HOT"; down; exit 1; }; $PY greedy_text.py $URL qwen4 $OUT/$r.json > /dev/null; done
$PY $RB/scripts/six.py $URL $NAME >> $OUT/six.jsonl
down
echo "$NAME $($PY greedy_text.py --cmp $OUT/a1.json $OUT/a2.json | tail -1) $(tail -1 $OUT/six.jsonl)"
