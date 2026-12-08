#!/bin/bash
# Decode profile of one arm: nsys kernel sums over 6 greedy one-user requests (400 tokens, thinking off), plus the
# server's own per-request lines. usage: dprof.sh NAME TREE PACK ['extra engine keys']
NAME=$1; TREE=$2; PACK=$3; EXTRA=${4:-}; RB=$HOME/rb; OUT=$RB/prof; mkdir -p $OUT; PORT=8096; URL=http://127.0.0.1:$PORT
PY=$RB/rel/.venv/bin/python3
BASALT_BIN= setsid nsys launch --session-new=dp$NAME --trace=cuda --cuda-graph-trace=node $RB/scripts/rbserve.sh $TREE $PACK $PORT "$EXTRA" > $OUT/serve-$NAME.log 2>&1 < /dev/null & SP=$!
for i in $(seq 240); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break; kill -0 $SP 2>/dev/null || { echo "$NAME died"; exit 1; }; sleep 5; done
$PY $RB/scripts/six.py $URL warm > /dev/null
nsys start --session=dp$NAME -o $OUT/dp-$NAME --force-overwrite=true
$PY $RB/scripts/six.py $URL $NAME | tee -a $OUT/six.jsonl
nsys stop --session=dp$NAME
kill -TERM -- -$SP; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done; kill -KILL -- -$SP 2>/dev/null
for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done
nsys stats --report cuda_gpu_kern_sum --format csv -o $OUT/kern-$NAME $OUT/dp-$NAME.nsys-rep > /dev/null 2>&1
echo "$NAME done"
