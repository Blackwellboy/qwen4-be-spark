#!/bin/bash
# Is greedy output reproducible? 22 held-out prompts: twice in one server (a1 a2), after a restart (b1), drafter off
# twice (c1 c2). usage: detprobe.sh NAME TREE PACK ['extra engine keys']
NAME=$1; TREE=$2; PACK=$3; EXTRA=${4:-}; RB=$HOME/rb; OUT=$RB/det/$NAME; mkdir -p $OUT; PORT=8097; URL=http://127.0.0.1:$PORT
PY=$RB/rel/.venv/bin/python3; B=$RB/bench
temp(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
SP=
down(){ [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SP 2>/dev/null; SP=; sleep 5; for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done; }
up(){ down; setsid $RB/scripts/rbserve.sh $TREE $PACK $PORT "$1" > $OUT/serve-$N.log 2>&1 < /dev/null & SP=$!; sleep 3
  for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break; kill -0 $SP 2>/dev/null || { echo "serve died"; exit 1; }; sleep 5; done; }
run(){ [ "$(temp)" -gt 85 ] && { echo "HOT $(temp)"; down; exit 1; }; $PY greedy_text.py $URL qwen4 $OUT/$1.json > /dev/null; }
trap 'down; exit 1' INT TERM
cd $B
N=a; up "$EXTRA"; run a1; run a2
N=b; up "$EXTRA"; run b1
N=c; up "${EXTRA:+$EXTRA, }\"spec\": 0"; run c1; run c2
down
for p in "a1 a2" "a1 b1" "c1 c2" "a1 c1"; do set -- $p; $PY greedy_text.py --cmp $OUT/$1.json $OUT/$2.json | tail -1 | sed "s/^/$NAME $1 vs $2: /"; done | tee $OUT/summary.txt
