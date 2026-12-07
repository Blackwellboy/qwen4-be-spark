#!/bin/bash
# patch 0012 A/B (spark-node): arms R (release binary) and P (0012 binary); interleaved rounds.
# per arm and round: greedy_text (22 held-out), greedy_long (8/30/100K), pf.py 30K+120K (2 runs each), oneuser greedy 1 round
REL=$HOME/relv/qwen4-be-spark; T=$HOME/pf12/qwen4-be-spark; OUT=$HOME/pf12/ab-${TAG:-1}; mkdir -p $OUT
GPTQ=$HOME/relv/packs/gptq.basalt; PORT=8094; URL=http://127.0.0.1:$PORT; PY=$REL/.venv/bin/python3
B=$HOME/pf12/bench   # greedy_text.py (try/0011), greedy_long.py, pf.py, oneuser.py and their prompt files
log(){ echo "$(date '+%F %T') $*" | tee -a $OUT/ab.log; }
bin(){ case $1 in R) echo $REL/basalt/bin/basalt;; *) echo $T/basalt/bin/basalt;; esac; }
temp(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
heat(){ local t=$(temp); log "temp $t C ($1)"; echo "{\"t\": \"$(date +%T)\", \"at\": \"$1\", \"temp\": $t}" >> $OUT/temps.jsonl
  if [ "$t" -gt 88 ]; then log "HOT $t > 88, pausing"; while [ "$(temp)" -ge 80 ]; do sleep 20; done; log "cooled to $(temp)"; fi; }
SP=
down(){ [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; for i in $(seq 30); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SP 2>/dev/null; SP=; sleep 5; }
up(){ down; local t0=$(date +%s); BASALT_BIN=$(bin $1) setsid $REL/serve/serve.sh $GPTQ $PORT > $OUT/serve-$1-$2.log 2>&1 < /dev/null & SP=$!
  for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break
    kill -0 $SP 2>/dev/null || { log "serve $1 died"; return 1; }; sleep 5; done; log "up $1 ($2) after $(( $(date +%s) - t0 )) s"; }
trap 'down; exit 1' INT TERM
cd $B
IFS="|" read -r -a ORD <<< "${ORDER:-R P|P R|R P}"
r=0; for o in "${ORD[@]}"; do r=$((r+1)); for a in $o; do heat "before $a r$r"; up $a r$r || continue
    $PY greedy_text.py $URL qwen4 $OUT/text-$a-r$r.json >> $OUT/ab.log 2>&1
    $PY greedy_long.py $URL qwen4 $OUT/long-$a-r$r.json >> $OUT/ab.log 2>&1
    heat "$a r$r pf"; $PY pf.py $URL qwen4 $a-r$r $OUT/pf.jsonl ${SIZES:-30 120} >> $OUT/ab.log 2>&1
    heat "$a r$r oneuser"; $PY oneuser.py $URL qwen4 --mode greedy --rounds 1 2>>$OUT/err.log | tail -1 | sed "s/^{/{\"arm\": \"$a\", \"round\": $r, /" >> $OUT/oneuser.jsonl
    grep -h "read in" $OUT/serve-$a-r$r.log | tail -6 >> $OUT/ab.log
    log "arm $a round $r done"; done; done
down; heat end; log AB_DONE
