#!/bin/bash
# Release vs the rebase candidate on one Spark (spark-worker), interleaved. Arms:
#   R  release binary (fb5945a32 + 0001-0010) + release GPTQ pack, serve/spark.json settings
#   N  upstream 1a2f6c94 + rebase patches + pack H2, --exp dec_gguf=1,head_q8=1,tile_min=9
# per arm and round: greedy_text (22 held-out), pf.py 13+52 (2 runs each), oneuser greedy 1 round, oneuser sampled 1 round
RB=$HOME/rb; OUT=$RB/ab-${TAG:-1}; mkdir -p $OUT; PORT=8095; URL=http://127.0.0.1:$PORT; PY=$RB/rel/.venv/bin/python3; B=$RB/bench
log(){ echo "$(date '+%F %T') $*" | tee -a $OUT/ab.log; }
temp(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
heat(){ local t=$(temp); echo "{\"t\": \"$(date +%T)\", \"at\": \"$1\", \"temp\": $t}" >> $OUT/temps.jsonl
  if [ "$t" -gt 85 ]; then log "HOT $t > 85, pausing"; down; while [ "$(temp)" -ge 78 ]; do sleep 20; done; log "cooled to $(temp)"; return 1; fi; }
SP=
down(){ [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SP 2>/dev/null; SP=; sleep 5; for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done; }
args(){ case $1 in
    R) A=("$RB/rel" "$RB/packs/gptq.basalt" "\"resident-experts\": true, \"exp\": \"q80p_2048=1\"") ;;
    N) A=("$RB/rb" "$RB/packs/H2.basalt" "\"exp\": \"dec_gguf=1,head_q8=1,tile_min=9\"") ;;
    U) A=("$RB/up" "$RB/packs/BE-up.basalt" "") ;;
  esac; }
up(){ down; local t0=$(date +%s); args $1; setsid $RB/scripts/rbserve.sh "${A[0]}" "${A[1]}" $PORT "${A[2]}" > $OUT/serve-$1-$2.log 2>&1 < /dev/null & SP=$!
  sleep 3; grep -q "port .* is in use" $OUT/serve-$1-$2.log && { log "port busy"; exit 1; }
  for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break
    kill -0 $SP 2>/dev/null || { log "serve $1 died"; return 1; }; sleep 5; done; log "up $1 ($2) after $(( $(date +%s) - t0 )) s"; }
trap 'down; exit 1' INT TERM
cd $B
IFS="|" read -r -a ORD <<< "${ORDER:-R N|N R|R N}"
r=0; for o in "${ORD[@]}"; do r=$((r+1)); for a in $o; do heat "before $a r$r"; up $a r$r || continue
    $PY greedy_text.py $URL qwen4 $OUT/text-$a-r$r.json >> $OUT/ab.log 2>&1
    heat "$a r$r pf" || continue; $PY pf.py $URL qwen4 $a-r$r $OUT/pf.jsonl ${SIZES:-13 52} >> $OUT/ab.log 2>&1
    heat "$a r$r greedy" || continue; $PY oneuser.py $URL qwen4 --mode greedy --rounds 1 2>>$OUT/err.log | tail -1 | sed "s/^{/{\"arm\": \"$a\", \"round\": $r, /" >> $OUT/oneuser.jsonl
    heat "$a r$r sampled" || continue; $PY oneuser.py $URL qwen4 --mode sampled --rounds 1 2>>$OUT/err.log | tail -1 | sed "s/^{/{\"arm\": \"$a\", \"round\": $r, /" >> $OUT/oneuser.jsonl
    log "arm $a round $r done"; done; done
down; heat end; log AB_DONE
