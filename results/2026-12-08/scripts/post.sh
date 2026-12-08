#!/bin/bash
# After the A/B on spark-worker: KL (R, N), quality (N; UR leftover; U GSM8K to 200), needles (N), soak (N).
RB=$HOME/rb; OUT=$RB/post; mkdir -p $OUT/qual; PORT=8095; URL=http://127.0.0.1:$PORT; PY=$RB/rel/.venv/bin/python3; B=$RB/bench
KLBASE=$HOME/qs/ours-bf16-wiki32.kld; SRC=$RB/rel/src
log(){ echo "$(date '+%F %T') $*" | tee -a $OUT/post.log; }
temp(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
heat(){ local t=$(temp); if [ "$t" -gt 85 ]; then log "HOT $t, pausing"; down; while [ "$(temp)" -ge 78 ]; do sleep 20; done; log "cooled"; return 1; fi; }
SP=
down(){ [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SP 2>/dev/null; SP=; sleep 5; for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done; }
args(){ case $1 in
    R)  A=("$RB/rel" "$RB/packs/gptq.basalt" "\"resident-experts\": true, \"exp\": \"q80p_2048=1\"") ;;
    N)  A=("$RB/rb" "$RB/packs/H2.basalt" "\"exp\": \"dec_gguf=1,head_q8=1,tile_min=9\"") ;;
    UR) A=("$RB/up" "$RB/packs/gptq.basalt" "") ;;
    U)  A=("$RB/up" "$RB/packs/BE-up.basalt" "") ;;
    J)  A=("$RB/up" "$RB/packs/J.basalt" "") ;;
  esac; }
up(){ down; args $1; setsid $RB/scripts/rbserve.sh "${A[0]}" "${A[1]}" $PORT "${A[2]}" > $OUT/serve-$1-$2.log 2>&1 < /dev/null & SP=$!; sleep 3
  for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break
    kill -0 $SP 2>/dev/null || { log "serve $1 died"; return 1; }; sleep 5; done; log "up $1 $2"; }
trap 'down; exit 1' INT TERM
for ph in ${PHASES:-qualN needleN soakN qualUR gsmU gsmJ}; do heat $ph || true
  case $ph in
    klN|klR) a=${ph#kl}; args $a; [ $a = N ] && X="--exp dec_gguf=1,head_q8=1,tile_min=9" || X="--exp q80p_2048=1"
       (cd ${A[0]} && LD_LIBRARY_PATH=/usr/local/cuda-13.0/targets/sbsa-linux/lib $PY tools/ppl_gate.py --model ${A[1]} --architecture qwen4exp \
         --base $KLBASE --out $OUT/kl-$a --chunks 32 --t 3 --kv int8 $X --max-context 8192 --prompt-cache 0 > $OUT/kl-$a.txt 2>&1); log "$ph done";;
    qualN|qualUR) a=${ph#qual}; up $a qual || continue
       for t in mmlupro gsm8k; do QOUT=$OUT/qual QURL=$URL QN=200 $PY $B/qual/qual.py $a $t 4 >> $OUT/qual.log 2>&1; done; down; log "$ph done";;
    gsmU|gsmJ) a=${ph#gsm}; up $a gsm || continue; QOUT=$OUT/qual QURL=$URL QN=200 $PY $B/qual/qual.py $a gsm8k 4 >> $OUT/qual.log 2>&1; down; log "$ph done";;
    needleN) up N needle || continue
       for t in 128000 240000; do for r in 1 2; do heat needle || break; $PY $B/needle.py $URL qwen4 $SRC $t 2>>$OUT/err.log | sed "s/^{/{\"target\": $t, /" >> $OUT/needle.jsonl; done; done; down; log "$ph done";;
    soakN) up N soak || continue; $PY $RB/scripts/soak.py $URL qwen4 $SRC $OUT/soak ${SOAKH:-1.5} --max-temp 86 \
         --serve-cmd "$RB/scripts/rbserve.sh ${A[0]} ${A[1]} $PORT '${A[2]}'" > $OUT/soak.out 2>&1; down
       P=$(ss -ltnp | grep ":$PORT " | grep -o "pid=[0-9]*" | head -1 | cut -d= -f2)   # a server soak.py restarted
       [ -n "$P" ] && { G=$(ps -o pgid= -p $P | tr -d " "); kill -TERM -- -$G; sleep 20; kill -KILL -- -$G 2>/dev/null; }
       log "$ph done";;
  esac; done
down; log POST_DONE
