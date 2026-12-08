#!/bin/bash
# Fresh A/B of patch 0004 (--exp df_fp4=2) on spark-head (no clock cap), public recipe built from scratch.
# Arms B/F in ABBA order x2 (4 rounds each): oneuser greedy + sampled per round; greedy_text per arm; pf once per arm.
set -u
R=~/p4/qwen4-be-spark; OUT=~/p4/ab; mkdir -p $OUT; PORT=8098; URL=http://127.0.0.1:$PORT; PY=$R/.venv/bin/python3
BASE="dec_gguf=1,head_q8=1,tile_min=9"; echo $$ > ~/relv/soak2.pid
temp(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
log(){ echo "$(date '+%F %T') $*" >> $OUT/log; }
SP=; down(){ [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SP 2>/dev/null; SP=; for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done; }
trap 'down; exit 1' INT TERM; trap down EXIT
up(){ while [ "$(temp)" -gt 62 ]; do sleep 20; done; E=$BASE; [ $1 = F ] && E="$BASE,df_fp4=2"
  sed -e "s#/models/Qwen4-35B-A3B-BE-Spark-H2.basalt#$HOME/p4/H2.basalt#" -e "s#\"port\": 8080#\"port\": $PORT#" -e "s#\"exp\": \"[^\"]*\"#\"exp\": \"$E\"#" $R/serve/spark.json > $OUT/cfg-$1.json
  LD_LIBRARY_PATH=/usr/local/cuda-13.0/targets/sbsa-linux/lib PATH=$R/.venv/bin:$PATH setsid $R/basalt/bin/basalt serve --config $OUT/cfg-$1.json > $OUT/serve-$1-$2.log 2>&1 < /dev/null & SP=$!
  for j in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && { log "up $1 $2"; return 0; }; kill -0 $SP 2>/dev/null || break; sleep 5; done; log "FAILED $1 $2"; return 1; }
cd $R/bench; r=0
r=1; for a in F F B B F F B; do r=$((r+1)); up $a $r || { down; continue; }
  [ $r -le 0 ] && { $PY greedy_text.py $URL qwen4 $OUT/text-$a.json >> $OUT/log 2>&1; $PY pf.py $URL qwen4 $a $OUT/pf.jsonl 30 >> $OUT/log 2>&1; }
  for m in greedy sampled; do $PY oneuser.py $URL qwen4 --mode $m --rounds 1 2>>$OUT/err.log | tail -1 | sed "s/^{/{\"arm\": \"$a\", \"round\": $r, \"mode\": \"$m\", \"temp\": $(temp), /" >> $OUT/oneuser.jsonl; done
  down; done
$PY greedy_text.py --cmp $OUT/text-B.json $OUT/text-F.json > $OUT/cmp.txt 2>&1
log DONE
