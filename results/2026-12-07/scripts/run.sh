#!/bin/bash
# The driver used for the 7 Dec 2026 runs. usage, from anywhere on the Spark (after ./build.sh):
#   GPTQ=/path/to/Qwen4-35B-A3B-BE-Spark-GPTQ-Q4K-QSA5-DFlash2.basalt results/2026-12-07/scripts/run.sh OUTDIR PHASE...
# Phases: oneuser:gptq users longctx longctx240 needle needle240 kl:gptq maxrun users64 soak:HOURS down
# kl needs the BF16 reference logits in $KLBASE (see quality/kl.sh). Servers start with serve/serve.sh on port 8080
# (setsid; stopped by process-group kill). Use a local copy of the .basalt file, not network storage.
R="$(cd "$(dirname "$0")/../../.." && pwd)"; KLBASE=${KLBASE:-$R/bf16-wiki32.kld}; W=${WORK:-$HOME/basalt-bench-work}; OUT=$1; shift; mkdir -p $OUT; cd $R; URL=http://127.0.0.1:8080
PY=$R/.venv/bin/python3; [ -x $PY ] || PY=python3
log(){ echo "$(date '+%F %T') $*" | tee -a $OUT/drive.log; }
SP=""; CUR=""
up(){ # up NAME PACK [CONFIG-SED]
  [ "$CUR" = "$1" ] && return; down; log "serve $1 $2"
  setsid $R/serve/serve.sh "$2" 8080 > $OUT/serve-$1.log 2>&1 < /dev/null & SP=$!; CUR=$1; local t0=$(date +%s)
  for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break
      kill -0 $SP 2>/dev/null || { log "serve $1 died"; return 1; }; sleep 5; done
  log "up $1 after $(( $(date +%s) - t0 )) s"; }
down(){ [ -n "$SP" ] || return 0; kill -TERM -- -$SP 2>/dev/null; for i in $(seq 30); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SP 2>/dev/null; sleep 5; log "down $CUR"; SP=""; CUR=""; }
trap 'down; exit 1' INT TERM
pack(){ case $1 in gptq) echo $GPTQ;; q4k) echo $Q4K;; q6k) echo $Q6K;; esac; }
for ph in "$@"; do
  case $ph in
    oneuser:*) n=${ph#*:}; up $n $(pack $n) || continue
      for r in 1 2 3 4; do for m in greedy sampled; do
        $PY bench/oneuser.py $URL qwen4 --mode $m --rounds 1 2>>$OUT/err.log | tail -1 | sed "s/^{/{\"pack\": \"$n\", \"round\": $r, /" >> $OUT/oneuser.jsonl; done; done
      log "oneuser $n done";;
    users) up gptq $GPTQ; for r in 1 2; do $PY bench/users.py $URL qwen4 1 8 16 64 2>>$OUT/err.log | sed "s/^{/{\"pack\": \"gptq\", \"session\": $r, /" >> $OUT/users.jsonl; done; log "users done";;
    longctx) up gptq $GPTQ; $PY bench/longctx.py $URL qwen4 $R/basalt/src $OUT/longctx.json 2000 32000 128000 240000 > $OUT/longctx.txt 2>>$OUT/err.log; log "longctx done";;
    needle) up gptq $GPTQ; for t in 32000 128000 240000; do for r in 1 2; do $PY bench/needle.py $URL qwen4 $R/basalt/src $t 2>>$OUT/err.log | sed "s/^{/{\"target\": $t, /" >> $OUT/needle.jsonl; done; done; log "needle done";;
    soak:*) up gptq $GPTQ; h=${ph#*:}; $PY $R/results/2026-12-07/scripts/soak.py $URL qwen4 $R/basalt/src $OUT/soak $h \
        --serve-cmd "$R/serve/serve.sh $GPTQ 8080" > $OUT/soak.out 2>&1; log "soak done";;
    maxrun) # without max-running (watchdog kills at <10 GiB available), then with max-running 8, same prompt sequence
      N=$W/nomax; mkdir -p $N/serve; cp $R/serve/serve.sh $N/serve/; ln -sfn $R/.venv $N/.venv
      sed 's/, "max-running": 8//' $R/serve/spark.json > $N/serve/spark.json; grep -c max-running $N/serve/spark.json
      down; for cfg in nomax max8; do
        if [ $cfg = nomax ]; then S=$N/serve/serve.sh; else S=$R/serve/serve.sh; fi
        log "maxrun $cfg"; BASALT_BIN=$R/basalt/bin/basalt setsid $S $GPTQ 8080 > $OUT/serve-maxrun-$cfg.log 2>&1 < /dev/null & SP=$!; CUR=maxrun-$cfg
        for i in $(seq 720); do curl -sf -m 600 $URL/v1/models >/dev/null && curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
        $PY $R/results/2026-12-07/scripts/maxrun.py $URL qwen4 $R/basalt/src $OUT/maxrun-$cfg.json $SP > $OUT/maxrun-$cfg.txt 2>&1; down; done; log "maxrun done";;
    kl:*) n=${ph#*:}; down; log "kl $n"; (cd $R/basalt && LD_LIBRARY_PATH=/usr/local/cuda-13.0/targets/sbsa-linux/lib $PY tools/ppl_gate.py --model $(pack $n) --architecture qwen4exp \
        --base $KLBASE --out $OUT/kl-$n --chunks 32 --t 3 --kv int8 --exp q80p_2048=1 --max-context 8192 --prompt-cache 0 > $OUT/kl-$n.txt 2>&1); log "kl $n done";;
    users64) # the many-user setting the old 16/64-user numbers used: max-running 64, 64K context (not the shipped config)
      N=$W/mr64; mkdir -p $N/serve; cp $R/serve/serve.sh $N/serve/; ln -sfn $R/.venv $N/.venv
      sed -e 's/"max-running": 8/"max-running": 64/' -e 's/"max-context": 262144/"max-context": 65536/' $R/serve/spark.json > $N/serve/spark.json; cat $N/serve/spark.json >> $OUT/drive.log
      down; log "serve users64"; BASALT_BIN=$R/basalt/bin/basalt setsid $N/serve/serve.sh $GPTQ 8080 > $OUT/serve-users64.log 2>&1 < /dev/null & SP=$!; CUR=users64
      for i in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
      ( while kill -0 $SP 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "$(date +%s) $a" >> $OUT/users64-mem.txt; [ $a -lt 10 ] && { echo "WATCHDOG kill at $a GiB" >> $OUT/users64-mem.txt; kill -KILL -- -$SP; }; sleep 1; done ) &
      for r in 1 2; do $PY bench/users.py $URL qwen4 8 16 64 2>>$OUT/err.log | sed "s/^{/{\"pack\": \"gptq\", \"config\": \"max-running 64, 64K ctx\", \"session\": $r, /" >> $OUT/users64.jsonl; done; down; log "users64 done";;
    longctx240) up gptq $GPTQ; $PY bench/longctx.py $URL qwen4 $R/basalt/src $OUT/longctx-240k.json 264000 > $OUT/longctx-240k.txt 2>>$OUT/err.log; log "longctx240 done";;
    needle240) up gptq $GPTQ; for r in 1 2 3 4; do $PY bench/needle.py $URL qwen4 $R/basalt/src 240000 2>>$OUT/err.log | sed "s/^{/{\"target\": 240000, \"extra\": true, /" >> $OUT/needle.jsonl; done; log "needle240 done";;
    down) down;;
  esac
done
down; log ALL_DONE
