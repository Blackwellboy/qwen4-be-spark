#!/bin/bash
# extra needle runs on N after the second A/B
RB=$HOME/rb; cd $RB; until grep -q AB2_DONE ab2.out 2>/dev/null; do sleep 60; done; sleep 30
PORT=8095; URL=http://127.0.0.1:$PORT; PY=$RB/rel/.venv/bin/python3
setsid $RB/scripts/rbserve.sh $RB/rb $RB/packs/H2.basalt $PORT "\"exp\": \"dec_gguf=1,head_q8=1,tile_min=9\"" > post/serve-N-needle2.log 2>&1 < /dev/null & SP=$!
for j in $(seq 720); do curl -sf -m 600 $URL/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}" >/dev/null && break; sleep 5; done
for t in 128000 128000 128000 236000 236000 236000; do
  while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)" -gt 84 ]; do sleep 20; done
  $PY bench/needle.py $URL qwen4 $RB/rel/src $t 2>>post/err.log | sed "s/^{/{\"target\": $t, \"extra\": true, /" >> post/needle.jsonl; done
kill -TERM -- -$SP; sleep 20; kill -KILL -- -$SP 2>/dev/null; echo NEEDLES2_DONE
