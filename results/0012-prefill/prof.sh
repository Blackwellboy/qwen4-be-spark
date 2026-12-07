#!/bin/bash
# prof.sh ARM: nsys kernel summary of one fresh ~123K prompt read on the given binary (release R / 0012 P)
A=$1; cd ~/pf12/nsys
[ "$A" = R ] && BIN=$HOME/relv/qwen4-be-spark/basalt/bin/basalt || BIN=$HOME/pf12/qwen4-be-spark/basalt/bin/basalt
BASALT_BIN=$BIN setsid nsys launch --session-new=p12$A --trace=cuda,nvtx --cuda-graph-trace=node ~/relv/qwen4-be-spark/serve/serve.sh ~/relv/packs/gptq.basalt 8094 > serve-$A.log 2>&1 < /dev/null & SP=$!
for i in $(seq 120); do curl -sf -m 600 http://127.0.0.1:8094/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && break; sleep 5; done
PY=~/relv/qwen4-be-spark/.venv/bin/python3
$PY ~/pf12/bench/pf.py http://127.0.0.1:8094 qwen4 warm-$A warm.jsonl 4 >/dev/null 2>&1   # warm-up + two 4K reads
nsys start --session=p12$A -o ~/pf12/nsys/p12-$A --force-overwrite=true
cat > one.py <<'PY'
import sys; sys.argv=["pf","http://127.0.0.1:8094","qwen4","prof-"+sys.argv[1],"/home/headchef/pf12/nsys/prof.jsonl"]
exec(open("/home/headchef/pf12/bench/pf.py").read().replace("run(1)\nfor k in sizes:\n    for rep in range(2):","for k in [52]:\n    for rep in range(1):"))
PY
$PY one.py $A
nsys stop --session=p12$A
kill -TERM -- -$SP; for i in $(seq 40); do kill -0 -- -$SP 2>/dev/null || break; sleep 1; done; kill -KILL -- -$SP 2>/dev/null
nsys stats --report cuda_gpu_kern_sum --format csv -o ~/pf12/nsys/kern-$A ~/pf12/nsys/p12-$A.nsys-rep > /dev/null 2>&1
ls ~/pf12/nsys
