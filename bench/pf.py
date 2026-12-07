#!/usr/bin/env python3
"""Cold prefill speed: fresh unique long prompts, 4-token answers. usage: pf.py URL MODEL NAME OUT.jsonl SIZE_K... (2 runs each)"""
import json, sys, time, uuid, random, urllib.request
url, model, name, out = sys.argv[1:5]; sizes = [int(x) for x in sys.argv[5:]]
W = ("system memory kernel cache vector tensor router expert latency bandwidth scheduler packet buffer stream thread "
     "compiler register pipeline shader branch queue socket driver firmware module sensor signal matrix gradient").split()
def prompt(k):
    r = random.Random(uuid.uuid4().int); rid = uuid.uuid4().hex
    lines = [f"[log {rid}] entry {i}: " + " ".join(r.choice(W) for _ in range(14)) + f" value={r.randint(0,99999)}." for i in range(int(k * 1000 / 26))]
    return "\n".join(lines) + "\n\nHow many entries are there? Answer with one number."
def run(k):
    b = {"model": model, "messages": [{"role": "user", "content": prompt(k)}], "max_tokens": 4, "temperature": 0, "stream": True,
         "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter(); tf = None; n = 0
    with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600) as f:
        for l in f:
            if not l.startswith(b"data: ") or b"[DONE]" in l: continue
            d = json.loads(l[6:])
            if d.get("usage"): n = d["usage"]["prompt_tokens"]
            if tf is None and any((c.get("delta") or {}).get("content") for c in d.get("choices", [])): tf = time.perf_counter()
    ttft = (tf or time.perf_counter()) - t0
    return n, ttft
run(1)
for k in sizes:
    for rep in range(2):
        n, t = run(k); row = {"name": name, "k": k, "prompt_tokens": n, "ttft_s": round(t, 2), "prefill_tok_s": round(n / t)}
        open(out, "a").write(json.dumps(row) + "\n"); print(row, flush=True)
