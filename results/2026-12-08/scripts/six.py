#!/usr/bin/env python3
"""Six fixed greedy one-user requests (2 code, 2 prose, 2 chat; 400 tokens, thinking off). usage: six.py URL NAME
Prints one JSON line: per-request tokens and writing speed, and the wall time of the whole set."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.expanduser("~/rb/bench"))
from heldout_prompts import Q
url, name = sys.argv[1], sys.argv[2]
def one(prompt):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": 400, "stream": True, "temperature": 0,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    first = last = None; n = 0
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            if not line.startswith(b"data: ") or b"[DONE]" in line: continue
            d = json.loads(line[6:])
            if d.get("usage"): n = d["usage"]["completion_tokens"]
            for c in d.get("choices", []):
                if c["delta"].get("content"): last = time.perf_counter(); first = first or last
    return n, round((n - 1) / (last - first), 1) if last and last > first else None
t0 = time.time(); res = []
for kind in ("code", "prose", "chat"):
    for q in Q[kind][:2]: res.append((kind,) + one(q))
print(json.dumps({"name": name, "wall": round(time.time() - t0, 2), "req": res}), flush=True)
