#!/usr/bin/env python3
"""One-user speed on held-out prompts against any OpenAI-compatible server.
usage: oneuser.py URL MODEL [--mode greedy|sampled] [--think] [--rounds N] [--tokens 400]
Every request carries a unique tag, so prompt caches cannot help. Reports median writing speed (tokens after the first,
divided by the time from the first to the last token) per kind: code, prose, chat, other languages."""
import argparse, json, os, statistics as st, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heldout_prompts import Q
from prompts import ref

def stream(url, model, prompt, tokens, extra):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "stream": True,
            "stream_options": {"include_usage": True}, **extra}
    first = last = None; n = 0
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            if not line.startswith(b"data: ") or b"[DONE]" in line: continue
            d = json.loads(line[6:])
            if d.get("usage"): n = d["usage"]["completion_tokens"]
            for c in d.get("choices", []):
                t = c["delta"].get("content") or c["delta"].get("reasoning_content") or c["delta"].get("reasoning")
                if t: last = time.perf_counter(); first = first or last
    return (n - 1) / (last - first) if n > 8 and last and last > first else None

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("url"); a.add_argument("model")
    a.add_argument("--mode", default="greedy", choices=["greedy", "sampled"]); a.add_argument("--think", action="store_true")
    a.add_argument("--rounds", type=int, default=2); a.add_argument("--tokens", type=int, default=400); o = a.parse_args()
    extra = {"temperature": 0} if o.mode == "greedy" else {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    extra["chat_template_kwargs"] = {"enable_thinking": o.think, **({} if o.think else {"reasoning_effort": "off"})}
    stream(o.url, o.model, ref("warm", time.time()) + "Write one sentence about the sea.", 60, extra)
    out = {}
    for kind, qs in Q.items():
        v = [stream(o.url, o.model, ref(kind, r, i, time.time()) + q, o.tokens, extra) for r in range(o.rounds) for i, q in enumerate(qs)]
        out[kind] = round(st.median([x for x in v if x]), 1); print(f"{kind:6s} {out[kind]} tok/s", flush=True)
    print(json.dumps({"mode": o.mode, "think": o.think, **out}))
