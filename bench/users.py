#!/usr/bin/env python3
"""Several users at once against any OpenAI-compatible server.
usage: users.py URL MODEL [N ...]       default 1 8 16 64; greedy, thinking off, 400-token answers, unique prompts.
N users = total generated tokens / wall time from the first request sent to the last token received (includes queueing and
first-token wait), median of 2 repeats. Also prints the median per-user writing speed."""
import json, os, statistics as st, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import CODE, PROSE, STRUCT, ref
import urllib.request

def stream(url, model, prompt, tokens=400):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    t0 = time.perf_counter(); first = last = None; n = 0
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            if not line.startswith(b"data: ") or b"[DONE]" in line: continue
            d = json.loads(line[6:])
            if d.get("usage"): n = d["usage"]["completion_tokens"]
            for c in d.get("choices", []):
                t = c["delta"].get("content") or c["delta"].get("reasoning_content") or c["delta"].get("reasoning")
                if t: last = time.perf_counter(); first = first or last
    last = last or time.perf_counter()
    return {"n": n, "t0": t0, "last": last, "tok_s": (n - 1) / (last - first) if n > 8 and first and last > first else None}

if __name__ == "__main__":
    url, model = sys.argv[1:3]; users = [int(x) for x in sys.argv[3:]] or [1, 8, 16, 64]
    P = CODE + PROSE + STRUCT; tag = time.time()
    stream(url, model, ref("warm", tag) + "Write one sentence about the sea.", 60)
    for n in users:
        tot, pu = [], []
        for rep in range(2):
            ps = [ref(tag, n, rep, i) + P[(i * 5 + rep) % len(P)] for i in range(n)]
            with ThreadPoolExecutor(n) as ex: xs = list(ex.map(lambda q: stream(url, model, q), ps))
            tot.append(sum(x["n"] for x in xs) / (max(x["last"] for x in xs) - min(x["t0"] for x in xs)))
            pu.append(st.median(x["tok_s"] for x in xs if x["tok_s"]))
        print(json.dumps({"users": n, "total_tok_s": round(st.median(tot), 1), "per_user_tok_s": round(st.median(pu), 1)}), flush=True)
