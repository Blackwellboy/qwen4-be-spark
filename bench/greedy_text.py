#!/usr/bin/env python3
"""Greedy answers to the 22 held-out prompts, saved for an exact text comparison between two servers.
usage: greedy_text.py URL MODEL OUT.json            save (thinking off, temperature 0, 400 tokens, fixed tags)
       greedy_text.py --cmp A.json B.json           compare: identical count, first differing character of the others"""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heldout_prompts import Q
from prompts import ref

def ask(url, model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 400, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as f:
        return json.load(f)["choices"][0]["message"].get("content") or ""

if __name__ == "__main__":
    if sys.argv[1] == "--cmp":
        a, b = (json.load(open(p)) for p in sys.argv[2:4]); same = 0
        for k in a:
            if a[k] == b.get(k): same += 1; continue
            i = next((j for j, (x, y) in enumerate(zip(a[k], b.get(k, ""))) if x != y), min(len(a[k]), len(b.get(k, ""))))
            print(f"DIFF {k} at char {i}: {a[k][max(0, i - 40):i + 40]!r} | {b.get(k, '')[max(0, i - 40):i + 40]!r}")
        print(json.dumps({"identical": same, "of": len(a)})); sys.exit(0 if same == len(a) else 1)
    url, model, out = sys.argv[1:4]
    res = {f"{kind}/{i}": ask(url, model, ref("greedy-text", kind, i) + q) for kind, qs in Q.items() for i, q in enumerate(qs)}
    json.dump(res, open(out, "w"), indent=1); print(f"saved {len(res)} answers to {out}")
