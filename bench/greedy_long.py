#!/usr/bin/env python3
"""Greedy answers after long fixed prompts (seeded, so every server gets the same bytes), for an exact text comparison.
The prompt read goes through several prefill chunks, so the answer depends on every prompt-path kernel.
usage: greedy_long.py URL MODEL OUT.json [SIZE_K ...]     (default sizes 8 30 100; 300 tokens each, thinking off)
       greedy_long.py --cmp A.json B.json"""
import json, random, sys, urllib.request
W = ("system memory kernel cache vector tensor router expert latency bandwidth scheduler packet buffer stream thread "
     "compiler register pipeline shader branch queue socket driver firmware module sensor signal matrix gradient").split()
QS = ["List the value= numbers of entries 0 to 25 in order, one per line, then say which of them is largest.",
      "Which words appear most often in the log? Give the top five with rough counts, then write a short story using them."]
def prompt(k, seed, q):
    r = random.Random(seed)
    lines = [f"[log {seed:08x}] entry {i}: " + " ".join(r.choice(W) for _ in range(14)) + f" value={r.randint(0,99999)}." for i in range(int(k * 1000 / 26))]
    return "\n".join(lines) + "\n\n" + q
def ask(url, model, p):
    b = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600) as f:
        d = json.load(f); return {"text": d["choices"][0]["message"].get("content") or "", "prompt_tokens": d.get("usage", {}).get("prompt_tokens")}
if __name__ == "__main__":
    if sys.argv[1] == "--cmp":
        a, b = (json.load(open(p)) for p in sys.argv[2:4]); same = sum(a[k]["text"] == b.get(k, {}).get("text") for k in a)
        for k in a:
            if a[k]["text"] != b.get(k, {}).get("text"): print("DIFF", k)
        print(json.dumps({"identical": same, "of": len(a)})); sys.exit(0 if same == len(a) else 1)
    url, model, out = sys.argv[1:4]; sizes = [int(x) for x in sys.argv[4:]] or [8, 30, 100]
    res = {}
    for k in sizes:
        for qi, q in enumerate(QS):
            res[f"{k}k/q{qi}"] = ask(url, model, prompt(k, 1000 * k + qi, q))
    json.dump(res, open(out, "w"), indent=1); print(f"saved {len(res)} answers to {out}")
