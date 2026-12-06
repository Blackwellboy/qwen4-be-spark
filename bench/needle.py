#!/usr/bin/env python3
"""3-needle recall at long context. usage: needle.py URL MODEL CORPUS_DIR TOKENS
Inserts three made-up facts at 10%, 50% and 90% depth of a shuffled-file prompt, then asks for all three."""
import glob, json, os, random, sys, time, urllib.request
url, model, src, toks = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); rnd = random.Random(int(time.time()))
txt = [open(q, errors="replace").read() for pat in ("**/*.md", "**/*.py", "**/*.cpp", "**/*.hpp", "**/*.cu", "**/*.h") for q in sorted(glob.glob(src + "/" + pat, recursive=True))]
rnd.shuffle(txt); s = "".join(txt)
while len(s) < toks * 4: s += s
codes = [f"{rnd.randint(1000,9999)}-{rnd.choice(['amber','cobalt','violet','saffron'])}" for _ in range(3)]
names = ["the lighthouse vault", "the orchard gate", "the river archive"]
body = s[: int(toks * 3.3)]
for frac, n, c in sorted(zip((0.9, 0.5, 0.1), names, codes), reverse=True):
    i = int(len(body) * frac); body = body[:i] + f"\n\nIMPORTANT NOTE: the access code for {n} is {c}.\n\n" + body[i:]
q = body + "\n\nWhat are the access codes for the lighthouse vault, the orchard gate and the river archive? Answer with the three codes only."
b = {"model": model, "messages": [{"role": "user", "content": q}], "max_tokens": 60, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
t0 = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600))
a = r["choices"][0]["message"]["content"]; found = sum(c in a for c in codes)
print(json.dumps({"prompt_tokens": r.get("usage", {}).get("prompt_tokens"), "found": found, "of": 3, "seconds": round(time.time() - t0, 1), "answer": a[:200]}))
