#!/usr/bin/env python3
"""Writing speed against prompt length, with a fresh prompt every request.
usage: longctx.py URL MODEL CORPUS_DIR OUT.json [depths...]     default depths 2000 32000 128000 250000
The prompt is a random tag plus source files from CORPUS_DIR in a shuffled order (a different mix every request), then one
task. Tasks: prose (explain the project), code (write a program using it), story (unrelated to the files: nothing to copy),
table (a JSON list from the files). Thinking off, default sampling, 1,000-token answers, 2 runs per task per depth.
Reports writing speed (tokens after the first / time first->last token) and time to the first word."""
import glob, json, os, random, statistics as st, sys, time, urllib.error, urllib.request
url, model, src, out = sys.argv[1:5]; depths = [int(x) for x in sys.argv[5:]] or [2000, 32000, 128000, 250000]
rnd = random.Random(7); txt = []
for pat in ("**/*.md", "**/*.py", "**/*.cpp", "**/*.hpp", "**/*.cu", "**/*.h"):
    for q in sorted(glob.glob(src + "/" + pat, recursive=True)):
        txt.append(f"\n\n### FILE {q[len(src):]}\n" + open(q, errors="replace").read())
Q = {"prose": "Write a clear 700-word explanation of what the project above does and who would use it.",
     "code": "Write a complete, commented Python program that uses this project's API, with error handling.",
     "story": "Forget the files. Write a 700-word short story about a night shift at a lighthouse.",
     "table": "List 40 files from above as a JSON array of objects with keys path, purpose and language."}

def ask(prompt, mx):
    b = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": mx, "stream": True,
                    "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}).encode()
    t0 = time.perf_counter(); ts = []; u = {}
    with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=3000) as f:
        for l in f:
            if not l.startswith(b"data: ") or l.strip() == b"data: [DONE]": continue
            d = json.loads(l[6:]); u = d.get("usage") or u
            if d.get("choices") and (d["choices"][0].get("delta") or {}).get("content"): ts.append(time.perf_counter())
    n = u.get("completion_tokens", len(ts))
    return {"prompt": u.get("prompt_tokens"), "tokens": n, "first_word_s": round(ts[0] - t0, 2) if ts else None,
            "tok_s": round((n - 1) / (ts[-1] - ts[0]), 1) if len(ts) > 1 and ts[-1] > ts[0] else None}

if not txt:
    sys.exit("no matching corpus files")

def body(chars):
    f = txt[:]; rnd.shuffle(f); s = ""
    while len(s) < chars:
        for x in f:
            s += x
            if len(s) >= chars: break
    return s[:chars]

r = ask(f"[ref {os.urandom(5).hex()}] " + body(300_000) + "\n\nSay OK.", 4); cpt = 300_000 / r["prompt"]; R = []
for depth in depths:
    rows = []
    for rep in range(2):
        for k, q in Q.items():
            try:
                x = ask(f"[ref {os.urandom(5).hex()}] " + body(int((depth - 300) * cpt)) + "\n\n" + q, 1000)
            except urllib.error.HTTPError as exc:
                detail = exc.read(4096).decode("utf-8", "replace").lower()
                if exc.code != 400 or not any(t in detail for t in
                        ("exceeds max_context", "exceeds engine max_ctx", "context_length_exceeded")):
                    raise
                print(f"{depth}: {k} rep {rep + 1} exceeded context", file=sys.stderr)
                continue
            x.update(kind=k, depth=depth); R.append(x); rows.append(x); json.dump(R, open(out, "w"), indent=1)
    v = [x["tok_s"] for x in rows if x["tok_s"]]
    if len(v) != 2 * len(Q):
        print(f"{depth:>7}: incomplete ({len(v)}/{2 * len(Q)} measured), no aggregate", flush=True)
        continue
    print(f"{depth:>7}: prompt {st.median(x['prompt'] for x in rows):.0f}, median {st.median(v):.0f} tok/s (low {min(v):.0f}, high {max(v):.0f}), "
          f"first word {st.median(x['first_word_s'] for x in rows):.1f}s | " +
          ", ".join(f"{k} {st.median([x['tok_s'] for x in rows if x['kind'] == k and x['tok_s']]):.0f}" for k in Q), flush=True)
