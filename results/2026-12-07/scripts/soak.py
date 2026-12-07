#!/usr/bin/env python3
"""Soak test for a Basalt server on one DGX Spark.
usage: soak.py URL MODEL CORPUS_DIR OUT_DIR HOURS [--serve-cmd "serve/serve.sh PACK PORT"] [--max-temp 90]

A continuous mix, every request with a unique tag:
  one user  (code / prose / chat / structured / other languages; greedy or sampled; thinking on or off; 400-1500 tokens)
  8-user bursts (8 different prompts at once, greedy, thinking off, 400 tokens)
  long prompts (8K, 32K, 64K, 128K, 240K tokens of shuffled source files + a task; 240K at least every ~40 minutes)
Logs every request to OUT_DIR/requests.jsonl (time, kind, mode, think, prompt/completion tokens, tok/s, first-token time,
finish reason, error) and every 10 s OUT_DIR/monitor.jsonl (MemAvailable, server RSS, GPU temperature / power /
utilisation). If the GPU passes --max-temp the soak stops and says so. If the server dies, it is logged as a crash and
restarted with --serve-cmd (if given), and the soak goes on."""
import argparse, glob, json, os, random, signal, statistics as st, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "bench"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from heldout_prompts import Q
from prompts import CODE, PROSE, STRUCT, CHAT

a = argparse.ArgumentParser()
a.add_argument("url"); a.add_argument("model"); a.add_argument("corpus"); a.add_argument("out"); a.add_argument("hours", type=float)
a.add_argument("--serve-cmd"); a.add_argument("--max-temp", type=float, default=90.0); o = a.parse_args()
os.makedirs(o.out, exist_ok=True)
URL = o.url.rstrip("/"); rnd = random.Random(); lock = threading.Lock(); stop = threading.Event()
REQ = open(os.path.join(o.out, "requests.jsonl"), "a", buffering=1); MON = open(os.path.join(o.out, "monitor.jsonl"), "a", buffering=1)
EVT = open(os.path.join(o.out, "events.jsonl"), "a", buffering=1)
T0 = time.time(); END = T0 + o.hours * 3600
server = {"proc": None}

def event(**k):
    k["t"] = round(time.time() - T0, 1); EVT.write(json.dumps(k) + "\n"); print(json.dumps(k), flush=True)

txt = []
for pat in ("**/*.md", "**/*.py", "**/*.cpp", "**/*.hpp", "**/*.cu", "**/*.h"):
    for q in sorted(glob.glob(o.corpus + "/" + pat, recursive=True)):
        t = open(q, errors="replace").read()
        if not t or sum(c.isdigit() for c in t) > 0.2 * len(t): continue  # skip number tables (unicode data): ~1 char/token, they wreck the length targets
        txt.append("\n\n### FILE " + q[len(o.corpus):] + "\n" + t)
LONGQ = ["Write a clear 700-word explanation of what the project above does and who would use it.",
         "Write a complete, commented Python program that uses this project's API, with error handling.",
         "Forget the files. Write a 700-word short story about a night shift at a lighthouse.",
         "List 40 files from above as a JSON array of objects with keys path, purpose and language."]
CPT = 3.0  # chars per token, recalibrated from the first long request

def body(chars):
    f = txt[:]; rnd.shuffle(f); s = ""
    while len(s) < chars:
        for x in f:
            s += x
            if len(s) >= chars: break
    return s[:chars]

def tag(): return f"[ref {os.urandom(5).hex()}] "

def stream(messages, mx, mode, think, timeout=3600):
    extra = {"temperature": 0} if mode == "greedy" else {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    b = {"model": o.model, "messages": messages, "max_tokens": mx, "stream": True, "stream_options": {"include_usage": True},
         "chat_template_kwargs": {"enable_thinking": think, **({} if think else {"reasoning_effort": "off"})}, **extra}
    t0 = time.perf_counter(); first = last = None; u = {}; fin = None; n_chunks = 0
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        for line in f:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            d = json.loads(line[6:]); u = d.get("usage") or u
            for c in d.get("choices", []):
                fin = c.get("finish_reason") or fin
                dl = c.get("delta") or {}
                t = dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")
                if t: last = time.perf_counter(); first = first or last; n_chunks += 1
    n = u.get("completion_tokens", 0)
    return {"prompt_tokens": u.get("prompt_tokens"), "tokens": n, "finish": fin,
            "first_token_s": round(first - t0, 3) if first else None,
            "tok_s": round((n - 1) / (last - first), 1) if n > 8 and first and last > first else None,
            "wall_s": round(time.perf_counter() - t0, 2)}

def record(kind, mode, think, fn, **meta):
    r = {"t": round(time.time() - T0, 1), "kind": kind, "mode": mode, "think": think, **meta}
    try: r.update(fn()); r["error"] = None
    except Exception as e: r["error"] = f"{type(e).__name__}: {e}"[:300]
    with lock: REQ.write(json.dumps(r) + "\n")
    return r

def one_user():
    kind = rnd.choice(["code", "prose", "chat", "other", "struct", "multiturn"])
    mode = rnd.choice(["greedy", "sampled"]); think = rnd.random() < 0.3; mx = rnd.choice([400, 400, 800, 1500])
    if think: mx = max(mx, 1500)
    if kind == "struct": msgs = [{"role": "user", "content": tag() + rnd.choice(STRUCT)}]
    elif kind == "multiturn":
        (u1, a1), u2 = rnd.choice(CHAT); msgs = [{"role": "user", "content": tag() + u1}, {"role": "assistant", "content": a1}, {"role": "user", "content": u2}]
    else: msgs = [{"role": "user", "content": tag() + rnd.choice(Q[kind])}]
    return record(kind, mode, think, lambda: stream(msgs, mx, mode, think), max_tokens=mx)

def burst(n=8):
    P = CODE + PROSE + STRUCT; ps = rnd.sample(P, n); t0 = time.perf_counter()
    with ThreadPoolExecutor(n) as ex:
        rs = list(ex.map(lambda p: record("burst8", "greedy", False, lambda: stream([{"role": "user", "content": tag() + p}], 400, "greedy", False), burst_id=round(T0 % 1e5 + t0, 2)), ps))
    w = time.perf_counter() - t0
    with lock: REQ.write(json.dumps({"t": round(time.time() - T0, 1), "kind": "burst8_total", "total_tok_s": round(sum(r.get("tokens") or 0 for r in rs) / w, 1),
                                     "errors": sum(1 for r in rs if r["error"]), "wall_s": round(w, 1)}) + "\n")

def long_prompt(depth):
    global CPT
    mode = rnd.choice(["greedy", "sampled"]); q = rnd.choice(LONGQ)
    # token counts vary about +-8% around the estimate with the files drawn. At 240K, +8% plus the answer passes the 262144
    # context (400), so the deepest prompts aim 8% low, and one that still gets a 400 is retried once at 83%.
    for shrink in ((0.92, 0.83) if depth >= 200000 else (1.0,)):
        aim = int((depth - 300) * shrink) + 300
        msgs = [{"role": "user", "content": tag() + body(int((aim - 300) * CPT)) + "\n\n" + q}]
        r = record("long", mode, False, lambda: stream(msgs, 1000, mode, False), depth=depth, aim=aim, max_tokens=1000)
        if not (r["error"] or "").startswith("HTTPError: HTTP Error 400"): break
    if r.get("prompt_tokens") and abs(r["prompt_tokens"] - aim) > aim * 0.03:  # recalibrate, at most 15% per step
        CPT *= min(1.15, max(0.85, aim / r["prompt_tokens"]))
    return r

def gpu():
    try:
        x = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,clocks.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.strip().split(", ")
        return {"gpu_c": float(x[0]), "gpu_w": float(x[1]) if x[1] not in ("[N/A]", "N/A") else None, "gpu_util": float(x[2]), "sm_mhz": float(x[3])}
    except Exception as e: return {"gpu_err": str(e)[:100]}

def meminfo():
    m = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":"); m[k] = int(v.split()[0]) // 1024
    return {"mem_avail_mib": m["MemAvailable"], "mem_free_mib": m["MemFree"], "cached_mib": m["Cached"], "swap_used_mib": m["SwapTotal"] - m["SwapFree"]}

def server_rss():
    tot = 0
    for p in glob.glob("/proc/[0-9]*"):
        try:
            c = open(p + "/cmdline", "rb").read().split(b"\0")
            if (c[0].endswith(b"basalt") and (b"serve" in c or b"--serve" in c)) or b"serve.server" in c:  # engine + wrapper, not this script
                for l in open(p + "/status"):
                    if l.startswith("VmRSS"): tot += int(l.split()[1]) // 1024
        except Exception: pass
    return tot

def alive():
    try: urllib.request.urlopen(URL + "/v1/models", timeout=30).read(); return True
    except Exception: return False

def monitor():
    hot = 0
    while not stop.is_set():
        r = {"t": round(time.time() - T0, 1), **meminfo(), "server_rss_mib": server_rss(), **gpu()}
        MON.write(json.dumps(r) + "\n")
        if r.get("gpu_c", 0) > o.max_temp:
            hot += 1
            if hot >= 2: event(ev="ABORT_TEMP", gpu_c=r["gpu_c"]); stop.set(); return
        else: hot = 0
        stop.wait(10)

def restart():
    if not o.serve_cmd: return False
    log = open(os.path.join(o.out, f"serve-restart-{int(time.time() - T0)}.log"), "w")
    server["proc"] = subprocess.Popen(o.serve_cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(240):
        if alive(): event(ev="RESTARTED", pid=server["proc"].pid); return True
        time.sleep(5)
    return False

threading.Thread(target=monitor, daemon=True).start()
event(ev="START", hours=o.hours, url=URL)
DEPTHS = [8000, 32000, 64000, 128000, 240000]; i = 0
long_prompt(32000); long_prompt(32000); last240 = time.time() - 1800  # calibrate chars/token first; first 240K after ~10 min
while time.time() < END and not stop.is_set():
    i += 1; x = rnd.random()
    if time.time() - last240 > 2400: long_prompt(240000); last240 = time.time()
    elif x < 0.65: one_user()
    elif x < 0.85: burst(8)
    else: long_prompt(rnd.choice(DEPTHS[:-1]))
    if i % 5 == 0 and not alive():
        time.sleep(15)
        if not alive():
            event(ev="CRASH", i=i)
            if not restart(): event(ev="RESTART_FAILED"); break
event(ev="END", requests=i); stop.set()
if server["proc"] and server["proc"].poll() is None:  # a server this script restarted is in its own session: stop it too
    os.killpg(server["proc"].pid, signal.SIGTERM)
