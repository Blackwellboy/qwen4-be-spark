#!/usr/bin/env python3
"""What max-running does on a 128 GB Spark: a sequence of different long prompts, memory logged every second.
usage: maxrun.py URL MODEL CORPUS_DIR OUT.json SERVER_PGID [--floor-gib 10] [--depths 64000,128000,...]
A watchdog kills the server's process group (SIGKILL) as soon as MemAvailable falls under --floor-gib, before the kernel's
out-of-memory killer or a hang. Each request: a fresh tag + shuffled source files + a short task, greedy, 64-token answer."""
import argparse, glob, json, os, random, signal, sys, threading, time, urllib.request
a = argparse.ArgumentParser(); a.add_argument("url"); a.add_argument("model"); a.add_argument("corpus"); a.add_argument("out")
a.add_argument("pgid", type=int); a.add_argument("--floor-gib", type=float, default=10.0)
a.add_argument("--depths", default="64000,128000,200000,240000,240000,240000,240000,240000,240000,240000,240000,240000"); o = a.parse_args()
rnd = random.Random(); txt = []
for pat in ("**/*.md", "**/*.py", "**/*.cpp", "**/*.hpp", "**/*.cu", "**/*.h"):
    for q in sorted(glob.glob(o.corpus + "/" + pat, recursive=True)): txt.append(open(q, errors="replace").read())
def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1048576
mem = []; killed = threading.Event(); T0 = time.time(); done = threading.Event()
def watch():
    while not done.is_set():
        m = avail(); mem.append((round(time.time() - T0, 1), round(m, 2)))
        if m < o.floor_gib and not killed.is_set():
            killed.set(); os.killpg(o.pgid, signal.SIGKILL); print(f"WATCHDOG: MemAvailable {m:.1f} GiB < {o.floor_gib} -> killed server", flush=True)
        time.sleep(1)
threading.Thread(target=watch, daemon=True).start()
R = []; cpt = 3.0
for i, d in enumerate(int(x) for x in o.depths.split(",")):
    if killed.is_set(): break
    rnd.shuffle(txt); s = ""
    while len(s) < d * cpt: s += "".join(txt)
    p = f"[ref {os.urandom(5).hex()}] " + s[: int((d - 200) * cpt)] + "\n\nIn one sentence, what is this code base?"
    b = {"model": o.model, "messages": [{"role": "user", "content": p}], "max_tokens": 64, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    t = time.time(); before = avail(); r = {"i": i, "target": d, "avail_before_gib": round(before, 1)}
    try:
        x = json.load(urllib.request.urlopen(urllib.request.Request(o.url.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
        r.update(prompt_tokens=x["usage"]["prompt_tokens"], ok=True)
        if abs(x["usage"]["prompt_tokens"] - d) > 0.03 * d: cpt *= d / x["usage"]["prompt_tokens"]
    except Exception as e: r.update(ok=False, error=f"{type(e).__name__}: {e}"[:200])
    r.update(seconds=round(time.time() - t, 1), avail_after_gib=round(avail(), 1),
             min_avail_during_gib=min((m for tt, m in mem if tt >= t - T0), default=None), watchdog_killed=killed.is_set())
    R.append(r); print(json.dumps(r), flush=True)
    json.dump({"requests": R, "mem_1s": mem}, open(o.out, "w"))
done.set(); time.sleep(1); json.dump({"requests": R, "mem_1s": mem, "watchdog_killed": killed.is_set()}, open(o.out, "w"))
