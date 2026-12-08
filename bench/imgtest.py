#!/usr/bin/env python3
"""Image checks against an OpenAI-compatible server. usage: imgtest.py URL MODEL OUT.jsonl [LONG_TOKENS]
Makes test pictures with known answers (text, counting, colours, a bar chart, a table), asks one question each
(greedy, thinking off), scores the answer, and times first token and writing speed. LONG_TOKENS>0 adds one request
with the card picture after a long text prompt (source files) to check images at long context."""
import base64, io, json, os, re, sys, time, glob, urllib.request
from PIL import Image, ImageDraw, ImageFont
url, model, out = sys.argv[1:4]; long_t = int(sys.argv[4]) if len(sys.argv) > 4 else 0
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def font(n): return ImageFont.truetype(F, n)
def b64(im):
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
def card():
    im = Image.new("RGB", (900, 500), "white"); d = ImageDraw.Draw(im)
    d.text((60, 60), "ACCESS CODE: ORANGE-7351", fill="black", font=font(48))
    d.ellipse((80, 220, 280, 420), fill=(220, 30, 30)); d.rectangle((360, 220, 560, 420), fill=(30, 60, 220))
    d.polygon([(700, 220), (620, 420), (780, 420)], fill=(30, 170, 60)); return im
def dots():
    im = Image.new("RGB", (800, 400), "white"); d = ImageDraw.Draw(im)
    for i in range(7): d.ellipse((40 + i * 105, 160, 120 + i * 105, 240), fill=(120, 0, 160))
    return im
def chart():
    im = Image.new("RGB", (900, 600), "white"); d = ImageDraw.Draw(im); vals = {"Mon": 12, "Tue": 31, "Wed": 18, "Thu": 44, "Fri": 25}
    for i, (k, v) in enumerate(vals.items()):
        x = 100 + i * 150; d.rectangle((x, 520 - v * 10, x + 90, 520), fill=(40, 110, 200)); d.text((x + 15, 535), k, fill="black", font=font(28))
        d.text((x + 20, 480 - v * 10), str(v), fill="black", font=font(26))
    d.text((300, 20), "Orders per day", fill="black", font=font(34)); return im
def table():
    im = Image.new("RGB", (900, 420), "white"); d = ImageDraw.Draw(im)
    rows = [("City", "Population"), ("Arlen", "48,200"), ("Brisk", "131,750"), ("Corvo", "9,040"), ("Dunmere", "76,615")]
    for r, (a, b) in enumerate(rows):
        y = 30 + r * 75; d.rectangle((40, y, 860, y + 75), outline="black", width=2)
        d.text((60, y + 18), a, fill="black", font=font(34)); d.text((480, y + 18), b, fill="black", font=font(34))
    return im
T = [("card_text", card(), "What is the access code written in this image? Answer with the code only.", lambda a: "ORANGE-7351" in a.upper().replace(" ", "")),
     ("card_shapes", card(), "List the three coloured shapes from left to right, as 'colour shape' separated by commas.",
      lambda a: all(w in a.lower() for w in ("red", "circle", "blue", "square", "green", "triangle")) and a.lower().find("red") < a.lower().find("blue") < a.lower().find("green")),
     ("count", dots(), "How many purple circles are in this image? Answer with a number only.", lambda a: re.search(r"\b7\b|seven", a.lower()) is not None),
     ("chart", chart(), "Which day has the most orders, and how many? Answer as 'Day: number'.", lambda a: "thu" in a.lower() and "44" in a),
     ("table", table(), "Which city has the largest population, and what is it? Answer as 'City: number'.", lambda a: "brisk" in a.lower() and "131" in a)]
def ask(content, mx=200):
    b = json.dumps({"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": mx, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    t0 = time.perf_counter(); ts = []; txt = ""; u = {}
    with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=1800) as f:
        for l in f:
            if not l.startswith(b"data: ") or l.strip() == b"data: [DONE]": continue
            d = json.loads(l[6:]); u = d.get("usage") or u
            c = d.get("choices") and (d["choices"][0].get("delta") or {}).get("content")
            if c: ts.append(time.perf_counter()); txt += c
    n = u.get("completion_tokens", len(ts))
    return txt, {"prompt": u.get("prompt_tokens"), "tokens": n, "ttft_s": round(ts[0] - t0, 2) if ts else None,
                 "tok_s": round((n - 1) / (ts[-1] - ts[0]), 1) if len(ts) > 1 and ts[-1] > ts[0] else None}
R = []
for name, im, q, ok in T:
    a, m = ask([{"type": "image_url", "image_url": {"url": b64(im)}}, {"type": "text", "text": f"[ref {os.urandom(4).hex()}] " + q}])
    r = {"test": name, "pass": bool(ok(a)), "answer": a[:200], **m}; R.append(r); print(json.dumps(r), flush=True)
a, m = ask([{"type": "image_url", "image_url": {"url": b64(card())}}, {"type": "text", "text": "Describe this image in about 150 words."}], 400)
r = {"test": "describe", "pass": "orange" in a.lower(), "answer": a[:300], **m}; R.append(r); print(json.dumps(r), flush=True)
if long_t:
    src = os.path.expanduser(os.environ.get("SRC", "~/p4/qwen4-be-spark/basalt/src")); s = ""
    for p in sorted(glob.glob(src + "/**/*.cpp", recursive=True)):
        s += open(p, errors="replace").read()
        if len(s) > long_t * 3.2: break
    a, m = ask([{"type": "text", "text": f"[ref {os.urandom(4).hex()}] " + s[: int(long_t * 3.2)] + "\n\nIgnore the code above."},
                {"type": "image_url", "image_url": {"url": b64(card())}}, {"type": "text", "text": "What is the access code written in the image? Answer with the code only."}])
    r = {"test": f"long_{long_t}", "pass": "ORANGE-7351" in a.upper().replace(" ", ""), "answer": a[:200], **m}; R.append(r); print(json.dumps(r), flush=True)
with open(out, "a") as f:
    for r in R: f.write(json.dumps(r) + "\n")
