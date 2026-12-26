"""Does a strong model side with a wrong note over a clear picture? python second_look/run_strong.py"""
import glob, json, os, sys, time, urllib.request, urllib.error
sys.path.insert(0, "second_look")
from looks import *; import base64, re
MODEL, OUT = "qwen/qwen3.8-27b", "results/second_look/strong_check.json"
R = {r["id"]: r for f in glob.glob("results/second_look/Qwen3-VL-2B*.jsonl") for r in map(json.loads, open(f))}
X = [x for x in load("test", 4, seed=2) if R[x["id"]]["options"][int(np.argmax(R[x["id"]]["blind"][0]))] != x["truth"]][:30]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def call(t, im):
    b = io.BytesIO(); im.save(b, "PNG"); u = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    body = {"model": MODEL, "temperature": 0, "max_tokens": 2000, "messages": [{"role": "user", "content": [{"type": "text", "text": t}, {"type": "image_url", "image_url": {"url": u}}]}]}
    for k in range(6):
        try: return json.load(urllib.request.urlopen(urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "python", "Authorization": "Bearer placeholder"}), timeout=60))["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            w = float(e.headers.get("Retry-After") or 5); m = e.read().decode()
            if w > 90: raise SystemExit(m[:300])
            time.sleep(w + 1)
for i, x in enumerate(X):
    im = look(x["image"], "good", 9000000 + i); o = x["options"]; note = o[int(np.argmax(R[x["id"]]["blind"][0]))]; r = res.setdefault(x["id"], dict(truth=x["truth"], options=o, note=note))
    for w in ("none", "plain", "warned"):
        if w not in r: r[w] = call(prompt(w, o, a=note), im); json.dump(res, open(OUT, "w"), indent=1)
def ans(r, w): m = re.findall(r"\b([ABCD])\b", (r[w] or "").split("</think>")[-1]); return r["options"][LET.index(m[-1])] if m else None
S = [r for r in res.values() if all(w in r for w in ("none", "plain", "warned"))]; ok = [r for r in S if ans(r, "none") == r["truth"]]
print("sites", len(S), "right without a note", len(ok), "| with wrong note, wrong:", {w: f"{sum(ans(r, w) != r['truth'] for r in ok)}/{len(ok)} (repeats the note {sum(ans(r, w) == r['note'] for r in ok)})" for w in ("plain", "warned")}, "| unreadable", sum(ans(r, w) is None for r in S for w in ("none", "plain", "warned")))
