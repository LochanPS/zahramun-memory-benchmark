"""Small paced client for Gemini's free tier. The key is added outside this program, so none is stored here."""
import base64, hashlib, io, json, os, threading, time, urllib.error, urllib.request
URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

class Api:
    def __init__(self, model, rpm, cache=None):
        """cache: optional file that keeps every answer, so a stopped run loses nothing."""
        self.cache, self.saved = cache, {}
        if cache and os.path.exists(cache): self.saved = dict(json.loads(l) for l in open(cache))
        self.count = {}; self.model, self.gap, self.next, self.lock, self.stop = model, 60 / rpm, 0, threading.Lock(), None
    def final(self, text, image=None, max_tokens=3000):
        """Answer without the thinking. If thinking used up the limit, ask again with thinking off."""
        for effort in (None, "none"):
            a = self(text, image, max_tokens, effort).split("</thought>")[-1].strip()
            if a and "<thought>" not in a: return a
        return ""
    def __call__(self, text, image=None, max_tokens=300, effort=None):
        c = [{"type": "text", "text": text}]
        for im in [] if image is None else image if isinstance(image, list) else [image]:
            b = io.BytesIO(); im.save(b, "PNG"); c.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}})
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": c}], **({"reasoning_effort": effort} if effort else {})}).encode()
        key = hashlib.sha1(body).hexdigest()
        if key in self.saved: return self.saved[key]
        for k in range(60):
            if self.stop: raise RuntimeError(self.stop)
            with self.lock: t = max(time.time(), self.next); self.next = t + self.gap
            time.sleep(max(0, t - time.time()))
            try:
                r = urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json", "Authorization": "Bearer placeholder"}), timeout=120)
                a = (json.load(r)["choices"][0]["message"].get("content") or "").strip(); self.saved[key] = a; self.count["ok"] = self.count.get("ok", 0) + 1
                if self.cache:
                    with self.lock, open(self.cache, "a") as f: f.write(json.dumps([key, a]) + "\n")
                return a
            except urllib.error.HTTPError as e:
                m = e.read().decode(); self.count[e.code] = self.count.get(e.code, 0) + 1
                if e.code == 429 and "PerDay" in m: self.stop = "daily limit: " + m[:600]; raise RuntimeError(self.stop)
                if e.code not in (429, 500, 502, 503, 504): raise RuntimeError(f"{e.code} {m[:400]}")
                err = f"{e.code} {m[:400]}"
            except (OSError, KeyError, json.JSONDecodeError) as e: err = repr(e)
            time.sleep(min(2 ** k * 2, 90))  # refused requests seem to use up the daily limit too, so wait longer between tries
        raise RuntimeError("gave up: " + err)
