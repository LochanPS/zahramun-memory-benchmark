"""Small paced client for Gemini's free tier. The key is added outside this program, so none is stored here."""
import base64, io, json, threading, time, urllib.error, urllib.request
URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

class Api:
    def __init__(self, model, rpm): self.model, self.gap, self.next, self.lock, self.stop = model, 60 / rpm, 0, threading.Lock(), None
    def __call__(self, text, image=None, max_tokens=300):
        c = [{"type": "text", "text": text}]
        for im in [] if image is None else image if isinstance(image, list) else [image]:
            b = io.BytesIO(); im.save(b, "PNG"); c.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}})
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": c}]}).encode()
        for k in range(12):
            if self.stop: raise RuntimeError(self.stop)
            with self.lock: t = max(time.time(), self.next); self.next = t + self.gap
            time.sleep(max(0, t - time.time()))
            try:
                r = urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json", "Authorization": "Bearer placeholder"}), timeout=120)
                return (json.load(r)["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as e:
                m = e.read().decode()
                if e.code == 429 and "PerDay" in m: self.stop = "daily limit: " + m[:600]; raise RuntimeError(self.stop)
                if e.code not in (429, 500, 502, 503, 504): raise RuntimeError(f"{e.code} {m[:400]}")
                err = f"{e.code} {m[:400]}"
            except (OSError, KeyError, json.JSONDecodeError) as e: err = repr(e)
            time.sleep(min(2 ** k * 2, 30))
        raise RuntimeError("gave up: " + err)
