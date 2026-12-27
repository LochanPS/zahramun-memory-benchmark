"""Before trusting "it is not there", plant the object in the same picture and see whether the model notices. (PLAN.md)
python planted/plant.py <model path> [queries] [split]   split: test | pilot (difficulty only, no plants). Resumes."""
import io, json, os, random, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, "second_look")
NAMES = {39: "bottle", 41: "cup", 45: "bowl", 46: "banana", 63: "laptop", 64: "computer mouse", 65: "remote control", 66: "keyboard", 67: "cell phone", 73: "book", 74: "clock", 75: "vase", 77: "teddy bear", 24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase", 15: "cat", 16: "dog", 56: "chair", 62: "television", 71: "sink", 61: "toilet", 58: "potted plant"}
DAMAGE = {"poor": [("lowres", 28), ("noise", 150)], "fair": [("lowres", 48), ("noise", 90)], "good": [("lowres", 112), ("noise", 25)]}; S, K = 448, 6
def frac(b, w, h): return (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
def load(split, n):
    """Pictures are divided in three: queries for the test, queries for the pilot, and pictures that only supply objects to plant."""
    t = pq.read_table("data/coco/val0.parquet"); O = t["objects"].to_pylist(); W, H = t["width"].to_pylist(), t["height"].to_pylist(); rng = random.Random(8); ix = list(range(len(O))); rng.shuffle(ix)
    part = dict(test=ix[:1200], pilot=ix[1200:1500])[split]; bank = {c: [] for c in NAMES}; im = t["image"]
    for i in ix[1500:]:
        for c, b in zip(O[i]["category"], O[i]["bbox"]):
            if c in NAMES and .01 <= frac(b, W[i], H[i]) <= .15 and min(b[2] - b[0], b[3] - b[1]) >= 40: bank[c].append((i, b))
    yes, no = {c: [] for c in NAMES}, {c: [] for c in NAMES}
    for i in part:
        for c in NAMES:
            f = [frac(b, W[i], H[i]) for k, b in zip(O[i]["category"], O[i]["bbox"]) if k == c]
            if not f: no[c].append(i)
            elif .01 <= max(f) <= .15: yes[c].append(i)
    out, used, cs = [], set(), sorted(NAMES)
    while len(out) < n:  # one present and one absent query per object in turn; each picture used once
        before = len(out)
        for c in cs:
            for truth, pool in ((True, yes[c]), (False, no[c])):
                p = [i for i in pool if i not in used]
                if truth and not p: break
                i = rng.choice(p); used.add(i); out.append(dict(id=f"{i}-{c}", i=i, c=c, truth=truth))
        if len(out) == before: raise SystemExit(f"only {len(out)} queries")
    pic = lambda i: Image.open(io.BytesIO(im[i].as_py()["bytes"])).convert("RGB")
    return out[:n], bank, pic
def damage(im, how, g):
    """Works on the whole view, or on an object already scaled to its size in the view."""
    k, v = how; w, h = im.size
    if k == "lowres": return im.resize((max(1, round(w * v / S)), max(1, round(h * v / S))), Image.BOX).resize((w, h), Image.BICUBIC)
    return Image.fromarray((np.asarray(im, float) + g.normal(0, v, (h, w, 3))).clip(0, 255).astype("uint8"))
def views(q, j, bank, pic, plants=True):
    g = np.random.default_rng([31, j]); level = str(g.choice(list(DAMAGE))); how = DAMAGE[level][int(g.integers(2))]; view = damage(pic(q["i"]).resize((S, S)), how, g); P = []
    for t in range(K if plants else 0):  # the agent only has the damaged view: the object is damaged the same way and pasted in
        i, b = bank[q["c"]][int(g.integers(len(bank[q["c"]])))]; src = pic(i); w, h = max(8, round((b[2] - b[0]) / src.width * S)), max(8, round((b[3] - b[1]) / src.height * S)); o = damage(src.crop([round(x) for x in b]).resize((w, h)), how, g)
        v = view.copy(); v.paste(o, (int(g.integers(0, S - w + 1)), int(g.integers(0, S - h + 1)))); P.append(v)
    return level, how[0], view, P, bool(g.random() < .5)
def text(name, swap): a = ("no", "yes") if swap else ("yes", "no"); return f"Look at this photo. Is there a {name} in it?\nA. {a[0]}\nB. {a[1]}\nAnswer with the letter only."
if __name__ == "__main__":
    import torch; from vlm import VLM
    path = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 480; split = sys.argv[3] if len(sys.argv) > 3 else "test"; out = f"results/planted/{split}_{path.split('/')[-1]}.jsonl"; os.makedirs("results/planted", exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set(); Q, bank, pic = load(split, n); torch.set_num_threads(4); M = VLM(path); yes = lambda p, s: (p[1] if s else p[0]) / (p[0] + p[1])
    todo = [(j, q) for j, q in enumerate(Q) if q["id"] not in done]
    for b in range(0, len(todo), 16):
        V = [(q, *views(q, j, bank, pic, split == "test")) for j, q in todo[b:b + 16]]; p = [yes(x, v[5]) for x, v in zip(M([text(NAMES[v[0]["c"]], v[5]) for v in V], [[v[3]] for v in V]), V)]
        Z = [(k, im) for k, v in enumerate(V) if p[k] < .5 for im in v[4]]; r = {k: [] for k in range(len(V))}
        for a in range(0, len(Z), 16):
            z = Z[a:a + 16]
            for (k, _), x in zip(z, M([text(NAMES[V[k][0]["c"]], V[k][5]) for k, _ in z], [[im] for _, im in z])): r[k].append(yes(x, V[k][5]))
        with open(out, "a") as f:
            for k, v in enumerate(V): f.write(json.dumps(dict(id=v[0]["id"], object=NAMES[v[0]["c"]], truth=v[0]["truth"], level=v[1], kind=v[2], yes=p[k], planted=r[k])) + "\n")
        print(b + len(V), "of", len(todo), flush=True)
