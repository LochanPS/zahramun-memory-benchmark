"""Satellite images, controlled damage, questions and prompts for the doubt-in-memory test."""
import io, random, re
import numpy as np, pyarrow.parquet as pq
from PIL import Image

GROUPS = [["bridge", "overpass", "intersection", "roundabout"], ["freeway", "railway", "runway", "river"],
          ["airport", "railway station", "harbor", "parking lot"], ["church", "palace", "stadium", "thermal power station"],
          ["beach", "lake", "island", "wetland"], ["desert", "chaparral", "meadow", "mountain"], ["cloud", "snowberg", "sea ice", "terrace"],
          ["circular farmland", "rectangular farmland", "golf course", "forest"],
          ["baseball diamond", "basketball court", "tennis court", "ground track field"],
          ["commercial area", "industrial area", "dense residential", "mobile home park"]]
LET = "ABCD"

def load(split, per_class, seed=0):
    """Same number of images for each of the 40 classes; options are shuffled once per image."""
    import json
    f = f"data/resisc45/{split}-00000-of-00001.parquet"; p = pq.ParquetFile(f)
    names = json.loads(p.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    y = np.array(p.read(columns=["label"])["label"]); rng = random.Random(seed); want = {}
    for g in GROUPS:
        for c in g:
            for i in rng.sample(list(np.where(y == names.index(c))[0]), per_class): want[int(i)] = (c, g)
    im = p.read(columns=["image"])["image"]; out = []
    for i in sorted(want):
        c, g = want[i]; o = g[:]; rng.shuffle(o)
        out.append(dict(id=f"{split}{i}", image=im[i].as_py()["bytes"], truth=c, options=o))
    rng.shuffle(out); return out

def damage(raw, kind, level, seed):
    """kind 'lowres': shrink to `level` pixels and back. kind 'noise': add grey-level noise of that size."""
    im = Image.open(io.BytesIO(raw)).convert("RGB").resize((256, 256))
    if kind == "lowres": im = im.resize((level, level), Image.BOX).resize((256, 256), Image.BICUBIC)
    if kind == "noise":
        a = np.asarray(im, float) + np.random.default_rng(seed).normal(0, level, (256, 256, 3)); im = Image.fromarray(a.clip(0, 255).astype("uint8"))
    return im

def opts(o): return "\n".join(f"{l}. {x}" for l, x in zip(LET, o))
ASK = ("What does the aerial image show?\n{o}\n\nGive your answer and the probability (0-100) that it is correct. "
       "Reply in exactly this form:\nAnswer: <letter>\nProbability: <number>")
DIRECT = "Look at this aerial image.\n" + ASK
READ = "You no longer have the aerial image. All you have is this entry from your own memory:\n\n\"{m}\"\n\n" + ASK
WRITE = {
 "free": "You are an agent on a survey flight. Write one sentence for your long-term memory saying what this aerial image shows. Reply with the sentence only.",
 "task": "You are an agent on a survey flight. Write one sentence for your long-term memory saying which of these this aerial image shows:\n{o}\nReply with the sentence only.",
 "doubt": "You are an agent on a survey flight. Write one sentence for your long-term memory saying which of these this aerial image shows:\n{o}\nInclude how sure you are and what else it could be. Reply with the sentence only."}
MERGE = ("You are an agent tidying your long-term memory. Rewrite these entries as a shorter memory that keeps what matters. "
         "Keep one line per site, starting with the site number, at most 8 words per line. Reply with the lines only.\n\n{m}")

def parse(t, o):
    a = re.search(r"Answer:\W*([ABCD])\b", t or "", re.I); p = re.search(r"Probability:\D*(\d+(?:\.\d+)?)", t or "", re.I)
    if not a: return None, None
    c = float(p[1]) if p else None
    return o[LET.index(a[1].upper())], (min(c, 100) / 100 if c is not None else None)
