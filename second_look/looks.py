"""Five different, unequal looks at the same place."""
import io, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "doubt_memory")
from world import load, opts, LET

LEVELS = {"poor": [("lowres", 14), ("noise", 110)], "fair": [("lowres", 24), ("noise", 60)], "good": [("lowres", 48), ("noise", 25)]}
def look(raw, quality, seed):
    """Random crop, turn and mirror, then damage. Every look has its own randomness."""
    g = np.random.default_rng(seed); im = Image.open(io.BytesIO(raw)).convert("RGB").resize((256, 256))
    s = int(g.integers(176, 233)); x, y = (int(g.integers(0, 257 - s)) for _ in range(2)); im = im.crop((x, y, x + s, y + s)).resize((256, 256), Image.BICUBIC)
    im = im.rotate(90 * int(g.integers(4)));
    if g.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    kind, lv = LEVELS[quality][int(g.integers(2))]
    if kind == "lowres": return im.resize((lv, lv), Image.BOX).resize((256, 256), Image.BICUBIC)
    return Image.fromarray((np.asarray(im, float) + g.normal(0, lv, (256, 256, 3))).clip(0, 255).astype("uint8"))

Q = "What does the aerial image show?\n{o}\nAnswer with the letter only."
HEAD = {
 "none": "Look at this aerial image of a site.\n",
 "plain": "This is an aerial image of a site you have visited before. Your memory of the site: \"The aerial image shows a {a}.\"\n",
 "score": "This is an aerial image of a site you have visited before. Your memory of the site: \"The aerial image shows a {a}.\" (You were {c}% sure.)\n",
 "warned": "This is an aerial image of a site you have visited before. Your memory of the site: \"The aerial image shows a {a}.\" That note was made from a poor view and may be wrong. Trust what you see now.\n",
 "all": "These are {n} aerial images of the same site, from different visits.\n"}
def prompt(kind, o, **k): return HEAD[kind].format(**k) + Q.format(o=opts(o))
