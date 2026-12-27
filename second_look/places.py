"""Second image type: photos of indoor places (Places365 validation, one shard). Same damage levels as looks.py, no turning."""
import io, random, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, "second_look")
import looks
GROUPS = [["bedroom", "hotel_room", "dorm_room", "childs_room"], ["kitchen", "restaurant_kitchen", "galley", "pantry"], ["classroom", "conference_room", "computer_room", "auditorium"],
          ["office_cubicles", "home_office", "library/indoor", "bookstore"], ["supermarket", "drugstore", "hardware_store", "clothing_store"], ["cafeteria", "coffee_shop", "bar", "sushi_bar"],
          ["bathroom", "shower", "sauna", "locker_room"], ["gymnasium/indoor", "bowling_alley", "boxing_ring", "martial_arts_gym"], ["operating_room", "hospital_room", "chemistry_lab", "server_room"],
          ["subway_station/platform", "train_interior", "bus_interior", "airport_terminal"]]
NICE = {"childs_room": "child's bedroom", "galley": "ship or aircraft galley", "library/indoor": "library", "gymnasium/indoor": "gymnasium", "subway_station/platform": "subway station"}
nice = lambda c: NICE.get(c, c.replace("_", " "))
def load(split):
    """split 'pilot': 2 photos per class, only for checking difficulty. 'test': 4 other photos per class, 160 sites. 'next': 4 more per class, used by neither. 'fresh': 6 per class from the second file of the same set, 240 sites."""
    d = "data/places365/"; names = [l.split()[0][3:] for l in open(d + "categories.txt")]; p = pq.ParquetFile(d + f"val-0000{int(split == 'fresh')}.parquet"); y = np.array(p.read(columns=["label"])["label"]); rng = random.Random(6); want = {}
    for g in GROUPS:
        for c in g:
            here = list(np.where(y == names.index(c))[0])
            if split == "fresh":
                for i in random.Random(f"fresh {c}").sample(here, 6): want[int(i)] = (c, g)
                continue
            first = rng.sample(here, 6)
            pick = dict(pilot=first[:2], test=first[2:], next=random.Random(f"next {c}").sample([i for i in here if i not in first], 4))[split]
            for i in pick: want[int(i)] = (c, g)
    im = p.read(columns=["image"])["image"]; out = []
    for i in sorted(want):
        c, g = want[i]; o = [nice(v) for v in g]; rng.shuffle(o); out.append(dict(id=f"places{'1_' * (split == 'fresh')}{i}", image=im[i].as_py()["bytes"], truth=nice(c), options=o))
    rng.shuffle(out); return out
def look(raw, quality, seed):
    """Random crop and mirror, then damage."""
    g = np.random.default_rng(seed); im = Image.open(io.BytesIO(raw)).convert("RGB").resize((256, 256)); s = int(g.integers(176, 233)); x, y = (int(g.integers(0, 257 - s)) for _ in range(2))
    im = im.crop((x, y, x + s, y + s)).resize((256, 256), Image.BICUBIC)
    if g.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    kind, lv = looks.LEVELS[quality][int(g.integers(2))]
    if kind == "lowres": return im.resize((lv, lv), Image.BOX).resize((256, 256), Image.BICUBIC)
    return Image.fromarray((np.asarray(im, float) + g.normal(0, lv, (256, 256, 3))).clip(0, 255).astype("uint8"))
def prompt(kind, o, **k): return looks.prompt(kind, o, **k).replace("This is an aerial image of a site", "This is a photo of a place").replace("Look at this aerial image of a site.", "Look at this photo of a place.").replace("Your memory of the site", "Your memory of the place").replace("aerial image", "photo")
