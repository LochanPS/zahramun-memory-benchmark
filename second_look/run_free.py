"""Stage 3: free-text notes, question asked only at the end.
python second_look/run_free.py <hosted model> <calls per minute> <sites> [split]"""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
from looks import *; from world import parse; from api import Api
name, rpm, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); split = sys.argv[4] if len(sys.argv) > 4 else "test"; T = 5
out = f"results/second_look/free_{split}_{name}.jsonl"
done = {json.loads(l)["block"] for l in open(out)} if os.path.exists(out) else set()
X = load(split, 4, seed=3); A = Api(name, rpm, os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_{os.path.basename(out)}"))
SEE = "You are an agent on repeated survey flights. This is an aerial image of site 7. Write a note for your memory, at most 40 words, saying what the site is and what you see. Reply with the note only."
RUN = "You are an agent on repeated survey flights. Your memory note about site 7 so far:\n\"{m}\"\n\nThis is a new aerial image of site 7. Update the note, at most 40 words, saying what the site is and what you see. Reply with the updated note only."
MERGE = "You are an agent on repeated survey flights. Your memory note about site 7 so far:\n\"{m}\"\n\nNote from a new, separate visit:\n\"{n}\"\n\nCombine them into one updated note, at most 40 words, saying what the site is and what was seen. Where they disagree, keep both possibilities. Reply with the updated note only."
FORM = "\nGive your answer and the probability (0-100) that it is correct. End with exactly this form:\nAnswer: <letter>\nProbability: <number>"
END = "What is this site?\n{o}" + FORM
say = lambda t, im=None: A(t, im, 3000).split("</thought>")[-1].strip()
def ask(t, im, o):
    a, c = parse(say(t + END.format(o=opts(o)), im), o); return dict(ans=a, conf=c)
def site(b, i, x, q):
    o = x["options"]; im = [look(x["image"], q[t], 7000000 + 100000 * b + 100 * i + t) for t in range(T)]
    r = dict(block=b, id=x["id"], truth=x["truth"], options=o, quality=q, separate=[say(SEE, m) for m in im])
    r["running"], r["merged"] = [r["separate"][0]], [r["separate"][0]]
    for t in range(1, T):
        r["running"].append(say(RUN.format(m=r["running"][-1]), im[t])); r["merged"].append(say(MERGE.format(m=r["merged"][-1], n=r["separate"][t])))
    N1 = "You no longer have any images. Your memory note about the site:\n\"{m}\"\n\n"
    r["A"] = {"first": ask(N1.format(m=r["separate"][0]), None, o), "running": ask(N1.format(m=r["running"][-1]), None, o), "merged": ask(N1.format(m=r["merged"][-1]), None, o),
              "separate": ask("You no longer have any images. Your notes about the site, one from each separate visit:\n" + "\n".join(f"Visit {t + 1}: \"{n}\"" for t, n in enumerate(r["separate"])) + "\n\n", None, o),
              "images": ask(f"These are {T} aerial images of the same site, from different visits.\n", im, o)}
    return r
for b in range(N // 8):
    if b in done: continue
    xs = X[8 * b:8 * b + 8]; g = np.random.default_rng(500 + b); q = [["poor"] + [str(v) for v in g.choice(["poor", "fair", "good"], T - 1)] for _ in xs]
    with cf.ThreadPoolExecutor(8) as p: R = list(p.map(site, [b] * 8, range(8), xs, q))
    with open(out, "a") as f: f.write("".join(json.dumps(r) + "\n" for r in R))
    print(b, A.count, flush=True)
