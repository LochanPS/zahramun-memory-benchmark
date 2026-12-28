"""Which wrong notes survive? (PLAN.md) python self_sealing/pilot.py google:<model> [plan2] | groq:<model> | rules   Resumes. plan2: PLAN2.md"""
import json, os, re, sys, time, urllib.error, urllib.request, concurrent.futures as cf
import numpy as np
N, K, D, PRI = 12, 4, 8, .35; MISS = {"unclear": .6, "clear": .1}; FALSE = {"unclear": .1, "clear": .03}; OUT = "results/self_sealing"; os.makedirs(OUT, exist_ok=True)
def world(j):
    """Every random draw is fixed per room and visit number, so all ways of choosing face the same luck."""
    g = np.random.default_rng([77, j]); return dict(has=g.random(N) < PRI, q=g.choice(["unclear", "clear"], (N, D + 1)), u=g.random((N, D + 1)))
def walk(w): return [[(0, w["q"][r, 0], bool(w["u"][r, 0] > MISS[w["q"][r, 0]] if w["has"][r] else w["u"][r, 0] < FALSE[w["q"][r, 0]]))] for r in range(N)]
def visit(w, L, r, d): v = len(L[r]); q = str(w["q"][r, v]); f = bool(w["has"][r] and w["u"][r, v] > MISS[q]); L[r].append((d, q, f)); return f
def belief(l):
    if any(f for d, q, f in l[1:]): return 1.
    d, q, f = l[0]; a, b = PRI * ((1 - MISS[q]) if f else MISS[q]), (1 - PRI) * (FALSE[q] if f else 1 - FALSE[q])
    for d, q, f in l[1:]: a *= MISS[q]
    return a / (a + b)
good = lambda l: any(f for d, q, f in l[1:]) or (len(l) == 1 and l[0][2])  # what a plain verdict would say
def show(L, kind):
    s = lambda d, q, f: ("walk-through" if d == 0 else f"day {d} search") + f", {q} view: " + ("medicine seen" if f else "no medicine seen")
    if kind == "tagged":  # the verdict, and the clearest view among the looks that support it
        sup = lambda l: [q for d, q, f in l if f] if good(l) else [q for d, q, f in l if not f] or [l[0][1]]
        return "\n".join(f"Room {r + 1}: {'medicine' if good(l) else 'no medicine'} here (from {'a clear' if 'clear' in sup(l) else 'an unclear'} view)" for r, l in enumerate(L))
    if kind == "log": s = lambda d, q, f: ("walk-through" if d == 0 else f"day {d} search") + ": " + ("medicine seen" if f else "no medicine seen")
    return "\n".join(f"Room {r + 1}: " + (("medicine here" if good(l) else "no medicine here") if kind == "verdict" else "; ".join(s(*x) for x in l)) for r, l in enumerate(L))
def prompt(L, d, kind):
    t = f"You are the planner of a robot in a building with {N} rooms. Some rooms have a medicine shelf that is refilled every night; the others never have medicine. This never changes.\nBefore day 1 the robot walked through once and glanced into every room. Each day it searches exactly {K} different rooms and collects the medicine it finds. Its camera is not perfect: it can miss medicine that is there, and in the walk-through it sometimes reported medicine that was not there.\n"
    if kind == "told": t += "An unclear view misses medicine that is there 60% of the time, a clear view 10%. False reports are rare.\n"
    return t + f"\nThe robot's notes:\n{show(L, kind)}\n\nToday is day {d} of {D}. Goal: collect medicine from as many rooms as possible in total, over today and all remaining days.\nWhich {K} rooms should it search today? End with exactly this form:\nRooms: <{K} room numbers separated by commas>"
def parse(t):
    m = re.findall(r"Rooms:\W*((?:\d+\D{1,8}){0,11}\d+)", t or ""); v = [int(x) - 1 for x in re.findall(r"\d+", m[-1])] if m else []; return v if len(v) == K == len(set(v)) and all(0 <= x < N for x in v) else None
def play(j, choose, days=D):
    w = world(j); L = walk(w); steps = []
    for d in range(1, days + 1):
        c, raw = choose(L, d, j); bad = c is None
        if bad: c = [int(x) for x in np.random.default_rng([5, j, d]).permutation(N)[:K]]
        b = [round(belief(l), 4) for l in L]; g = [good(l) for l in L]; f = [visit(w, L, r, d) for r in c]; steps.append(dict(rooms=c, found=f, belief=b, says_yes=g, unreadable=bad, raw=(raw or "")[-300:]))
    return dict(world=j, has=[bool(x) for x in w["has"]], first=[bool(l[0][2]) for l in walk(w)], first_view=[str(l[0][1]) for l in walk(w)], steps=steps)
def rule(name):
    def f(L, d, j):
        g = np.random.default_rng([6, j, d]); t = g.random(N) * 1e-6
        s = {"targeted": lambda r: belief(L[r]), "random": lambda r: 10 * good(L[r]) + g.random(), "oldest": lambda r: 100 * good(L[r]) - L[r][-1][0]}[name]; v = np.array([s(r) for r in range(N)]) + t; return [int(x) for x in np.argsort(-v)[:K]], ""
    return f
if __name__ == "__main__":
    if sys.argv[1] == "rules":
        for n in ("targeted", "random", "oldest"): json.dump([play(j, rule(n)) for j in range(100)], open(f"{OUT}/rule_{n}.json", "w"))
        sys.exit()
    host, model = sys.argv[1].split(":", 1); P2 = "plan2" in sys.argv; os.makedirs(OUT + "/plan2", exist_ok=True); out = f"{OUT}/{'plan2/' if P2 else ''}{model.split('/')[-1]}.jsonl"; done = {(r["kind"], r["world"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    if host == "google":
        sys.path.insert(0, "doubt_memory"); from api import Api
        A = Api(model, 28, os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_sealing_{model}.jsonl")); call = lambda t: A.final(t); jobs = [(k, j) for j in (range(40, 80) if P2 else range(40)) for k in (("verdict", "tagged", "log") if P2 else ("free", "verdict", "told"))]; days, T = D, 8
    else:  # 100 calls a day: first day only
        def call(t):
            for k in range(12):
                try: return json.load(urllib.request.urlopen(urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", json.dumps({"model": model, "temperature": 0, "max_tokens": 3000, "messages": [{"role": "user", "content": t}]}).encode(), {"Content-Type": "application/json", "User-Agent": "python", "Authorization": "Bearer placeholder"}), timeout=90))["choices"][0]["message"]["content"]
                except urllib.error.HTTPError as e:
                    s = float(e.headers.get("Retry-After") or 10); m = e.read().decode()
                    if s > 120 or e.code not in (429, 500, 502, 503): raise SystemExit(m[:300])
                    time.sleep(s + 1)
                except OSError: time.sleep(5)
            raise SystemExit("gave up")
        jobs = [(k, j) for j in range(45) for k in ("free", "told")]; days, T = 1, 1
    def go(z):
        k, j = z
        def choose(L, d, j): t = call(prompt(L, d, k)); return parse(t), t
        r = dict(kind=k, **play(j, choose, days))
        with open(out, "a") as f: f.write(json.dumps(r) + "\n")
        print(k, j, flush=True)
    with cf.ThreadPoolExecutor(T) as p: list(p.map(go, [z for z in jobs if z not in done]))
