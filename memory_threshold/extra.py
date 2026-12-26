"""Added after seeing the results (exploratory, not part of the plan): what happens when exactly one copy is damaged.
python memory_threshold/extra.py RAW_DIR OUT_DIR"""
import json, sys
from analyze import *
F = facts(48, 111); out = {}
def rate(rows, f, R):
    n = bad = odd = 0; m = 0
    for x in rows:
        if "out" not in x: continue
        t = f(x)["true"]; inp = x["inp"]
        if inp.count(t) == R - 1:
            m += 1
            for v in x["out"]: n += 1; bad += v != t; odd += v is not None and v != t and v in inp
    return dict(memories=m, repairs=n, wrong=round(bad / max(n, 1), 3), copied_the_odd_value=round(odd / max(n, 1), 3)) if n else None
for (st, kind, arm, R, how), rows in sorted(D.items(), key=str):
    if kind in ("cal", "run") and R > 1:
        out[f"{st} {arm} R={R} {how} {'single repairs' if kind == 'cal' else 'long runs'}"] = rate(rows, (lambda x: x["f"]) if kind == "cal" else (lambda x: F[x["i"]]), R)
clean = {f"{k[0]} {k[2]} R={k[3]} {k[4]}": [sum(v != x["f"]["true"] for v in x["out"]) for x in rows if all(v == x["f"]["true"] for v in x["inp"])] for k, rows in D.items() if k[1] == "cal"}
json.dump(dict(one_damaged_copy=out, clean_memory_wrong_repairs={k: [sum(v), len(v)] for k, v in clean.items()}), open(f"{OUT}/extra.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
print({k: [sum(v), len(v)] for k, v in clean.items()})
