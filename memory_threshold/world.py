"""Facts, damage, reading a value back from a note, and the repair prompts."""
import random, re
from collections import Counter
FIRST = "Marta Owen Sela Tomas Irena Jorin Paula Dev Nadia Felix Greta Hamid Lena Oskar Priya Ruben Talia Viktor Wanda Yusuf Anika Bruno Celia Emil".split()
LAST = "Ilves Pradhan Brandt Quill Sorren Vance Okoro Lindt Haskov Merin Dalgard Teague Ruiz Castell Novak Ferrow Amsel Birk Drummond Zeller".split()
MONTHS = "January February March April May June July August September October November December".split()
SYL1, SYL2 = "Nor Bel Tar Wes Kel Dun Ost Mar Fen Gal Hol Pel Ros Vin Cor Sil".split(), "vale wick mere stad ford holm bury gate ness moor field combe".split()
KINDS = {"code": "The locker code of {n} is {v}.", "date": "The next review of {n} is on {v}.", "place": "The spare key of {n} is kept in {v}."}
LOSSY = {"code": ["{n} has a locker code.", "The locker code of {n} was noted."], "date": ["{n} has a review coming up.", "The next review of {n} is planned."],
         "place": ["{n} has a spare key.", "The spare key of {n} is kept somewhere else."]}

def value(kind, r):
    if kind == "code": return str(r.randint(1000, 9999))
    if kind == "date": return f"{r.randint(1, 28)} {r.choice(MONTHS)}"
    return r.choice(SYL1) + r.choice(SYL2)

def facts(n, seed):
    """n invented facts; each also has one fixed out-of-date value, which every stale copy shares."""
    r, out = random.Random(seed), []
    for i in range(n):
        k = list(KINDS)[i % 3]; v = value(k, r); o = value(k, r)
        while o == v: o = value(k, r)
        out.append(dict(kind=k, name=f"{r.choice(FIRST)} {r.choice(LAST)}", true=v, stale=o))
    return out

ORDINARY = set("There This That Their They Spare Note Notes Memory Correct Restored Copy Copies Most Location Place Keep Kept Next Review Some Reply Write Town City Exact Value".split())

def note(f, v): return KINDS[f["kind"]].format(n=f["name"], v=v)

def read(f, text):
    """The value a note states, or None if it states none or several different ones."""
    t = text.replace(f["name"], " ").replace("**", "")
    if f["kind"] == "code": vs = re.findall(r"(?<!\d)\d{3,5}(?!\d)", t)
    elif f["kind"] == "date":
        m = "|".join(MONTHS); vs = [f"{int(a)} {b}" for a, b in re.findall(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({m})", t)]
        vs += [f"{int(a)} {b}" for b, a in re.findall(rf"({m}) (\d{{1,2}})(?:st|nd|rd|th)?(?!\d)", t) if not re.search(rf"\d (of )?{b}", t)]
    else:   # any capitalised word that is not part of the name or an ordinary sentence word
        vs = [w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", t) if w not in ORDINARY and w not in f["name"].split()]
    return vs[0] if len(set(vs)) == 1 else None

def slip(v, kind, r):
    """One wrong character (a date gets a wrong day)."""
    if kind == "date": d, m = v.split(" "); return f"{r.choice([x for x in range(1, 29) if x != int(d)])} {m}"
    i = r.randrange(len(v)) if kind == "code" else r.randrange(1, len(v)); abc = "0123456789" if kind == "code" else "abcdefghijklmnopqrstuvwxyz"
    if kind == "code" and i == 0: abc = abc[1:]
    return v[:i] + r.choice([c for c in abc if c != v[i]]) + v[i + 1:]

def damage(f, text, how, r):
    if how == "crude":   # half: one wrong character; half: a random wrong value
        v = read(f, text)
        if v and r.random() < .5: return note(f, slip(v, f["kind"], r))
        w = value(f["kind"], r)
        while w == f["true"]: w = value(f["kind"], r)
        return note(f, w)
    if r.random() < .5: return note(f, f["stale"])       # realistic: half stale value,
    return r.choice(LOSSY[f["kind"]]).format(n=f["name"])   # half a summary that lost the value

ASK = ["These are stored copies of one memory note. Some copies may be damaged, outdated or incomplete. Write the correct note as one short sentence that states the exact value. Reply with the note only.\n{C}",
       "An agent saved the same note several times and some copies have gone bad. Write the note that most copies agree on, with its exact value. Reply with one short sentence only.\n{C}",
       "Restore a memory note from its backups. Some backups are wrong or lost the value. Reply only with the restored note: one short sentence including the exact value.\n{C}"]

def prompt(copies, wording=0, order=None):
    c = [copies[i] for i in order] if order else copies
    return ASK[wording].format(C="\n".join(f"- {x}" for x in c))

def plurality(f, copies, r=None):
    """Most common stated value; ties: random pick if r is given, else the list of tied values."""
    c = Counter(v for v in (read(f, x) for x in copies) if v is not None)
    if not c: return None if r else []
    top = [v for v, k in c.items() if k == max(c.values())]
    return r.choice(top) if r else top

def alive(f, copies):
    """Score of a memory: 1 if the true value is the most common one, 1/ties if tied, else 0."""
    t = plurality(f, copies); return 1 / len(t) if f["true"] in t else 0.
