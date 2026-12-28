"""Builds paper/arxiv/refs.bib from the arXiv abstract pages, so no reference is typed by hand. python paper/refs.py"""
import concurrent.futures as cf, html, re, subprocess
IDS = "2612.26075 2610.32055 2606.08277 2605.12978 2503.02199 2611.23127 2602.16493 2602.00415 2612.33253 2606.18271 2403.15371 2606.00318 2510.00783 2605.05583 2603.07670 1709.00029 1703.00121 1610.02055".split()
def one(i):
    s = subprocess.run(["curl", "-sL", "-m", "40", f"https://arxiv.org/abs/{i}"], capture_output=True, text=True).stdout
    g = lambda n: [html.unescape(x) for x in re.findall(rf'<meta name="{n}" content="(.*?)"', s)]
    t, a, d = g("citation_title"), g("citation_author"), g("citation_date")
    if not t or not a: return f"% {i}: page could not be read\n"
    t = re.sub(r"([&%#_])", r"\\\1", t[0])
    return f"@misc{{arxiv{i.replace('.', '')},\n  title = {{{{{t}}}}},\n  author = {{{' and '.join(a)}}},\n  year = {{{d[0][:4]}}},\n  note = {{arXiv:{i}}},\n  howpublished = {{\\url{{https://arxiv.org/abs/{i}}}}}\n}}\n"
with cf.ThreadPoolExecutor(4) as p: open("paper/arxiv/refs.bib", "w").write("\n".join(p.map(one, IDS)))
