# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""Tangled-string benchmark: follow each string from its letter to its number.

  uv run tangle.py test
  uv run tangle.py show -k 8 -m 4 --seed 1 --out x.png
  uv run tangle.py run  -k 8 -m 4 -n 5 --model opus
  uv run tangle.py score
"""
import argparse, json, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from bench import FONT, call, image_block, parse

RESULTS = Path(__file__).with_name("tangle.jsonl")
W, H, X0, X1, STEP = 1400, 900, 60, 1340, 6
NEAR, MIN_ANGLE, MIN_RADIUS = 10, 25, 28  # px, degrees, px: what keeps every crossing readable

PROMPT = """The image shows {k} strings of the same colour. Each starts at a letter on the left and ends at a number on the right.
Strings cross each other and themselves, but never join or split: at every crossing each string carries on smoothly in its own direction.
For every number 1..{k}, give the letter at the other end of its string.
Work carefully. End with one line in exactly this form, covering every number:
ANSWER: 1=A 2=C 3=B ..."""


def pin(i, k):
    return 60 + i * (H - 120) / (k - 1)


def segment(p, q):
    """Smooth curve between two (x, y, heading) points, sampled about every STEP px, without its first point."""
    d = np.hypot(q[0] - p[0], q[1] - p[1])
    t = np.linspace(0, 1, 100)[:, None]
    a, b = np.array(p[:2], float), np.array(q[:2], float)
    ta, tb = (d * np.array([np.cos(r[2]), np.sin(r[2])]) for r in (p, q))
    c = (2*t**3 - 3*t**2 + 1) * a + (t**3 - 2*t**2 + t) * ta + (3*t**2 - 2*t**3) * b + (t**3 - t**2) * tb
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    u = np.linspace(0, s[-1], max(round(s[-1] / STEP), 2) + 1)[1:]
    return np.c_[np.interp(u, s, c[:, 0]), np.interp(u, s, c[:, 1])]


def tangents(c):
    g = np.gradient(c, axis=0)
    return g / np.hypot(*g.T)[:, None]


def readable(c, others, start=0):
    """No sharp bends, no shallow crossings or side-by-side runs, never three strands at one spot.
    Only checks the part of c from sample `start` on."""
    t, start = tangents(c), max(start - 2, 0)
    n, tn = c[start:], t[start:]
    if n[:, 0].min() < X0 - 1 or n[:, 0].max() > X1 + 1 or n[:, 1].min() < 20 or n[:, 1].max() > H - 20:
        return False
    if np.abs(tn[:-1, 0] * tn[1:, 1] - tn[:-1, 1] * tn[1:, 0]).max() > STEP / MIN_RADIUS:
        return False
    count = np.zeros(len(n), int)
    for o in [c, *others]:
        near = np.hypot(n[:, None, 0] - o[None, :, 0], n[:, None, 1] - o[None, :, 1]) < NEAR
        if o is c:
            near &= np.abs(np.arange(start, len(c))[:, None] - np.arange(len(c))[None]) > 12
        u = t if o is c else tangents(o)
        sin = np.abs(tn[:, None, 0] * u[None, :, 1] - tn[:, None, 1] * u[None, :, 0])
        if (near & (sin < np.sin(np.radians(MIN_ANGLE)))).any():
            return False
        count += near.any(axis=1)
    return count.max() <= 1


def string(rng, y0, y1, m, others):
    """Grow one string waypoint by waypoint, stepping back when stuck. None if it does not fit."""
    path = [((X0 + 30, y0, 0.0), np.c_[np.arange(X0, X0 + 31, STEP), np.full(6, y0)])]
    for _ in range(1500):
        (x, y, h), c = path[-1]
        if len(path) <= m:
            r, a = rng.uniform(180, 450), h + rng.uniform(-1.5, 1.5)
            q = (x + r * np.cos(a), y + r * np.sin(a), a + rng.uniform(-1.2, 1.2))
        else:
            q = (X1, y1, 0.0)
        new = np.vstack([c, segment((x, y, h), q)])
        if readable(new, others, len(c)):
            if len(path) > m:
                return new
            path.append((q, new))
        elif len(path) > 1 and (len(path) > m or rng.random() < 0.03):
            path.pop()
    return None


def make(k, m, seed):
    """k strings with m random waypoints each. Returns (ends, curves): string i ends at number ends[i]+1."""
    rng = random.Random(f"tangle-{k}-{m}-{seed}")
    while True:
        ends, curves = rng.sample(range(k), k), []
        for i in range(k):
            c = string(rng, pin(i, k), pin(ends[i], k), m, curves)
            if c is None:
                break  # stuck: start the whole puzzle again
            curves.append(c)
        else:
            return ends, curves


def solve(ends):
    return [chr(65 + ends.index(j)) for j in range(len(ends))]


def render(curves):
    k, z = len(curves), 3  # draw at 3x and shrink for smooth lines
    im = Image.new("RGB", (W * z, H * z), "white")
    dr, font = ImageDraw.Draw(im), ImageFont.truetype(FONT, 22 * z)
    for c in curves:
        dr.line([(x * z, y * z) for x, y in c], fill="black", width=3 * z, joint="curve")
    for i in range(k):
        y = pin(i, k) * z
        dr.text(((X0 - 12) * z, y), chr(65 + i), fill="black", font=font, anchor="rm")
        dr.text(((X1 + 12) * z, y), str(i + 1), fill="black", font=font, anchor="lm")
    return im.resize((W, H), Image.LANCZOS)


KEY = ("k", "m", "seed", "model", "effort")


def ask(job):
    k, m, seed, model, effort = job
    ends, curves = make(k, m, seed)
    content = [image_block(render(curves)), {"type": "text", "text": PROMPT.format(k=k)}]
    # the truth is stored so a later generator change cannot silently rescore old answers
    return dict(zip(KEY, job)) | {"truth": solve(ends)} | call(content, model, effort)


def load():
    return [json.loads(l) for l in RESULTS.open()] if RESULTS.exists() else []


def run(a):
    done = {tuple(r[x] for x in KEY) for r in load() if not r["error"]}
    jobs = [(a.k, a.m, s, a.model, a.effort) for s in range(a.seed, a.seed + a.n)]
    with ThreadPoolExecutor(a.jobs) as pool, RESULTS.open("ab", buffering=0) as f:
        for r in pool.map(ask, [j for j in jobs if j not in done]):
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
    score()


def score():
    groups = {}
    for r in load():
        groups.setdefault((r["model"], r["effort"], r["k"], r["m"]), []).append(r)
    print("model effort k m | solved | strings | no-answer errors | avg output tokens")
    for g, rows in sorted(groups.items()):
        ok = [r for r in rows if not r["error"]]
        got = [parse(r["raw"], r["k"]) for r in ok]
        solved = sum(a == r["truth"] for a, r in zip(got, ok))
        hits = sum(x == y for a, r in zip(got, ok) for x, y in zip(a or [], r["truth"]))
        n = len(ok)
        tok = sum(r["usage"]["output_tokens"] for r in ok) // max(n, 1)
        print(*g, f"| {solved}/{n} | {hits}/{n * g[2]} | {got.count(None)} {len(rows) - n} | {tok}")


def test():
    ends, curves = make(5, 2, 0)
    assert make(5, 2, 0)[0] == ends  # same seed, same puzzle
    for i, c in enumerate(curves):  # drawn ends match the answer key
        assert np.allclose(c[0], (X0, pin(i, 5))) and np.allclose(c[-1], (X1, pin(ends[i], 5)))
        assert solve(ends)[ends[i]] == chr(65 + i)
        assert readable(c, curves[:i] + curves[i + 1:])  # the finished puzzle obeys the rules as a whole
    line = lambda y0, y1: np.c_[np.linspace(X0, X1, 230), np.linspace(y0, y1, 230)]
    assert readable(line(100, 800), [line(800, 100)])  # clean X crossing
    assert not readable(line(400, 420), [line(420, 400)])  # shallow crossing
    assert not readable(line(100, 800), [line(800, 100), line(450, 450)])  # three at one spot
    print("ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["test", "show", "run", "score"])
    p.add_argument("-k", type=int, default=8, help="strings (2-26)")
    p.add_argument("-m", type=int, default=4, help="waypoints per string: more means more wandering")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="opus")
    p.add_argument("--effort", default="medium")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", default="puzzle.png")
    a = p.parse_args()
    if not 2 <= a.k <= 26 or a.m < 1:
        p.error("need 2 <= k <= 26 and m >= 1")
    if a.cmd == "show":
        ends, curves = make(a.k, a.m, a.seed)
        render(curves).save(a.out)
        print("".join(solve(ends)))
    else:
        {"test": test, "run": lambda: run(a), "score": score}[a.cmd]()
