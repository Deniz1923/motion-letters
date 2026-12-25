# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Shortest-tour benchmark without tools. Score: % longer than the best known tour, so there is no easy 100%.

  uv run tour.py test
  uv run tour.py run -n 100 --count 5 --model opus
  uv run tour.py score
"""
import argparse, json, math, random, re, statistics, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from bench import call

HERE = Path(__file__).parent
RESULTS, REF = HERE / "tour.jsonl", HERE / "tour_ref"
KEY = ("n", "seed", "model", "effort")

PROMPT = """Here are {n} points as number: x,y
{points}
Find a closed tour that visits every point exactly once and is as short as you can make it (straight-line distances). The score is the tour length.
End with one line starting with ANSWER: followed by all point numbers in visiting order, separated by commas."""


def make(n, seed):
    rng = random.Random(f"tour{n}-{seed}")
    return [(rng.randrange(1000), rng.randrange(1000)) for _ in range(n)]


def length(points, tour):
    return sum(math.dist(points[a - 1], points[b - 1]) for a, b in zip(tour, tour[1:] + tour[:1]))


def build():
    src = HERE / "tour_ref.cpp"
    if not REF.exists() or REF.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["g++", "-O2", "-o", REF, src], check=True)


def best_known(points, seconds=5):
    text = f"{len(points)} {seconds}\n" + "\n".join(f"{x} {y}" for x, y in points)
    out = subprocess.run([REF], input=text, capture_output=True, text=True, check=True).stdout
    return list(map(int, out.split()))


def nearest(points):
    tour, left = [1], set(range(2, len(points) + 1))
    while left:
        tour.append(min(left, key=lambda j: math.dist(points[tour[-1] - 1], points[j - 1])))
        left.remove(tour[-1])
    return tour


def parse(text, n):
    """The tour, or None unless it visits every point exactly once."""
    tail = (text or "").split("ANSWER")
    t = list(map(int, re.findall(r"\d+", tail[-1]))) if len(tail) > 1 else []
    if len(t) == n + 1 and t[0] == t[-1]:
        t.pop()
    return t if sorted(t) == list(range(1, n + 1)) else None


def ask(job):
    n, seed, model, effort = job
    points = make(n, seed)
    prompt = PROMPT.format(n=n, points="\n".join(f"{i}: {x},{y}" for i, (x, y) in enumerate(points, 1)))
    return dict(zip(KEY, job)) | {"points": points, "best": best_known(points)} | call(
        [{"type": "text", "text": prompt}], model, effort)


def load():
    return [json.loads(l) for l in RESULTS.open()] if RESULTS.exists() else []


def run(a):
    build()
    done = {tuple(r[x] for x in KEY) for r in load() if not r["error"]}
    jobs = [(a.n, s, a.model, a.effort) for s in range(a.seed, a.seed + a.count)]
    with ThreadPoolExecutor(a.jobs) as pool, RESULTS.open("ab", buffering=0) as f:
        for x in as_completed([pool.submit(ask, j) for j in jobs if j not in done]):
            f.write((json.dumps(x.result(), ensure_ascii=False) + "\n").encode())
    score()


def score():
    groups = {}
    for r in load():
        groups.setdefault((r["model"], r["effort"], r["n"]), []).append(r)
    print("model effort n | valid | matched best | median % over best (each) | nearest-neighbour % | errors | avg output tokens")
    for g, rows in sorted(groups.items()):
        ok = [r for r in rows if not r["error"]]
        over = lambda r, t: 100 * (length(r["points"], t) / length(r["points"], r["best"]) - 1)
        gaps = sorted(over(r, t) for r in ok if (t := parse(r["raw"], r["n"])))
        nn = statistics.median(over(r, nearest(r["points"])) for r in ok) if ok else 0
        print(*g, f"| {len(gaps)}/{len(ok)} | {sum(x < 0.01 for x in gaps)} |",
              f"{statistics.median(gaps):.1f}" if gaps else "-", [round(x, 1) for x in gaps],
              f"| {nn:.1f} | {len(rows) - len(ok)} | {sum(r['usage']['output_tokens'] for r in ok) // max(len(ok), 1)}")


def test():
    build()
    rng = random.Random(0)
    ring = [(500 + 400 * math.cos(i * math.pi / 15), 500 + 400 * math.sin(i * math.pi / 15)) for i in range(30)]
    rng.shuffle(ring)  # on a circle the best tour is known exactly
    assert abs(length(ring, best_known(ring, 1)) - 30 * 800 * math.sin(math.pi / 30)) < 1e-2
    pts = make(100, 0)
    best = best_known(pts, 1)
    assert sorted(best) == list(range(1, 101)) and length(pts, best) < length(pts, nearest(pts))
    assert parse("ANSWER: 1, 3, 2, 1", 3) == [1, 3, 2] and parse("ANSWER: 1,2,2", 3) is None and parse("1,2,3", 3) is None
    print("ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["test", "run", "score"])
    p.add_argument("-n", type=int, default=100, help="points (at least 8)")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="opus")
    p.add_argument("--effort", default="medium")
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    if a.n < 8:
        p.error("need n >= 8")
    {"test": test, "run": lambda: run(a), "score": score}[a.cmd]()
