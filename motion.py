# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""Letters visible only in motion. Every single frame is pure noise; played as an animation, the letter pops out.

  uv run motion.py test
  uv run motion.py run --cells 20 --count 10 --seed 0 --model opus
  uv run motion.py score
  uv run motion.py page --cells 20 --count 20 --seed 1000     # human test, writes human.html
"""
import argparse, base64, io, json, math, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from models import FONT, call, image_block

HERE = Path(__file__).parent
RESULTS = HERE / "motion.jsonl"
KEY = ("cells", "letters", "flip", "px", "seed", "model", "effort")
ABC = "ACEFHJKLMNPRTUVXY"  # no pairs that look alike, such as O/Q or I/1
FRAMES = 8

PROMPT = """These are {t} consecutive frames of a black and white animation, in order. Each frame alone is random noise.
Inside {what}, the dot pattern shifts one cell to the right every frame. Everywhere else it shifts one cell to the left.{flip}
{ask} Only these letters are used: {abc}.
Work carefully. If unsure, give your best guess. End with one line in exactly this form:
ANSWER: {form}"""


def mask(code, cells):
    """True inside the letters, which are `cells` cells high."""
    font, w = ImageFont.truetype(FONT, 400), 380
    im = Image.new("L", (w * len(code), 292), 0)
    for i, c in enumerate(code):
        # J hangs below the line in this font: shrink it to fit, or its hook is cut off and it reads as I
        f, y = (font.font_variant(size=316), 230) if c == "J" else (font, 292)
        ImageDraw.Draw(im).text((w * i + w // 2, y), c, fill=255, font=f, anchor="ms")
    im = im.resize((round(im.width * cells / 292), cells), Image.BOX)
    return np.pad(np.array(im) > 127, max(cells // 4, 2))


def make(cells, letters, flip, seed):
    """Returns (answer, mask, frames as boolean arrays)."""
    rng = np.random.default_rng([cells, letters, seed])
    code = "".join(rng.choice(list(ABC), letters))
    m = mask(code, cells)
    rows, cols = m.shape
    a, b = rng.integers(0, 2, (2, rows, cols + FRAMES)).astype(bool)
    frames = [np.where(m, a[:, FRAMES - 1 - t:FRAMES - 1 - t + cols], b[:, t:t + cols]) for t in range(FRAMES)]
    return code, m, [f ^ (rng.random(m.shape) < flip / 100) for f in frames]


def images(frames, px=0):
    """px: size of one noise cell on screen, 0 = as large as fits 960x640."""
    rows, cols = frames[0].shape
    z = px or max(1, min(960 // cols, 640 // rows))
    return [Image.fromarray(np.where(f, 230, 25).astype(np.uint8)).resize((cols * z, rows * z), Image.NEAREST)
            for f in frames]


def parse(text, letters):
    tail = (text or "").split("ANSWER")
    m = re.search(rf"\b[A-Z]{{{letters}}}\b", tail[-1]) if len(tail) > 1 else None
    return m and m[0]


def ask(job):
    cells, letters, flip, px, seed, model, effort = job
    code, _, frames = make(cells, letters, flip, seed)
    one = letters == 1
    prompt = PROMPT.format(t=FRAMES, abc=" ".join(ABC), form="ABCDEFGH"[:letters],
                           flip=f" In every frame, {flip}% of the cells are also flipped at random." if flip else "",
                           what="one large capital letter" if one else f"{letters} large capital letters standing side by side",
                           ask="Which letter is it?" if one else "Which letters are they, left to right?")
    return dict(zip(KEY, job)) | {"truth": code} | call(
        [*map(image_block, images(frames, px)), {"type": "text", "text": prompt}], model, effort)


def load():
    return [json.loads(l) for l in RESULTS.open()] if RESULTS.exists() else []


def run(a):
    done = {tuple(r[x] for x in KEY) for r in load() if not r["error"]}
    jobs = [(a.cells, a.letters, a.flip, a.px, s, a.model, a.effort) for s in range(a.seed, a.seed + a.count)]
    with ThreadPoolExecutor(a.jobs) as pool, RESULTS.open("ab", buffering=0) as f:
        for x in as_completed([pool.submit(ask, j) for j in jobs if j not in done]):
            f.write((json.dumps(x.result(), ensure_ascii=False) + "\n").encode())
    score()


def interval(k, n):
    """Wilson 95% interval in percent."""
    if not n:
        return 0, 0
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return tuple(round(100 * (mid + s * half) / (1 + z * z / n)) for s in (-1, 1))


def score():
    groups = {}
    for r in load():  # seeds below 1000 were used for tuning, the rest are the real test
        part = "tune" if r["seed"] < 1000 else "TEST"
        groups.setdefault((part, r["model"], r["effort"], r["cells"], r["letters"], r["flip"], r["px"]), []).append(r)
    print("set model effort cells letters flip px | solved | % (95% interval) | no answer, errors | avg output tokens")
    for g, rows in sorted(groups.items()):
        ok = [r for r in rows if not r["error"]]
        got = [parse(r["raw"], r["letters"]) for r in ok]
        k, n = sum(x == r["truth"] for x, r in zip(got, ok)), len(ok)
        print(*g, f"| {k}/{n} | {100 * k / max(n, 1):.0f}% {interval(k, n)} | {got.count(None)}, {len(rows) - n} |",
              sum(r["usage"]["output_tokens"] for r in ok) // max(n, 1))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Which letter?</title>
<style>body{font:18px system-ui;background:#fff;color:#111;max-width:1000px;margin:24px auto;padding:0 16px;text-align:center}
canvas{max-width:100%;height:auto;image-rendering:pixelated}button{font:600 20px system-ui;min-width:48px;padding:10px;margin:4px;cursor:pointer}
pre{white-space:pre-wrap;text-align:left;background:#eee;padding:12px}</style>
<h1>Which letter?</h1><p id="info">A large letter is hidden in the noise and shows only through motion. Click the letter you see, or press its key.<br>
If you cannot see one, press "Cannot see it". Answers appear at the end.<br><b>Warning:</b> the picture flickers fast. Do not start if you have photosensitive epilepsy.</p>
<button id="go">Start</button><div id="game" hidden><p id="n" aria-live="polite"></p><canvas id="c"></canvas><p id="w" aria-live="polite" style="min-height:1.5em;font-weight:700"></p><div id="keys"></div></div><pre id="out" hidden></pre>
<script>
const Q=__DATA__,ABC="__ABC__",$=i=>document.getElementById(i),x=$("c").getContext("2d");let i=-1,w="",t0,pics=[],f=0,log=[];
async function next(){pics=[];if(++i==Q.length)return end();const p=await Promise.all(Q[i].f.map(s=>{const m=new Image();m.src="data:image/png;base64,"+s;return m.decode().then(()=>m)}));
$("c").width=p[0].width;$("c").height=p[0].height;$("n").textContent=(i+1)+" / "+Q.length;pics=p;f=0;t0=performance.now()}
let last=0;requestAnimationFrame(function draw(t){if(pics.length&&t-last>=(Q[i].ms||100)-4){last=t;x.drawImage(pics[f++%pics.length],0,0)}requestAnimationFrame(draw)});
function pick(l){if(!pics.length)return;w=l=="?"?"?".repeat(atob(Q[i].a).length):w+l;$("w").textContent=w;if(w.length<atob(Q[i].a).length)return;l=w;w="";$("w").textContent="";log.push({seed:(Q[i].v||"")+Q[i].s,truth:atob(Q[i].a),got:l,sec:+((performance.now()-t0)/1000).toFixed(1)});next()}
function end(){$("game").hidden=true;const k=log.filter(r=>r.truth==r.got).length,s=log.map(r=>r.sec).sort((a,b)=>a-b);$("out").hidden=false;
$("out").textContent=`Correct: ${k}/${log.length}, median time ${s[s.length>>1]} s\\n`+log.map(r=>`${r.seed}:${r.truth}>${r.got} ${r.sec}s`).join("  ")}
for(const l of ABC+"?"){const b=document.createElement("button");b.textContent=l=="?"?"Cannot see it":l;b.onclick=()=>pick(l);$("keys").append(b)}
addEventListener("keydown",e=>{const l=e.key.toUpperCase();if(!e.repeat&&!e.ctrlKey&&!e.metaKey&&ABC.includes(l)&&l.length==1)pick(l)});
$("go").onclick=()=>{$("go").hidden=true;$("info").hidden=true;$("game").hidden=false;next()};
</script></html>"""


def page(a):
    data = []
    for s in range(a.seed, a.seed + a.count):
        code, _, frames = make(a.cells, a.letters, a.flip, s)
        pngs = []
        for im in images(frames, a.px):
            buf = io.BytesIO()
            im.save(buf, "PNG")
            pngs.append(base64.b64encode(buf.getvalue()).decode())
        data.append({"s": s, "a": base64.b64encode(code.encode()).decode(), "f": pngs})
    out = HERE / "human.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(data)).replace("__ABC__", ABC))
    print(out)


def test():
    for cells, flip in ((14, 0), (20, 0), (40, 0), (40, 20), (80, 25)):
        for seed in range(10):
            code, m, fr = make(cells, 1, flip, seed)
            # the frames alone give the letter away: compare how well each cell fits a right or a left shift
            fit = np.zeros(m.shape)
            for p, q in zip(fr, fr[1:]):
                fit[:, 1:-1] += (q[:, 1:-1] == p[:, :-2]).astype(int) - (q[:, 1:-1] == p[:, 2:])
            best = max(ABC, key=lambda c: (fit * np.where(mask(c, cells), 1, -1)).sum())
            assert best == code, (cells, flip, seed, code, best)
    for c in ABC:  # no letter may be cut off at the top or bottom
        box = ImageFont.truetype(FONT, 316 if c == "J" else 400).getbbox(c, anchor="ms")
        assert box[1] + (230 if c == "J" else 292) >= -8 and box[3] <= (70 if c == "J" else 8), (c, box)
    # one frame alone carries nothing: inside and outside are equally bright
    inside = np.concatenate([f[m] for s in range(60) for _, m, fr in [make(40, 1, 0, s)] for f in fr[:1]])
    assert abs(inside.mean() - 0.5) < 0.02
    assert parse("so A.\n**ANSWER:** K", 1) == "K" and parse("ANSWER: AB", 1) is None and parse("K", 1) is None
    print("ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["test", "run", "score", "page"])
    p.add_argument("--cells", type=int, default=20, help="letter height in noise cells")
    p.add_argument("--letters", type=int, default=1, choices=range(1, 9))
    p.add_argument("--flip", type=int, default=0, choices=range(0, 50), metavar="0-49", help="%% of cells flipped per frame")
    p.add_argument("--px", type=int, default=0, help="screen pixels per noise cell, 0 = fit")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="opus")
    p.add_argument("--effort", default="medium")
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    {"test": test, "run": lambda: run(a), "score": score, "page": lambda: page(a)}[a.cmd]()
