# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Wire-tracing benchmark: which source feeds each bulb?

  uv run bench.py test
  uv run bench.py show  -k 8 -d 6 --seed 1 --out x.png
  uv run bench.py run   -k 8 -d 6 -n 5 --model opus --mode image
  uv run bench.py score
"""
import argparse, base64, io, json, random, re, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

RESULTS = Path(__file__).with_name("wires.jsonl")
FONT = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
ROW, TRACK, SW, TOP, LEFT = 48, 12, 30, 40, 50

PROMPT = """{intro}

Power flows left to right from the lettered sources to the numbered bulbs. An open switch blocks the power on its wire.
For every bulb 1..{k}, give the letter of the source that powers it, or - if an open switch blocks it.
Work carefully. End with one line in exactly this form, covering every bulb:
ANSWER: 1=A 2=- 3=C ..."""
IMAGE_INTRO = ("The image shows a wiring diagram. Wires that cross without a black dot are NOT connected; "
               "a black dot marks a junction where one wire splits. Each pair of hollow circles is a switch: "
               "closed if a straight line joins the circles, open if the lever is tilted up.")


def make(k, d, seed):
    """Each layer: feed[j] = row on the left feeding row j on the right; closed[j] = its switch."""
    rng = random.Random(f"{k}-{d}-{seed}")
    p_closed = 0.65 ** (1 / d)  # about 35% of bulbs end up dark at any depth
    layers = []
    for _ in range(d):
        feed = rng.sample(range(k), k)
        if rng.random() < 0.5:
            a, b = rng.sample(range(k), 2)
            feed[a] = feed[b]  # one wire splits, another dead-ends
        tracks = rng.sample(range(k), k)
        layers.append((feed, [rng.random() < p_closed for _ in range(k)], tracks))
    return layers


def solve(k, layers):
    state = [chr(65 + i) for i in range(k)]
    for feed, closed, _ in layers:
        state = [state[f] if c else "-" for f, c in zip(feed, closed)]
    return state


def geometry(k, layers):
    """Drawn wire segments, junction dots and switches (x, y, closed)."""
    segs, dots, switches = [], [], []
    x = LEFT
    for n, (feed, closed, tracks) in enumerate(layers):
        # left and right pins sit on interleaved rows, so horizontal wires never overlap
        yl = [TOP + i * ROW + (n % 2) * ROW // 2 for i in range(k)]
        yr = [TOP + i * ROW + ((n + 1) % 2) * ROW // 2 for i in range(k)]
        x1 = x + TRACK * (k + 1)
        for i in range(k):
            targets = [yr[j] for j in range(k) if feed[j] == i]
            if not targets:
                segs.append((x, yl[i], x + 6, yl[i]))
                continue
            tx = x + TRACK * (tracks[i] + 1)
            ys = sorted(targets + [yl[i]])
            segs.append((x, yl[i], tx, yl[i]))
            segs.append((tx, ys[0], tx, ys[-1]))
            segs += [(tx, y, x1, y) for y in targets]
            dots += [(tx, y) for y in ys[1:-1]]
        switches += [(x1, yr[j], closed[j]) for j in range(k)]
        x = x1 + SW
    return segs, dots, switches, x, yr


def render(k, layers):
    segs, dots, switches, xend, yend = geometry(k, layers)
    im = Image.new("RGB", (xend + 60, TOP * 2 + k * ROW), "white")
    dr, font = ImageDraw.Draw(im), ImageFont.truetype(FONT, 18)
    for s in segs:
        dr.line(s, fill="black", width=2)
    for x, y in dots:
        dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill="black")
    for x, y, closed in switches:
        a, b = x + 4, x + SW - 4
        dr.line((a, y, b, y) if closed else (a, y, b - 4, y - 14), fill="black", width=2)
        for c in (a, b):
            dr.ellipse((c - 4, y - 4, c + 4, y + 4), fill="white", outline="black", width=2)
    for i in range(k):
        dr.text((LEFT - 12, TOP + i * ROW), chr(65 + i), fill="black", font=font, anchor="rm")
        y = yend[i]
        dr.ellipse((xend, y - 14, xend + 28, y + 14), outline="black", width=2, fill="#fff3b0")
        dr.text((xend + 14, y), str(i + 1), fill="black", font=font, anchor="mm")
    return im


def as_text(k, layers):
    out = [f"A wiring diagram has {k} rows and {len(layers)} stages. Source A enters stage 1 on row 1, B on row 2, "
           "and so on. Each stage lists, for each output row, the input row that feeds it and its switch. "
           f"Output rows of one stage are the input rows of the next. Bulb i is output row i of stage {len(layers)}."]
    for n, (feed, closed, _) in enumerate(layers, 1):
        out.append(f"Stage {n}: " + "; ".join(
            f"row {j + 1} from row {f + 1}, switch {'closed' if c else 'open'}"
            for j, (f, c) in enumerate(zip(feed, closed))))
    return "\n".join(out)


def parse(text, k):
    """List of k answers, or None if there is no complete ANSWER line."""
    tail = re.split(r"ANSWER", text or "")
    if len(tail) < 2:
        return None
    got = {int(a): b for a, b in re.findall(r"(\d+)\s*[=:]\s*([A-Z]\b|[-–—])", tail[-1])}
    if set(got) != set(range(1, k + 1)):
        return None
    return [got[i] if got[i].isalpha() else "-" for i in range(1, k + 1)]


def image_block(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return {"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": base64.b64encode(buf.getvalue()).decode()}}


def ask(job):
    k, d, seed, model, effort, mode = job
    layers = make(k, d, seed)
    content = [{"type": "text", "text": PROMPT.format(
        k=k, intro=IMAGE_INTRO if mode == "image" else as_text(k, layers))}]
    if mode == "image":
        content.insert(0, image_block(render(k, layers)))
    return dict(k=k, d=d, seed=seed, model=model, effort=effort, mode=mode) | call(content, model, effort)


# everything that could run code, open files or reach the web; the solver may only look and think
CODEX_OFF = ("shell_tool unified_exec view_image image_generation browser_use browser_use_external in_app_browser apps "
             "plugins remote_plugin sleep_tool tool_suggest code_mode code_mode_only code_mode_host goals "
             "multi_agent multi_agent_v2").split()


def call_codex(content, model, effort):
    """Same contract as call(), through the Codex CLI. tools lists what the model tried to call.
    Its code tool stays listed but every call fails (code_mode_host is off), so nothing runs."""
    with tempfile.TemporaryDirectory() as cwd:
        cmd = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
               "-s", "read-only", "-C", cwd, "-m", model, "-c", f'model_reasoning_effort="{effort}"', "-c", 'web_search="disabled"']
        for f in CODEX_OFF:
            cmd += ["--disable", f]
        images = [b for b in content if b["type"] == "image"]
        for i, b in enumerate(images):
            path = Path(cwd, f"frame{i + 1}.png")
            path.write_bytes(base64.b64decode(b["source"]["data"]))
            cmd += ["-i", str(path)]
        start = time.time()
        try:
            p = subprocess.run([*cmd, "-"], input="\n".join(b["text"] for b in content if b["type"] == "text"),
                               capture_output=True, text=True, cwd=cwd, timeout=1500)
        except subprocess.TimeoutExpired as e:
            return dict(raw=None, error=repr(e)[:300])
    events = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    items = [e["item"] for e in events if e.get("type") == "item.completed"]
    text = [i["text"] for i in items if i["type"] == "agent_message"]
    usage = next((e["usage"] for e in events if e.get("type") == "turn.completed"), None)
    bad = [str(e)[:300] for e in events if e.get("type") in ("error", "turn.failed")]
    ok = p.returncode == 0 and text and usage
    return dict(raw=text[-1] if text else None, error=None if ok else (bad or [p.stderr[-300:] or "no output"])[-1],
                usage=usage, ms=round(1000 * (time.time() - start)), models=[model],
                tools=[i["type"] for i in items if i["type"] not in ("agent_message", "reasoning", "error")],
                notes=[str(i)[:300] for i in items if i["type"] == "error"])


def call(content, model, effort):
    if model.startswith("gpt-"):
        return call_codex(content, model, effort)
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
    # no tools, no project files, empty cwd: the solver cannot reach this generator or run code
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config", "--safe-mode",
           "--no-session-persistence", "--system-prompt", "You solve puzzles.", "--verbose",
           "--input-format", "stream-json", "--output-format", "stream-json"]
    row = {}
    try:
        with tempfile.TemporaryDirectory() as cwd:
            p = subprocess.run(cmd, input=msg + "\n", capture_output=True, text=True, cwd=cwd, timeout=1500)
        events = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        res = next(e for e in reversed(events) if e.get("type") == "result")
        init = next((e for e in events if e.get("subtype") == "init"), {})
        row |= dict(raw=res.get("result"), error=res.get("result") if res.get("is_error") else None,
                    usage=res.get("usage"), ms=res.get("duration_ms"), tools=init.get("tools"),
                    models=list(res.get("modelUsage", {})))
    except (subprocess.TimeoutExpired, StopIteration, json.JSONDecodeError) as e:
        row |= dict(raw=None, error=repr(e)[:300])
    return row


KEY = ("k", "d", "seed", "model", "effort", "mode")


def load():
    return [json.loads(l) for l in RESULTS.open()] if RESULTS.exists() else []


def run(a):
    done = {tuple(r[x] for x in KEY) for r in load() if not r["error"]}
    jobs = [(a.k, a.d, s, a.model, a.effort, a.mode) for s in range(a.seed, a.seed + a.n)]
    with ThreadPoolExecutor(a.jobs) as pool, RESULTS.open("ab", buffering=0) as f:
        for r in pool.map(ask, [j for j in jobs if j not in done]):
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())  # one write per row: parallel runs are safe
    score()


def score():
    groups = {}
    for r in load():
        groups.setdefault((r["model"], r["effort"], r["mode"], r["k"], r["d"]), []).append(r)
    print("model effort mode k d | solved | bulbs | no-answer errors | avg output tokens")
    for g, rows in sorted(groups.items()):
        ok = [r for r in rows if not r["error"]]
        solved = bulbs = noans = 0
        for r in ok:
            truth, got = solve(r["k"], make(r["k"], r["d"], r["seed"])), parse(r["raw"], r["k"])
            noans += got is None
            solved += got == truth
            bulbs += sum(x == y for x, y in zip(got or [], truth))
        n = len(ok)
        tok = sum(r["usage"]["output_tokens"] for r in ok) // max(n, 1)
        print(*g, f"| {solved}/{n} | {bulbs}/{n * g[3]} | {noans} {len(rows) - n} | {tok}")


def solve_drawing(k, layers):
    """Second solver that sees only the drawn geometry, so it catches drawing bugs."""
    segs, dots, switches, xend, yend = geometry(k, layers)
    on = lambda p, s: s[0] <= p[0] <= s[2] and s[1] <= p[1] <= s[3]
    ends = lambda s: {(s[0], s[1]), (s[2], s[3])}
    def touch(s, t):
        return bool(ends(s) & ends(t)) or any(on(p, s) and on(p, t) for p in dots)
    for i, s in enumerate(segs):  # no two wires may lie on top of each other
        for t in segs[:i]:
            w = min(s[2], t[2]) - max(s[0], t[0])
            h = min(s[3], t[3]) - max(s[1], t[1])
            assert not (w >= 0 and h >= 0 and w + h > 0), (s, t)
    wires = segs + [(x, y, x + SW, y) for x, y, c in switches if c]
    out = ["-"] * k
    for i in range(k):
        seen, todo = set(), [w for w in wires if (w[0], w[1]) == (LEFT, TOP + i * ROW)]
        while todo:
            w = todo.pop()
            if w not in seen:
                seen.add(w)
                todo += [t for t in wires if t not in seen and touch(w, t)]
        for j, y in enumerate(yend):
            if any((xend, y) in ends(w) for w in seen):
                assert out[j] == "-"
                out[j] = chr(65 + i)
    return out


def test():
    for k, d in [(3, 1), (4, 2), (8, 6), (10, 8)]:
        for seed in range(40):
            layers = make(k, d, seed)
            assert solve(k, layers) == solve_drawing(k, layers), (k, d, seed)
    assert parse("x ANSWER: 1=A 2=- 3=C", 3) == ["A", "-", "C"]
    assert parse("**ANSWER:** 1: B, 2: –", 2) == ["B", "-"]
    assert parse("ANSWER: 1=A", 2) is None and parse("1=A 2=B", 2) is None
    print("ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["test", "show", "run", "score"])
    p.add_argument("-k", type=int, default=8, help="wires (2-26)")
    p.add_argument("-d", type=int, default=6, help="stages")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="opus")
    p.add_argument("--effort", default="medium")
    p.add_argument("--mode", choices=["image", "text"], default="image")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", default="puzzle.png")
    a = p.parse_args()
    if not 2 <= a.k <= 26 or a.d < 1:
        p.error("need 2 <= k <= 26 and d >= 1")
    if a.cmd == "show":
        layers = make(a.k, a.d, a.seed)
        render(a.k, layers).save(a.out)
        print("".join(solve(a.k, layers)))
    else:
        {"test": test, "run": lambda: run(a), "score": score}[a.cmd]()
