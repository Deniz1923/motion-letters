# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""Which motion settings can a human actually see? Writes human.html with the variants shuffled. Uses no model calls."""
import base64, io, json, random
import numpy as np
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1]))
import motion

# name: (kind, cells, flip %, frames, ms per frame)
VARIANTS = {
    "A": ("drift", 40, 15, 8, 100),   # the setting that failed on the first human test
    "B": ("drift", 40, 0, 8, 100),
    "C": ("drift", 40, 0, 24, 40),
    "D": ("drift", 80, 0, 24, 40),
    "E": ("twinkle", 40, 0, 8, 100),
    "F": ("twinkle", 80, 0, 8, 100),
    "G": ("twinkle", 80, 10, 8, 100),
}


def make(kind, cells, flip, frames, seed):
    motion.FRAMES = frames
    if kind == "drift":
        return motion.make(cells, 1, flip, seed)
    # twinkle: the letter is redrawn as fresh noise every frame, the background stands still
    rng = np.random.default_rng([cells, flip, seed, 7])
    code = str(rng.choice(list(motion.ABC)))
    m = motion.mask(code, cells)
    back = rng.random(m.shape) < 0.5
    return code, m, [np.where(m, rng.random(m.shape) < 0.5, back) ^ (rng.random(m.shape) < flip / 100)
                     for _ in range(frames)]


items = []
for name, (kind, cells, flip, frames, ms) in VARIANTS.items():
    for seed in range(5000, 5003):
        code, m, fr = make(kind, cells, flip, frames, seed)
        if kind == "twinkle":  # the frames alone must give the letter away
            change = sum((p != q).astype(int) for p, q in zip(fr, fr[1:]))
            change = change - change.mean()
            fits = {c: np.corrcoef(change.ravel(), motion.mask(c, cells).ravel())[0, 1] for c in motion.ABC}
            assert max(fits, key=fits.get) == code, (name, seed)
        pngs = []
        for im in motion.images(fr):
            buf = io.BytesIO()
            im.save(buf, "PNG")
            pngs.append(base64.b64encode(buf.getvalue()).decode())
        items.append({"v": name, "s": seed, "ms": ms, "a": base64.b64encode(code.encode()).decode(), "f": pngs})
random.Random(1).shuffle(items)
out = motion.HERE / "human.html"
out.write_text(motion.PAGE.replace("__DATA__", json.dumps(items)).replace("__ABC__", motion.ABC))
print(out, len(items), "items")
