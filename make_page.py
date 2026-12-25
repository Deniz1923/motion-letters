# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""Writes docs/index.html (the public demo) and docs/preview.png from the 30 test puzzles and the recorded answers."""
import base64, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import motion

SEEDS = range(3000, 3030)
KAGGLE = {"claude-opus-5-5-default": "Claude Opus 5.5", "claude-haiku-5-5": "Claude Haiku 5.5",
          "gpt-6-luna": "GPT-6 Luna", "grok-4.7": "Grok 4.7", "gemini-3.8-flash": "Gemini 3.8 Flash"}
said = {}
for r in motion.load():
    if r["seed"] in SEEDS and r["px"] == 5 and not r["error"]:
        said[{"opus": "Claude Opus 5.6", "gpt-6.3-astra": "GPT-6.3 Astra"}[r["model"]], r["seed"]] = motion.parse(r["raw"], 1)
for line in (motion.HERE / "kaggle_results.jsonl").open():
    r = json.loads(line)
    if r["model"] in KAGGLE:  # Astra's Kaggle run is incomplete, so its Codex run is used
        said[KAGGLE[r["model"]], r["seed"]] = r["got"]
models = ["GPT-6.3 Astra", "Claude Opus 5.6", *KAGGLE.values()]
items = []
for s in SEEDS:
    code, m, frames = motion.make(40, 1, 0, s)
    items.append({"a": code, "m": [said[name, s] for name in models],
                  "f": base64.b64encode(np.packbits(np.array(frames)).tobytes()).decode()})
for k, name in enumerate(models):
    print(name, sum(i["m"][k] == i["a"] for i in items), "/", len(items))
html = (motion.HERE / "page_template.html").read_text()
for key, value in {"__ITEMS__": items, "__MODELS__": models, "__SHAPE__": [len(frames), *m.shape]}.items():
    html = html.replace(key, json.dumps(value))
(motion.HERE / "docs/index.html").write_text(html.replace("__ABC__", motion.ABC))

card = Image.new("RGB", (1200, 630), "#191919")
card.paste(motion.images(motion.make(40, 1, 0, 3001)[2], 7)[0], (40, 105))
d = ImageDraw.Draw(card)
f = lambda n: ImageFont.truetype(motion.FONT, n)
d.multiline_text((590, 150), "There is a\nletter in here.", fill="#e6e6e6", font=f(60), spacing=14)
d.multiline_text((590, 350), "You see it when it moves.\nAI mostly does not.\n\nHuman 30/30, best model 17/30", fill="#ffb454", font=f(32), spacing=12)
card.save(motion.HERE / "docs/preview.png")
