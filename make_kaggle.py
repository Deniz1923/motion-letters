# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""Writes kaggle_task.py: the 30 test letters packed into one self-contained Kaggle benchmark task."""
import base64, json
import numpy as np
import motion

CELLS, PX, SEEDS = 40, 5, range(3000, 3030)
items, shape = [], None
for s in SEEDS:
    code, m, frames = motion.make(CELLS, 1, 0, s)
    shape = (len(frames), *m.shape)
    items.append([s, code, base64.b64encode(np.packbits(np.array(frames)).tobytes()).decode()])
prompt = motion.PROMPT.format(t=motion.FRAMES, abc=" ".join(motion.ABC), form="A", flip="",
                              what="one large capital letter", ask="Which letter is it?")
out = motion.HERE / "kaggle_task.py"
out.write_text((motion.HERE / "kaggle_template.py").read_text()
               .replace("__SHAPE__", repr(shape)).replace("__PX__", str(PX))
               .replace("__PROMPT__", repr(prompt)).replace("__ITEMS__", json.dumps(items)))
print(out, out.stat().st_size, "bytes")
