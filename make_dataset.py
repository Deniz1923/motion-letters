# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy", "datasets"]
# ///
"""Writes data/test-00000-of-00001.parquet: the 30 test puzzles, 8 frames each, as shown to every model."""
from datasets import Dataset, Features, Image, Sequence, Value
import motion

rows = []
for seed in range(3000, 3030):
    code, _, frames = motion.make(40, 1, 0, seed)
    rows.append({"seed": seed, "answer": code, "frames": motion.images(frames, 5)})
ds = Dataset.from_list(rows, features=Features(
    {"seed": Value("int32"), "answer": Value("string"), "frames": Sequence(Image())}))
ds.to_parquet(str(motion.HERE / "data/test-00000-of-00001.parquet"))
print(ds)
