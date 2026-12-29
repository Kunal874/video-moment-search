"""python dev/calibrate.py --index index --queries dev/calibration.json --verifier Qwen/Qwen3.5-2B --out margins.json

Records the verifier's margin for every candidate frame (no early stop) and shows what each cut-off would do.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import main  # noqa: E402

p = argparse.ArgumentParser()
for name in ("index", "queries", "verifier", "out"):
    p.add_argument(f"--{name}", required=True)
a = p.parse_args()
labels = json.loads((Path(__file__).parent / "labels.json").read_text())
index, verifier, rows = main.Index(a.index), main.Verifier(a.verifier), {}
for q in json.loads(Path(a.queries).read_text()):
    text = main.requested_event(q["text"])
    views, scores = index.score(text)
    rows[q["id"]] = [[*index.frames[i], round(verifier.margin(index.images(views, i), text), 3)]
                     for i in main.top_moments(scores, index.frames)]
Path(a.out).write_text("{\n" + ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in rows.items()) + "\n}\n")

right = lambda q, m: any(m[0] == v and s <= m[1] <= e for v, s, e in labels[q])
present, absent = [q for q in rows if labels[q]], [q for q in rows if not labels[q]]
print(f"{a.verifier}: {len(present)} present, {len(absent)} absent\n  cut   kept  right moment  absent rejected")
for c in np.arange(-2, 2.01, 0.25):
    first = {q: next((m for m in rows[q] if m[2] >= c), None) for q in rows}
    print(f"{c:+5.2f}  {sum(first[q] is not None for q in present):4}  {sum(bool(first[q]) and right(q, first[q]) for q in present):12}  {sum(first[q] is None for q in absent):15}")
