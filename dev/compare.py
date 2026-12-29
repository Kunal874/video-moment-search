"""Top five moments per query, before and after a change, as one image.

python dev/compare.py --videos DIR --index index --queries q.json --before before_top5.json --out-json after_top5.json --out sheet.jpg
Green border = inside a labelled interval, red = outside. Moments are at least 2 s apart.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open_clip

sys.path.insert(0, str(Path(__file__).parents[1]))
import main  # noqa: E402

p = argparse.ArgumentParser()
for name in ("videos", "index", "queries", "before", "out-json", "out"):
    p.add_argument(f"--{name}", required=True)
a = p.parse_args()
index = Path(a.index)
meta = json.loads((index / "meta.json").read_text())
frames = meta["frames"]
vectors = np.load(index / "vectors.npy").astype(np.float32)
frame_of, is_tile = np.load(index / "frame_of.npy"), np.load(index / "is_tile.npy")
view_vector = np.load(index / "view_vector.npy")
model, tokenizer = main.load_model(meta["model"], meta["weights"]), open_clip.get_tokenizer(meta["model"])
queries = json.loads(Path(a.queries).read_text())
before = json.loads(Path(a.before).read_text())
labels = json.loads((Path(__file__).parent / "labels.json").read_text())

after = {}
for q in queries:
    similarity = vectors @ main.embed_text(model, tokenizer, main.requested_event(q["text"]))
    similarity = similarity[view_vector]
    scores, top = main.frame_scores(similarity, frame_of, is_tile, len(frames)), []
    for i in np.argsort(-scores):
        video, t = frames[i]
        if all(video != m["video_id"] or abs(t - m["time_s"]) >= 2 for m in top):
            top.append({"video_id": video, "time_s": t, "score": round(float(scores[i]), 4)})
        if len(top) == 5:
            break
    after[q["id"]] = top
Path(a.out_json).write_text(json.dumps(after, indent=1))

W, H, files = 320, 180, {f.stem: cv2.VideoCapture(str(f)) for f in Path(a.videos).iterdir()}


def row(qid, moments, label):
    cells = []
    for rank, m in enumerate(moments, 1):
        video = files[m["video_id"]]
        video.set(cv2.CAP_PROP_POS_FRAMES, round(m["time_s"] * video.get(cv2.CAP_PROP_FPS)))
        cell = cv2.resize(video.read()[1], (W, H), interpolation=cv2.INTER_AREA)
        hit = any(m["video_id"] == v and s <= m["time_s"] <= e for v, s, e in labels[qid])
        cv2.rectangle(cell, (0, 0), (W - 1, H - 1), (0, 170, 0) if hit else (0, 0, 220), 5)
        cv2.rectangle(cell, (5, 5), (250, 27), (255, 255, 255), -1)
        cv2.putText(cell, f'{label} #{rank} {m["video_id"]} {m["time_s"]:.1f}s', (9, 22), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(cell)
    return np.hstack(cells)


sheet = []
for q in queries:
    title = np.full((30, W * 5, 3), 255, np.uint8)
    cv2.putText(title, f'{q["id"]}  {q["text"]}', (8, 21), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    sheet += [title, row(q["id"], before[q["id"]], "before"), row(q["id"], after[q["id"]], "after")]
cv2.imwrite(a.out, np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 80])
hits = lambda r: [sum(any(m["video_id"] == v and s <= m["time_s"] <= e for v, s, e in labels[q]) for m in ms) for q, ms in r.items()]
print("correct among top 5, per query:\n before", hits(before), "\n after ", hits(after))
