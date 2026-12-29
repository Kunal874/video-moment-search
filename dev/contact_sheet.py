"""python dev/contact_sheet.py --videos DIR --queries queries.json --answers answers.json --out contact_sheet.jpg"""
import argparse
import json
import textwrap
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser()
for name in ("videos", "queries", "answers", "out"):
    p.add_argument(f"--{name}", required=True)
a = p.parse_args()
text = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))}
files = {f.stem: f for f in Path(a.videos).iterdir()}
W, H, BAR, COLS = 640, 360, 84, 3
cells = []
for ans in json.loads(Path(a.answers).read_text()):
    cell = np.full((H + BAR, W, 3), 255, np.uint8)
    if ans["status"] == "FOUND":
        video = cv2.VideoCapture(str(files[ans["video_id"]]))
        video.set(cv2.CAP_PROP_POS_FRAMES, round(ans["time_s"] * video.get(cv2.CAP_PROP_FPS)))
        ok, frame = video.read()
        assert ok, ans
        scale = min(W / frame.shape[1], H / frame.shape[0])
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cell[BAR:BAR + small.shape[0], :small.shape[1]] = small
        title = f'{ans["id"]}  {ans["video_id"]} @ {ans["time_s"]:.1f}s  score {ans["score"]:.3f}'
    else:
        cell[BAR:] = 225
        title = f'{ans["id"]}  NOT_FOUND'
    cv2.putText(cell, title, (8, 24), 0, 0.65, (160, 60, 0), 2, cv2.LINE_AA)
    for i, line in enumerate(textwrap.wrap(text[ans["id"]], 72)[:2]):
        cv2.putText(cell, line, (8, 48 + 22 * i), 0, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
    cells.append(cell)
while len(cells) % COLS:
    cells.append(np.full_like(cells[0], 255))
cv2.imwrite(a.out, np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)]))
