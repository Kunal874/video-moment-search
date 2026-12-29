"""python dev/evaluate.py answers.json [more.json ...]

Right moment = the returned frame lies inside a hand-labelled interval [video, start_s, end_s].
A query with no intervals is absent from the footage, so the right answer is NOT_FOUND.
"""
import json
import sys
from pathlib import Path

labels = json.loads((Path(__file__).parent / "labels.json").read_text())
for path in sys.argv[1:]:
    answers = {a["id"]: a for a in json.loads(Path(path).read_text())}
    found = {q for q, a in answers.items() if a["status"] == "FOUND"}
    present = {q for q in answers if labels[q]}
    absent = answers.keys() - present
    right = {q for q in present & found
             if any(answers[q]["video_id"] == v and s <= answers[q]["time_s"] <= e for v, s, e in labels[q])}
    show = lambda ids: " ".join(f"{q}->{answers[q]['video_id']}@{answers[q]['time_s']}" if q in found else q for q in sorted(ids)) or "none"
    print(f"{Path(path).name}: {len(right) + len(absent - found)}/{len(answers)} correct\n"
          f"  present: {len(right)}/{len(present)} right moment, wrong moment: {show(present & found - right)}, lost: {show(present - found)}\n"
          f"  absent:  {len(absent - found)}/{len(absent)} rejected, false matches: {show(absent & found)}")
