"""python dev/evaluate.py answers.json [more.json ...]

Hit = the returned frame lies inside a hand-labelled interval [video, start_s, end_s].
"timed" counts only queries whose answer is not visible for the whole clip.
"""
import json
import sys
from pathlib import Path

labels = json.loads((Path(__file__).parent / "labels.json").read_text())
timed = {q for q, spans in labels.items() if all(b - a < 45 for _, a, b in spans)}
for path in sys.argv[1:]:
    hits, misses = set(), []
    for a in json.loads(Path(path).read_text()):
        if any(a["video_id"] == v and s <= a["time_s"] <= e for v, s, e in labels[a["id"]]):
            hits.add(a["id"])
        else:
            misses.append(f'{a["id"]}->{a["video_id"]}@{a["time_s"]}')
    print(f"{Path(path).stem:22} all {len(hits):2}/{len(labels)}  timed {len(hits & timed):2}/{len(timed)}  misses: {' '.join(misses)}")
