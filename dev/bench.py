"""python dev/bench.py --index index --queries queries.json --passes 3 --out timings.json

Warm latency per query, after one warm-up pass, for separate and batched verification.
The two modes alternate query by query, so a GPU that heats up and slows down affects both equally.
Nothing is cached between queries. Times cover text embedding, search, image loading and all verification.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
import main  # noqa: E402

p = argparse.ArgumentParser()
for name in ("index", "queries", "out"):
    p.add_argument(f"--{name}", required=True)
p.add_argument("--passes", type=int, default=3)
a = p.parse_args()
queries = json.loads(Path(a.queries).read_text())
index, verifier = main.Index(a.index), main.Verifier(main.default_verifier())
sync = torch.cuda.synchronize if main.DEVICE == "cuda" else lambda: None
times, frames = {"separate": [], "batched": []}, {"separate": {}, "batched": {}}
for n in range(a.passes + 1):
    for k, q in enumerate(queries):
        modes = ["separate", "batched"] if (n + k) % 2 else ["batched", "separate"]
        for mode in modes:
            sync()
            start = time.perf_counter()
            found, _ = main.answer(index, verifier, q["text"], batch=mode == "batched")
            sync()
            if n:  # pass 0 is the warm-up
                times[mode].append((time.perf_counter() - start) * 1000)
                frames[mode][q["id"]] = None if found is None else index.frames[found]
report = {mode: {"queries_timed": len(t), "median_ms": round(float(np.median(t))), "p95_ms": round(float(np.percentile(t, 95))),
                 "mean_ms": round(float(np.mean(t)))} for mode, t in times.items()}
report["different_answers"] = [q for q in frames["separate"] if frames["separate"][q] != frames["batched"][q]]
report["peak_gpu_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 1) if main.DEVICE == "cuda" else 0
report["times_ms"] = {mode: [round(t) for t in ts] for mode, ts in times.items()}
Path(a.out).write_text(json.dumps(report))
print(json.dumps({k: v for k, v in report.items() if k != "times_ms"}, indent=2))
