"""Search a folder of videos with natural language.

python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
"""
import argparse
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from torchvision.transforms.v2 import functional as TF

MODEL, WEIGHTS = "ViT-B-32-quickgelu", "openai"
MEAN, STD = open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

COMMAND = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|locate|identify|search for|look for|give)\s+(?:me\s+)?"
    r"(?:the\s+(?:moment|frame|time|part|scene|clip)\s+(?:when|where|of|in which|that shows)\s+)?",
    re.I,
)
ORDER = re.compile(r"[\s,]+\b(?:after|before|once|until)\b\s.*$", re.I)
LEADING_ORDER = re.compile(r"^\s*(?:after|before|once)\b[^,]*,\s*", re.I)


def requested_event(text):
    """Keep the event being asked for; drop the command and any before/after clause.

    CLIP has no notion of order or absence: "after the bus is gone" makes it look for a bus.
    """
    event = COMMAND.sub("", LEADING_ORDER.sub("", COMMAND.sub("", text)))
    event = ORDER.sub("", event).strip(" .?!,")
    return event if len(event.split()) > 1 else text


def crop_boxes(height, width, crops):
    """Overlapping squares along the long side, so no part of the frame is discarded."""
    side = min(height, width)
    ratio = max(height, width) / side
    n = math.ceil((ratio - 1) / 0.5) + 1 if crops == "cover" else 1  # 16:9 -> 3, 4:3 -> 2, 1:1 -> 1
    starts = np.linspace(0, max(height, width) - side, n) if n > 1 else [(max(height, width) - side) / 2]
    return [(0, round(s), side) if width >= height else (round(s), 0, side) for s in starts]


def sample_frames(path, fps):
    """Yield (seconds from clip start, RGB frame), `fps` times per second of video."""
    video = cv2.VideoCapture(str(path))
    native = video.get(cv2.CAP_PROP_FPS) or 30.0
    n, wanted = 0, 0.0
    while video.grab():
        t = n / native  # ponytail: assumes constant frame rate, read per-frame PTS if clips vary
        if t + 1e-6 >= wanted:
            ok, frame = video.retrieve()
            if ok:
                yield t, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            wanted += 1 / fps
        n += 1
    video.release()


def load_model():
    model = open_clip.create_model(MODEL, pretrained=WEIGHTS, device=DEVICE)
    return model.eval()


@torch.inference_mode()
def embed_frames(model, frames, crops):
    """Return (vectors, position of the source frame for each vector)."""
    views, owner = [], []
    for i, frame in enumerate(frames):
        image = torch.from_numpy(frame).to(DEVICE).permute(2, 0, 1)
        for top, left, side in crop_boxes(*frame.shape[:2], crops):
            view = image[:, top:top + side, left:left + side]
            views.append(TF.resize(view, [224, 224], TF.InterpolationMode.BICUBIC, antialias=True))
            owner.append(i)
    batch = TF.normalize(torch.stack(views).float() / 255, MEAN, STD)
    with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        vectors = model.encode_image(batch)
    return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy(), owner


@torch.inference_mode()
def embed_text(model, tokenizer, text):
    vector = model.encode_text(tokenizer([text]).to(DEVICE))
    return torch.nn.functional.normalize(vector.float(), dim=-1).cpu().numpy()[0]


def index_video(model, path, fps, crops):
    vectors, frame_of, times, batch = [], [], [], []

    def flush():
        v, owner = embed_frames(model, batch, crops)
        first = len(times) - len(batch)
        vectors.append(v)
        frame_of.extend(first + i for i in owner)
        batch.clear()

    for t, frame in sample_frames(path, fps):
        times.append(round(t, 3))
        batch.append(frame)
        if len(batch) == 16:
            flush()
    if batch:
        flush()
    return vectors, frame_of, times


def build_index(args):
    paths = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_TYPES)
    if not paths:
        sys.exit(f"No videos found in {args.videos}")
    model = load_model()
    start = time.perf_counter()
    # Decoding dominates and OpenCV releases the GIL, so decode a few videos at once.
    with ThreadPoolExecutor(min(4, len(paths))) as pool:
        results = list(pool.map(lambda p: index_video(model, p, args.fps, args.crops), paths))

    vectors, frame_of, frames = [], [], []
    for path, (v, owner, times) in zip(paths, results):
        if not times:
            print(f"warning: no readable frames in {path.name}, skipped", file=sys.stderr)
            continue
        frame_of.extend(len(frames) + i for i in owner)
        frames.extend([path.stem, t] for t in times)
        vectors.extend(v)
    if not frames:
        sys.exit("None of the videos could be read")
    seconds = time.perf_counter() - start

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", np.concatenate(vectors).astype(np.float16))
    np.save(out / "frame_of.npy", np.array(frame_of, dtype=np.int32))
    meta = {"model": MODEL, "weights": WEIGHTS, "fps": args.fps, "crops": args.crops,
            "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
            "videos": len({v for v, _ in frames}), "frames_processed": len(frames),
            "vectors": len(frame_of), "indexing_seconds": round(seconds, 2)}
    (out / "meta.json").write_text(json.dumps({**meta, "frames": frames}))
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(json.dumps({**meta, "index_kb": round(size / 1024)}, indent=2))


def search(args):
    index = Path(args.index)
    meta = json.loads((index / "meta.json").read_text())
    if (meta["model"], meta["weights"]) != (MODEL, WEIGHTS):
        sys.exit(f"Index was built with {meta['model']}/{meta['weights']}; rebuild it")
    vectors = np.load(index / "vectors.npy").astype(np.float32)
    frame_of = np.load(index / "frame_of.npy")
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))

    model, tokenizer = load_model(), open_clip.get_tokenizer(MODEL)
    embed_text(model, tokenizer, "warm up")
    answers, latencies = [], []
    for query in queries:
        start = time.perf_counter()
        text = query["text"] if args.raw_text else requested_event(query["text"])
        scores = vectors @ embed_text(model, tokenizer, text)
        best = int(scores.argmax())
        video_id, t = meta["frames"][frame_of[best]]
        latencies.append((time.perf_counter() - start) * 1000)
        answers.append({"id": query["id"], "status": "FOUND", "video_id": video_id,
                        "time_s": t, "score": round(float(scores[best]), 4)})
    Path(args.out).write_text(json.dumps(answers, indent=2))
    if latencies:
        print(f"{len(answers)} answers, median warm query latency {np.median(latencies):.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("index")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=2.0, help="frames sampled per second")
    p.add_argument("--crops", choices=["cover", "center"], default="cover", help="center = plain CLIP baseline")
    p.set_defaults(run=build_index)
    p = commands.add_parser("search")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--raw-text", action="store_true", help="embed the full question (ablation)")
    p.set_defaults(run=search)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
