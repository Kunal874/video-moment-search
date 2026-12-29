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
from threading import Lock

import cv2
import numpy as np
import open_clip
import torch
from torchvision.transforms.v2 import functional as TF

MODEL, WEIGHTS = "ViT-B-16-SigLIP2-256", "webli"
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_LOCK = Lock()  # videos decode in parallel, but only one batch is on the GPU at a time

COMMAND = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|locate|identify|search for|look for|give)\s+(?:me\s+)?"
    r"(?:the\s+(?:moment|frame|time|part|scene|clip)\s+(?:when|where|of|in which|that shows)\s+)?",
    re.I,
)
ORDER = re.compile(r"[\s,]+\b(?:after|before|once|until)\b\s.*$", re.I)
LEADING_ORDER = re.compile(r"^\s*(?:after|before|once)\b[^,]*,\s*", re.I)


def requested_event(text):
    """Keep the event being asked for; drop the command and any before/after clause.

    These models have no notion of order or absence: "after the bus is gone" makes it look for a bus.
    """
    event = COMMAND.sub("", LEADING_ORDER.sub("", COMMAND.sub("", text)))
    event = ORDER.sub("", event).strip(" .?!,")
    return event if len(event.split()) > 1 else text


def starts(length, side, step):
    """Evenly spaced offsets that cover `length`, no further than `step` apart."""
    return np.linspace(0, length - side, math.ceil((length - side) / step) + 1).round().astype(int).tolist()


def view_boxes(height, width, crops):
    """Squares to embed, as (top, left, side, is_tile).

    center: the middle square, as CLIP does by default
    cover:  overlapping full-height squares, so no part of the frame is discarded
    detail: cover, plus half-size tiles (4x3 for 16:9) so small things take up more pixels
    """
    side = min(height, width)
    if crops == "center":
        return [((height - side) // 2, (width - side) // 2, side, False)]
    boxes = [(y, x, side, False) for y in starts(height, side, side / 2) for x in starts(width, side, side / 2)]
    if crops == "detail":
        half = side // 2
        boxes += [(y, x, half, True) for y in starts(height, half, half / 2) for x in starts(width, half, half * 0.9)]
    return boxes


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


def load_model(name=MODEL, weights=WEIGHTS):
    precision = "fp16" if DEVICE == "cuda" else "fp32"
    return open_clip.create_model(name, pretrained=weights, device=DEVICE, precision=precision).eval()


def input_size(model):
    size = model.visual.preprocess_cfg["size"]
    return size if isinstance(size, int) else size[0]


def cut(frame, top, left, side, size):
    """One square of the frame at the model's input size.

    Antialiased bicubic, as in the model's own preprocessing. OpenCV's area resize cost 2 of 35 hits.
    """
    square = torch.from_numpy(frame[top:top + side, left:left + side].copy()).permute(2, 0, 1)
    return TF.resize(square, [size, size], TF.InterpolationMode.BICUBIC, antialias=True)


@torch.inference_mode()
def embed_images(model, images):
    config = model.visual.preprocess_cfg
    with MODEL_LOCK:
        batch = torch.stack(images).to(DEVICE)
        batch = TF.normalize(batch.float() / 255, config["mean"], config["std"])
        vectors = model.encode_image(batch.half() if DEVICE == "cuda" else batch)
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()


@torch.inference_mode()
def embed_text(model, tokenizer, text):
    vector = model.encode_text(tokenizer([text]).to(DEVICE))
    return torch.nn.functional.normalize(vector.float(), dim=-1).cpu().numpy()[0]


def frame_scores(similarity, frame_of, is_tile, n_frames):
    """Best full-height view and best tile, averaged.

    Averaging needs the scene and the detail to agree. Taking the maximum instead lets one
    odd tile out of many win.
    """
    wide = np.full(n_frames, -np.inf, np.float32)
    np.maximum.at(wide, frame_of[~is_tile], similarity[~is_tile])
    if not is_tile.any():
        return wide
    detail = np.full(n_frames, -np.inf, np.float32)
    np.maximum.at(detail, frame_of[is_tile], similarity[is_tile])
    return (wide + detail) / 2


def index_video(model, path, fps, crops, still):
    """Embed the views of each sampled frame, reusing a view's last vector while it stays still.

    Returns (vectors, vector used by each view, frame of each view, is_tile per view, frame times).
    """
    size = input_size(model)
    vectors, view_vector, frame_of, tiles, times, pending = [], [], [], [], [], []
    seen, latest, count = {}, {}, 0
    for t, frame in sample_frames(path, fps):
        # Averaging 8x8 blocks hides compression noise but still shows a moving hand.
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), None, fx=1 / 8, fy=1 / 8,
                           interpolation=cv2.INTER_AREA).astype(np.int16)
        for box in view_boxes(*frame.shape[:2], crops):
            top, left, side, is_tile = box
            now = small[top // 8:(top + side) // 8 + 1, left // 8:(left + side) // 8 + 1]
            # Compare with the last embedded version, not the last frame, so slow change adds up.
            if box not in seen or np.abs(now - seen[box]).max() > still:
                seen[box], latest[box] = now, count
                count += 1
                pending.append(cut(frame, top, left, side, size))
            view_vector.append(latest[box])
            frame_of.append(len(times))
            tiles.append(is_tile)
        times.append(round(t, 3))
        if len(pending) >= 64:
            vectors.append(embed_images(model, pending))
            pending = []
    if pending:
        vectors.append(embed_images(model, pending))
    return vectors, view_vector, frame_of, tiles, times


def build_index(args):
    paths = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_TYPES)
    if not paths:
        sys.exit(f"No videos found in {args.videos}")
    model = load_model(args.model, args.weights)
    start = time.perf_counter()
    # Decoding dominates and OpenCV releases the GIL, so decode a few videos at once.
    with ThreadPoolExecutor(min(4, len(paths))) as pool:
        results = list(pool.map(lambda p: index_video(model, p, args.fps, args.crops, args.still), paths))

    vectors, view_vector, frame_of, tiles, frames, count = [], [], [], [], [], 0
    for path, (v, used, owner, is_tile, times) in zip(paths, results):
        if not times:
            print(f"warning: no readable frames in {path.name}, skipped", file=sys.stderr)
            continue
        view_vector.extend(count + i for i in used)
        count += sum(map(len, v))
        frame_of.extend(len(frames) + i for i in owner)
        frames.extend([path.stem, t] for t in times)
        vectors.extend(v)
        tiles.extend(is_tile)
    if not frames:
        sys.exit("None of the videos could be read")
    seconds = time.perf_counter() - start

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", np.concatenate(vectors).astype(np.float16))
    np.save(out / "view_vector.npy", np.array(view_vector, dtype=np.int32))
    np.save(out / "frame_of.npy", np.array(frame_of, dtype=np.int32))
    np.save(out / "is_tile.npy", np.array(tiles, dtype=bool))
    meta = {"model": args.model, "weights": args.weights, "fps": args.fps, "crops": args.crops, "still": args.still,
            "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
            "videos": len({v for v, _ in frames}), "frames_processed": len(frames),
            "views": len(frame_of), "vectors": count, "indexing_seconds": round(seconds, 2)}
    (out / "meta.json").write_text(json.dumps({**meta, "frames": frames}))
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(json.dumps({**meta, "index_kb": round(size / 1024)}, indent=2))


def search(args):
    index = Path(args.index)
    meta = json.loads((index / "meta.json").read_text())
    vectors = np.load(index / "vectors.npy").astype(np.float32)
    view_vector = np.load(index / "view_vector.npy")
    frame_of = np.load(index / "frame_of.npy")
    is_tile = np.load(index / "is_tile.npy")
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))

    model = load_model(meta["model"], meta["weights"])
    tokenizer = open_clip.get_tokenizer(meta["model"])
    embed_text(model, tokenizer, "warm up")
    answers, latencies = [], []
    for query in queries:
        start = time.perf_counter()
        text = query["text"] if args.raw_text else requested_event(query["text"])
        similarity = (vectors @ embed_text(model, tokenizer, text))[view_vector]
        scores = frame_scores(similarity, frame_of, is_tile, len(meta["frames"]))
        best = int(scores.argmax())
        video_id, t = meta["frames"][best]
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
    p.add_argument("--crops", choices=["center", "cover", "detail"], default="detail", help="see view_boxes")
    p.add_argument("--still", type=int, default=12,
                   help="re-embed a view when any 8x8 block changes by more than this (0-255); -1 = always")
    p.add_argument("--model", default=MODEL, help="OpenCLIP model name")
    p.add_argument("--weights", default=WEIGHTS, help="OpenCLIP pretrained tag")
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
