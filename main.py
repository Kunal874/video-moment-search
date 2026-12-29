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
from PIL import Image
from torchvision.transforms.v2 import functional as TF
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL, WEIGHTS = "ViT-B-16-SigLIP2-256", "webli"
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STORED_SIDE = 1280  # frames are kept in the index at this size for the verifier
CHECKS, GAP = 4, 2.0  # moments shown to the verifier, and the least time between two of them in seconds
ACCEPT = -0.75  # verifier's yes-minus-no margin needed to accept a frame; chosen in results/CALIBRATION.md
MODEL_LOCK = Lock()  # videos decode in parallel, but only one batch is on the GPU at a time

COMMAND = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|locate|identify|search for|look for|give)\s+(?:me\s+)?"
    r"(?:the\s+(?:moment|frame|time|part|scene|clip)\s+(?:when|where|of|in which|that shows)\s+)?",
    re.I,
)
ORDER = re.compile(r"[\s,]+\b(after|before|once|until)\b\s+(.*)$", re.I)
LEADING_ORDER = re.compile(r"^\s*(after|before|once)\b\s+([^,]*),\s*", re.I)
# "after the bus has gone": look for the bus, and use the last time it is seen
DEPARTED = re.compile(r"\s+(?:(?:has|have|had|is|are|was|were)\s+)?(?:all\s+)?"
                      r"(?:gone|left|leaves?|departs?|departed|disappears?|disappeared"
                      r"|(?:drives?|driven|drove|walks?|walked|rides?|ridden|rode|goes|moves?|moved)\s+(?:away|off|past|by))$", re.I)


def split_order(text):
    """Return (event asked for, "after" / "before" / None, the other event).

    The image model has no notion of order or absence: given "after the bus is gone" it looks for a bus.
    """
    text = COMMAND.sub("", text)
    match = LEADING_ORDER.search(text)
    event = COMMAND.sub("", LEADING_ORDER.sub("", text))
    match = match or ORDER.search(event)
    event = ORDER.sub("", event).strip(" .?!,")
    other = match[2].strip(" .?!,") if match else ""
    if not other or len(event.split()) < 2:
        return event, None, None
    return event, "after" if match[1].lower() in ("after", "once") else "before", other


def requested_event(text):
    """The event being asked for, without the command or any before/after clause."""
    event = split_order(text)[0]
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


def frame_file(index, video_id, t):
    return Path(index) / "frames" / f"{video_id}_{t:.3f}.jpg"


def save_frame(path, frame):
    scale = min(1, STORED_SIDE / max(frame.shape[:2]))
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Encode then write: cv2.imwrite cannot handle non-English file names on Windows.
    path.write_bytes(cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())


def index_video(model, path, fps, crops, still, out):
    """Embed the views of each sampled frame, reusing a view's last vector while it stays still.

    Returns (vectors, vector used by each view, frame of each view, is_tile per view, frame times, frame size).
    """
    size = input_size(model)
    vectors, view_vector, frame_of, tiles, times, pending = [], [], [], [], [], []
    seen, latest, count, shape = {}, {}, 0, None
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
        shape = frame.shape[:2]
        save_frame(frame_file(out, path.stem, times[-1]), frame)
        if len(pending) >= 64:
            vectors.append(embed_images(model, pending))
            pending = []
    if pending:
        vectors.append(embed_images(model, pending))
    return vectors, view_vector, frame_of, tiles, times, shape


def build_index(args):
    paths = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_TYPES)
    if not paths:
        sys.exit(f"No videos found in {args.videos}")
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.weights)
    start = time.perf_counter()
    # Decoding dominates and OpenCV releases the GIL, so decode a few videos at once.
    with ThreadPoolExecutor(min(4, len(paths))) as pool:
        results = list(pool.map(lambda p: index_video(model, p, args.fps, args.crops, args.still, out), paths))

    vectors, view_vector, frame_of, tiles, frames, sizes, count = [], [], [], [], [], {}, 0
    for path, (v, used, owner, is_tile, times, shape) in zip(paths, results):
        if not times:
            print(f"warning: no readable frames in {path.name}, skipped", file=sys.stderr)
            continue
        sizes[path.stem] = shape
        view_vector.extend(count + i for i in used)
        count += sum(map(len, v))
        frame_of.extend(len(frames) + i for i in owner)
        frames.extend([path.stem, t] for t in times)
        vectors.extend(v)
        tiles.extend(is_tile)
    if not frames:
        sys.exit("None of the videos could be read")
    seconds = time.perf_counter() - start

    np.save(out / "vectors.npy", np.concatenate(vectors).astype(np.float16))
    np.save(out / "view_vector.npy", np.array(view_vector, dtype=np.int32))
    np.save(out / "frame_of.npy", np.array(frame_of, dtype=np.int32))
    np.save(out / "is_tile.npy", np.array(tiles, dtype=bool))
    meta = {"model": args.model, "weights": args.weights, "fps": args.fps, "crops": args.crops, "still": args.still,
            "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
            "videos": len({v for v, _ in frames}), "frames_processed": len(frames),
            "views": len(frame_of), "vectors": count, "indexing_seconds": round(seconds, 2)}
    (out / "meta.json").write_text(json.dumps({**meta, "sizes": sizes, "frames": frames}))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(json.dumps({**meta, "index_kb": round(size / 1024)}, indent=2))


class Index:
    """A saved index and the model that searches it."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        if "sizes" not in self.meta:
            sys.exit("This index was built by an older version. Run the index command again.")
        self.frames = self.meta["frames"]
        self.vectors = np.load(self.folder / "vectors.npy").astype(np.float32)
        self.view_vector = np.load(self.folder / "view_vector.npy")
        self.frame_of = np.load(self.folder / "frame_of.npy")
        self.is_tile = np.load(self.folder / "is_tile.npy")
        self.model = load_model(self.meta["model"], self.meta["weights"])
        self.tokenizer = open_clip.get_tokenizer(self.meta["model"])

    def score(self, text):
        """Similarity of every view, and the combined score of every frame."""
        views = (self.vectors @ embed_text(self.model, self.tokenizer, text))[self.view_vector]
        return views, frame_scores(views, self.frame_of, self.is_tile, len(self.frames))

    def images(self, views, i):
        """What the verifier sees: the whole frame, and a close-up of the tile that matched best."""
        video_id, t = self.frames[i]
        data = np.frombuffer(frame_file(self.folder, video_id, t).read_bytes(), np.uint8)
        frame = Image.fromarray(cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1])
        height, width = self.meta["sizes"][video_id]
        # Boxes come from the original size: rounding a shrunken one can add a row of tiles.
        boxes = view_boxes(height, width, self.meta["crops"])
        own = views[self.frame_of == i]
        if self.is_tile.any():
            own = np.where([b[3] for b in boxes], own, -np.inf)
        top, left, side, _ = boxes[int(own.argmax())]
        scale = frame.width / width
        close_up = frame.crop([round(v * scale) for v in (left, top, left + side, top + side)])
        whole = frame.copy()
        whole.thumbnail((960, 960), Image.BICUBIC)
        return [whole, close_up.resize((640, 640), Image.BICUBIC)]


def top_moments(scores, frames, count=CHECKS, gap=GAP):
    """Best frames first, skipping any within `gap` seconds of one already chosen."""
    chosen = []
    for i in np.argsort(-scores):
        video_id, t = frames[i]
        if all(video_id != frames[j][0] or abs(t - frames[j][1]) >= gap for j in chosen):
            chosen.append(int(i))
            if len(chosen) == count:
                break
    return chosen


def default_verifier():
    """The 2B model needs about 6 GB of GPU memory alongside the search model."""
    roomy = DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory > 7e9
    return "Qwen/Qwen3.5-2B" if roomy else "Qwen/Qwen3.5-0.8B"


class Verifier:
    """A small vision-language model that says whether a frame really shows what was asked."""

    PROMPT = ('Request: "{}"\nDoes this camera frame clearly show what is requested? '
              "Every object, colour, action and place mentioned must match. Answer Yes or No.")

    def __init__(self, name):
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()
        first = lambda *words: [self.processor.tokenizer.encode(w)[0] for w in words]
        self.yes, self.no = first("Yes", "yes"), first("No", "no")

    @torch.inference_mode()
    def margins(self, frames, text):
        """log P(yes) - log P(no) for the model's next word, for several frames (each a list of images) at once.

        Frames must match in size, so that no padding is needed.
        """
        content = [{"type": "image"} for _ in frames[0]] + [{"type": "text", "text": self.PROMPT.format(text)}]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        inputs = self.processor(text=[prompt] * len(frames), images=[i for f in frames for i in f],
                                return_tensors="pt").to(DEVICE)
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1].float()
        return (logits[:, self.yes].logsumexp(1) - logits[:, self.no].logsumexp(1)).tolist()


def load_verifier(name):
    try:
        return Verifier(name)
    except (OSError, RuntimeError) as error:  # not downloadable, or out of memory
        print(f"WARNING: verifier {name} could not be loaded, so NOTHING WILL BE REJECTED: {error}", file=sys.stderr)


def confirmed(index, verifier, accept, views, moments, text, batch=True):
    """The moments the verifier accepts, as {frame: margin}. One batch per frame size, or one call per frame."""
    images, groups = {i: index.images(views, i) for i in moments}, {}
    for i in moments:
        groups.setdefault(tuple(image.size for image in images[i]) if batch else i, []).append(i)
    margins = {}
    for group in groups.values():
        margins.update(zip(group, verifier.margins([images[i] for i in group], text)))
    return {i: m for i, m in margins.items() if m >= accept}


def anchor_time(index, verifier, accept, text, video_id, batch=True):
    """When the event named in a before/after clause happens in one video, or None if it is not confirmed.

    The first confirmed sighting, except for "after X has gone", which needs the last.
    """
    departed = DEPARTED.search(text)
    subject = DEPARTED.sub("", text)
    if subject.split()[0].lower().endswith("ing"):
        subject = f"a person {subject}"  # "after bending down" leaves out who did it
    views, scores = index.score(subject)
    inside = np.array([v == video_id for v, _ in index.frames])
    moments = [i for i in top_moments(np.where(inside, scores, -np.inf), index.frames) if inside[i]]
    seen = [index.frames[i][1] for i in confirmed(index, verifier, accept, views, moments, subject, batch)]
    if seen:
        return max(seen) if departed else min(seen)


def answer(index, verifier, query, accept=ACCEPT, raw_text=False, use_order=True, batch=True):
    """The frame that answers a query and every frame's score; the frame is None if nothing matches."""
    text = query if raw_text else requested_event(query)
    views, scores = index.score(text)
    if not verifier:
        return int(scores.argmax()), scores
    _, relation, other = split_order(query)
    allowed, anchored = scores.copy(), set()
    shortlist = lambda: [i for i in top_moments(allowed, index.frames) if allowed[i] > -np.inf]
    while use_order and relation:
        # Only videos that reach the shortlist need their other event located.
        new = {index.frames[i][0] for i in shortlist()} - anchored
        if not new:
            break
        for video_id in new:
            anchored.add(video_id)
            when = anchor_time(index, verifier, accept, other, video_id, batch)
            if when is not None:
                wrong = [v == video_id and (t <= when if relation == "after" else t >= when) for v, t in index.frames]
                allowed[wrong] = -np.inf
    # The strongest yes, not the first: a weak yes often means the right thing in the wrong place.
    accepted = confirmed(index, verifier, accept, views, shortlist(), text, batch)
    return max(accepted, key=accepted.get, default=None), scores


def search(args):
    index = Index(args.index)
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))
    name = args.verifier or default_verifier()
    verifier = None if name == "none" else load_verifier(name)

    index.score("warm up")
    if verifier:
        verifier.margins([[Image.new("RGB", (960, 540)), Image.new("RGB", (640, 640))]], "warm up")
    answers, latencies = [], []
    for query in queries:
        start = time.perf_counter()
        found, scores = answer(index, verifier, query["text"], args.accept, args.raw_text, not args.ignore_order, not args.one_at_a_time)
        latencies.append((time.perf_counter() - start) * 1000)
        if found is None:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
        else:
            video_id, t = index.frames[found]
            answers.append({"id": query["id"], "status": "FOUND", "video_id": video_id,
                            "time_s": t, "score": round(float(scores[found]), 4)})
    Path(args.out).write_text(json.dumps(answers, indent=2))
    if latencies:
        print(f"{len(answers)} answers, {sum(a['status'] == 'NOT_FOUND' for a in answers)} not found, "
              f"warm query latency median {np.median(latencies):.0f} ms, max {max(latencies):.0f} ms, "
              f"verifier {name if verifier else 'none'}")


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
    p.add_argument("--ignore-order", action="store_true", help="do not enforce before/after (ablation)")
    p.add_argument("--one-at-a-time", action="store_true", help="verify frames in separate calls (benchmark baseline)")
    p.add_argument("--verifier", help="vision-language model that confirms matches, or 'none' to never reject; "
                                      "default: Qwen3.5-2B on a GPU with 7 GB or more, otherwise Qwen3.5-0.8B")
    p.add_argument("--accept", type=float, default=ACCEPT, help="yes-minus-no margin needed to accept a frame")
    p.set_defaults(run=search)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
