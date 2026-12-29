"""Run: python test_main.py (loads the model)"""
from pathlib import Path

import cv2
import numpy as np
import open_clip

import main
from PIL import Image

from main import DEPARTED, answer, frame_scores, requested_event, split_order, top_moments, view_boxes

CASES = {
    "Show a pedestrian walking left across the foreground after the bus and bicycle are gone.":
        "a pedestrian walking left across the foreground",
    "After the van leaves, show a man opening a gate.": "a man opening a gate",
    "Find me the moment when a child drops a ball before the dog arrives": "a child drops a ball",
    "Find someone riding a bicycle between parked cars.": "someone riding a bicycle between parked cars",
    "a red car": "a red car",
    # Only one word left once the clause is removed: fall back to the full question.
    "What happens after the bus leaves?": "What happens",
    "Show people after lunch": "Show people after lunch",
}
for text, expected in CASES.items():
    assert requested_event(text) == expected, (text, requested_event(text))

ORDER = {
    "Show a cyclist before the bus arrives.": ("a cyclist", "before", "the bus arrives"),
    "After bending down over a bag, show the customer upright.": ("the customer upright", "after", "bending down over a bag"),
    "Find a person walking once the van has left": ("a person walking", "after", "the van has left"),
    "Find a red car.": ("a red car", None, None),
    "Show a red car before ?": ("a red car", None, None),
}
for text, expected in ORDER.items():
    assert split_order(text) == expected, (text, split_order(text))
assert DEPARTED.sub("", "the van has left") == "the van" and not DEPARTED.search("the van arrives")


class FakeIndex:
    """A bus at 10 to 14 s and a person at 4 s and 20 s; the person at 4 s looks like the better match."""
    frames = [["A", float(t)] for t in range(0, 30, 2)]

    def score(self, text):
        peaks = {10: .9, 12: .8, 14: .7} if "bus" in text else {4: .9, 20: .6}
        return text, np.array([peaks.get(t, 0.1) for _, t in self.frames])

    def images(self, views, i):
        return [Image.new("RGB", (8, 8), (int(self.score(views)[1][i] * 100), 0, 0))]


class FakeVerifier:
    def margins(self, frames, text):
        return [f[0].getpixel((0, 0))[0] / 10 - 5 for f in frames]


for text, when in (("Show a person.", 4), ("Show a person before the bus arrives.", 4), ("Show a person after the bus has gone.", 20),
                   ("After the bus arrives, show a person.", 20), ("Show the bus before a person appears.", None)):
    for batch in (True, False):
        found, _ = answer(FakeIndex(), FakeVerifier(), text, batch=batch)
        assert (None if found is None else FakeIndex.frames[found][1]) == when, (text, found)

assert view_boxes(1080, 1920, "center") == [(0, 420, 1080, False)]
assert view_boxes(1080, 1920, "cover") == [(0, 0, 1080, False), (0, 420, 1080, False), (0, 840, 1080, False)]
assert view_boxes(1920, 1080, "cover")[-1] == (840, 0, 1080, False)
assert len(view_boxes(500, 500, "cover")) == 1

# Anything up to 270 px tall and 80 px wide must sit whole inside at least one tile.
tiles = [b for b in view_boxes(1080, 1920, "detail") if b[3]]
assert len(tiles) == 12
for y in range(0, 1080 - 269, 45):
    for x in range(0, 1920 - 79, 20):
        assert any(t <= y and l <= x and y + 270 <= t + s and x + 80 <= l + s for t, l, s, _ in tiles), (y, x)

# One odd tile (frame 0) must not beat a frame where the scene and the detail agree (frame 1).
scores = frame_scores(np.array([0.1, 0.4, 0.3, 0.3]), np.array([0, 0, 1, 1]), np.array([False, True, False, True]), 2)
assert scores.argmax() == 1

# The verifier should see different moments, not three neighbouring frames.
frames = [["A", 0.0], ["A", 0.5], ["A", 2.0], ["B", 0.5]]
assert top_moments(np.array([0.9, 0.8, 0.7, 0.6]), frames) == [0, 2, 3]


def q11_margin(name, weights, crops):
    """Score of the frame now returned (V4 27.5 s, correct) minus the frame checkpoint 1 returned (wrong)."""
    model, tokenizer = main.load_model(name, weights), open_clip.get_tokenizer(name)
    fixtures = Path(__file__).parent / "dev" / "fixtures"
    frames = [cv2.imread(str(fixtures / f))[:, :, ::-1].copy() for f in ("V4_27.5s.jpg", "V1_58.5s.jpg")]
    text = "Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."
    boxes = view_boxes(1080, 1920, crops)
    size = main.input_size(model)
    vectors = main.embed_images(model, [main.cut(f, *b[:3], size) for f in frames for b in boxes])
    similarity = vectors @ main.embed_text(model, tokenizer, requested_event(text))
    owner, is_tile = np.repeat([0, 1], len(boxes)), np.array([b[3] for b in boxes] * 2)
    right, wrong = frame_scores(similarity, owner, is_tile, 2)
    return right - wrong


if __name__ == "__main__":
    before = q11_margin("ViT-B-32-quickgelu", "openai", "cover")
    after = q11_margin(main.MODEL, main.WEIGHTS, "detail")
    print(f"Q11 margin: checkpoint 1 {before:+.3f}, now {after:+.3f}")
    assert before < 0 < after

    # Same frame, one true request and two with nothing to match: only the true one may be accepted.
    name = main.default_verifier()
    verifier = main.Verifier(name)
    frame = Image.open(Path(__file__).parent / "dev" / "fixtures" / "V4_27.5s.jpg").convert("RGB")
    images = [frame.resize((960, 536)), frame.crop((864, 268, 1400, 804)).resize((640, 640))]
    for text, present in (("a person bending over a bag on the floor", True),
                          ("a person wearing a bright yellow motorcycle helmet", False),
                          ("a person riding a horse", False)):
        margin = verifier.margins([images], text)[0]
        print(f"{name} {margin:+.2f} {text}")
        assert (margin >= main.ACCEPT) == present, text
    print("ok")
