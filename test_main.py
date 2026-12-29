"""Run: python test_main.py"""
from main import crop_boxes, requested_event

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

assert crop_boxes(1080, 1920, "center") == [(0, 420, 1080)]
assert crop_boxes(1080, 1920, "cover") == [(0, 0, 1080), (0, 420, 1080), (0, 840, 1080)]
assert crop_boxes(1920, 1080, "cover")[-1] == (840, 0, 1080)
assert len(crop_boxes(500, 500, "cover")) == 1
print("ok")
