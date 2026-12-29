# Checkpoint 4: plan, written before changing the program

**Baseline:** checkpoint 3 code (`ebfc92a`), unchanged, on all 24 public questions: `checkpoint4_before.json`.

**What it does now:** a "before" or "after" clause is deleted, so order is never checked.

**Change:** find when the other event happens in the same video, then search only the frames on the correct side of it.

**Prediction**

- Q23 and Q24 are already right, by luck rather than by checking order. They should stay right.
- Q21 (40.0 s, pedestrian on the wrong side of the red SUV) and Q22 (17.0 s, the bus has not reached the lift) will **not** be fixed by order: both fail on position.
- The gain should appear in `dev/order_calibration.json` and `dev/order_heldout.json`, where the same thing is visible on both sides of the event, or only on the wrong side.
- Queries with an order clause will be slower, because the other event must be found and verified too.

`order_calibration.json` (8 questions, 3 absent) is for design. `order_heldout.json` (9 questions, 3 absent) is for one final check.
