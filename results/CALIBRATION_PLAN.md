# Checkpoint 3: plan, written before choosing a rejection rule

**Baseline:** checkpoint 2 code (`3db0aba`), unchanged, on all 20 questions: `checkpoint3_before.json`. It has no way to reject.

| Set | File | Present | Absent | Used for |
|---|---|---|---|---|
| Calibration | `dev/calibration.json` | 22 | 14 | Choosing the rule and any threshold |
| Held-out | `dev/heldout.json` | 12 | 14 | Final check only |
| Official | `queries.json` | 16 | 4 | Final check only |

An empty list in `dev/labels.json` means the thing asked for never appears.

**Caveats:** the 22 present calibration questions were also used to choose the checkpoint 2 model. The official questions and their correct answers were known when the rule was designed, so the held-out set is the cleaner test. Neither will be used to set a threshold.
