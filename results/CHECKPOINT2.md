# Checkpoint 2: finding small details

| | Checkpoint 1 | Checkpoint 2 |
|---|---|---|
| Official questions correct | 9 of 13 | **11 of 13** |
| Development questions correct | 21 of 35 | **30 of 35** |
| Correct among the top five moments, official questions | 42 of 65 | **51 of 65** |
| Model | OpenCLIP `ViT-B-32-quickgelu` / `openai` | OpenCLIP `ViT-B-16-SigLIP2-256` / `webli` |
| Views per frame / vectors stored | 3 / 1,440 | 15 / 5,108 |
| Index size | 1.4 MB | 7.7 MB |
| Indexing time, 480 frames | 10 s | 19 s |
| Warm query latency (median) | 5 to 20 ms | 19 ms |

Measured on an RTX 4060 Laptop GPU with four one-minute videos. Timings are single runs and exclude model loading; starting either command took about 35 s here, mostly library imports and model loading. On a CPU (i7-14700HX), a 5-second clip took 22 s to index and a query took 91 ms.

**Before and after:** [`results/before_after.jpg`](before_after.jpg) shows the top five moments for every question from both versions, with correct ones in green. The raw data is in `results/`.

**Regressions:** no question that checkpoint 1 answered correctly became wrong, and none has fewer correct moments in its top five. The cost is in time, storage and CPU use.

## Investigating a miss: Q11

*"Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."*
Checkpoint 1 returned the wrong video. The best correct frame ranked 128th of 480.

**Explanation:** the person is about 100 pixels wide. Shrinking a 1080-pixel square to 224 leaves about 21 pixels, less than one of CLIP's 32-pixel patches.

**Prediction:** written and committed before any code changed, in [`results/PREDICTION.md`](PREDICTION.md).

| Predicted from smaller tiles | What happened |
|---|---|
| Q11 fixed | **Wrong.** Still missed with tiles alone |
| Q12 improves | **Wrong.** Still missed with tiles alone |
| Q13 still misses (needs motion) | Right |
| Q10 still misses (needs position) | Right |

Object size was not the main limit; the model was. Each change on its own, using the current code:

| Hits of 35 | Full-height views only | With tiles |
|---|---|---|
| CLIP ViT-B/32 | 22 | 21 |
| SigLIP 2 ViT-B/16 | 26 | **30** |

Tiles only helped once the model could recognise what was in them. Q11 is now first, but only just: 0.102 against 0.097 for the best frame of the wrong video. `test_main.py` checks this case and fails if the old settings are used.

## Other experiments

| Variant | Hits of 35 | Kept? |
|---|---|---|
| Frame score = maximum over all views, not the average | 29 against 30 | No |
| DFN CLIP ViT-B/16, best variant | 28 | No |
| Extra weight for tiles that change over time | 31 against 30 | No, too small a gain to justify |
| 7 x 3 tiles instead of 4 x 3 | 31 | No, 60% more views and about 50% more indexing time for one more hit |
| Reusing vectors of unchanged views | 30 with and without | Yes, 29% fewer vectors and 25% less time |
| OpenCV area resize instead of antialiased bicubic | 28 | No |
| Full question instead of the requested event only | 28 | No |

The first three were compared offline on cached vectors with 7 x 3 tiles; the rest are full runs.

**Caution:** differences of one or two hits are within noise. The labels were made by the AI agent that helped build the system, by viewing the footage, and variants were chosen on this same set, so expect lower accuracy on new videos. `main.py` never reads the labels. The 35 questions here are Q01 to Q13 plus the 22 present calibration questions.
