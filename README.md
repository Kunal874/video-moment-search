# Natural-language video search

Ask a question in plain English and get the video ID and timestamp of the best matching frame.

## Run

Python 3.11. The first run downloads the model (about 1.5 GB). An NVIDIA GPU is strongly recommended.

```
pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`index` and `search` are separate processes. `search` reads only the saved index and never opens the videos.
Without a GPU, add `--crops cover` to `index`. It is about 2.7 times faster on CPU but less accurate (26 of 35 instead of 30).

## How it works

1. **Sample** 2 frames per second. Times are measured from the start of the supplied MP4.
2. **Cut** each frame into square views: full-height squares that cover the whole frame (3 for 16:9), plus half-size tiles (4 x 3) so small things take up more pixels.
3. **Embed** each view with SigLIP 2. If a view has barely changed since it was last embedded, reuse that vector.
4. **Clean the question**: remove the command ("Find...") and any before/after clause, leaving the event requested.
5. **Score** each frame as the average of its best full-height view and its best tile. Return the top frame.

**`score`** is that average cosine similarity. It is for ranking only: it is not a probability, and scores from different questions are not comparable. Every query returns `FOUND`; rejection is not implemented yet.

## Results at checkpoint 2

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

![Best frame per query](contact_sheet.jpg)

**Before and after:** [`results/before_after.jpg`](results/before_after.jpg) shows the top five moments for every question from both versions, with correct ones in green. The raw data is in `results/`.

**Regressions:** no question that checkpoint 1 answered correctly became wrong, and none has fewer correct moments in its top five. The cost is in time, storage and CPU use.

## Investigating a miss: Q11

*"Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."*
Checkpoint 1 returned the wrong video. The best correct frame ranked 128th of 480.

**Explanation:** the person is about 100 pixels wide. Shrinking a 1080-pixel square to 224 leaves about 21 pixels, less than one of CLIP's 32-pixel patches.

**Prediction:** written and committed before any code changed, in [`results/PREDICTION.md`](results/PREDICTION.md).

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

**Caution:** differences of one or two hits are within noise. The labels were made by the AI agent that helped build the system, by viewing the footage, and variants were chosen on this same set, so expect lower accuracy on new videos. `main.py` never reads the labels.

## Known limits

- **Motion:** Q13 (getting up from a chair) returns the person already standing. Each frame is embedded alone.
- **Position:** Q10 (left of the entire block of chairs) returns the right person beside the wrong part of the chairs.
- **Order:** a before/after clause is removed, not enforced. "Before" used for position is also cut.
- Timestamps assume a constant frame rate, which holds for all four supplied clips.

## Reproduce

```
python test_main.py
python main.py search --index index --queries dev/queries.json --out dev_answers.json
python dev/evaluate.py dev_answers.json
```

Variants use `--model`, `--weights`, `--crops`, `--fps`, `--still` and `--raw-text`. Checkpoint 1 is commit `06ee556`.

## Credits

Footage: MEVA dataset, Kitware Inc. and IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [mevadata.org](https://mevadata.org/). Clips were trimmed and transcoded by AI2SEE. No endorsement is implied. The videos are not included here; still frames appear in the sheets and in `dev/fixtures/`.
Models: [SigLIP 2](https://arxiv.org/abs/2502.14786) and [CLIP](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf) through [OpenCLIP](https://github.com/mlfoundations/open_clip).
