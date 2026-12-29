# Natural-language video search

Ask a question in plain English and get the video ID and timestamp of the best matching frame.

## Run

Python 3.11. The first run downloads the CLIP weights (about 600 MB). A GPU is used if present.

```
pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`index` and `search` are separate processes. `search` reads only the saved index and never opens the videos.

## How it works

1. **Sample** 2 frames per second. Times are measured from the start of the supplied MP4.
2. **Crop** each frame into overlapping squares that cover all of it (three for 16:9).
3. **Embed** each crop with CLIP, normalise, and save as float16.
4. **Clean the question**: remove the command ("Find...") and any before/after clause, leaving the event requested.
5. **Rank** every crop by cosine similarity and return the frame that owns the best one.

**`score`** is the cosine similarity between the cleaned question and the best crop. It is for ranking only: it is not a probability, and scores from different questions are not comparable. Every query returns `FOUND`; rejection is not implemented yet.

## Results

`answers.json` holds the submitted answers and `contact_sheet.jpg` shows the frames. All five were checked by eye.

![Best frame per query](contact_sheet.jpg)

| | |
|---|---|
| Model / weights | OpenCLIP `ViT-B-32-quickgelu` / `openai` (`timm/vit_base_patch32_clip_224.openai`) |
| Device | NVIDIA RTX 4060 Laptop GPU |
| Frames processed | 240 (720 vectors) from 2 minutes of 1080p video |
| Index size | 727 KB |
| Indexing time | 2.9 s on GPU, 13.8 s on CPU (excludes model loading) |
| Warm query latency (median) | 5.4 ms on GPU, 19.4 ms on CPU |

Timings are from single runs. An earlier GPU indexing run took 4.9 s.

## Experiments

Five questions are too few to compare designs, so I added 12 more and labelled the correct time ranges by viewing the footage, before running any variant on them. A hit means the returned frame falls inside a labelled range.

| Frame view | Question text | fps | Hits (of 17) |
|---|---|---|---|
| Centre crop (plain CLIP) | full question | 2 | 11 |
| Centre crop | requested event | 2 | 13 |
| Covering crops | full question | 2 | 13 |
| Covering crops | requested event | 1 | 14 |
| **Covering crops** | **requested event** | **2** | **14** |
| Covering crops | requested event | 4 | 14 |

- **Crops:** CLIP's default centre crop discards 44% of a 16:9 frame. Covering crops cost three times the vectors.
- **Sampling rate:** accuracy was the same at 1, 2 and 4 fps, so this set does not prove 2 fps is needed. I chose it so that an event lasting half a second still gets a frame. It took 2.9 s to index against 2.4 s at 1 fps.
- **Caution:** these are small differences on two videos, with labels made by the AI agent that helped build the system.

Reproduce a row with `--crops center`, `--fps N` or `--raw-text`, then:

```
python main.py search --index index --queries dev/queries.json --out dev_answers.json
python dev/evaluate.py dev_answers.json
```

The labels are used only by `dev/evaluate.py`. `main.py` never reads them.

## A surprising result: Q05

"Show a pedestrian walking left across the foreground **after the bus and bicycle are gone**" first returned the bus, at V2 21.0 s.

**Explanation:** CLIP matches the things a sentence mentions and largely ignores absence and order, so "bus ... gone" pulls it towards buses.

**Test:** I kept the frames fixed and changed only the text.

| Text | Best frame |
|---|---|
| Full question | 21.0 s, the bus |
| "a pedestrian walking left across the foreground" | 56.0 s, the pedestrian |
| "an empty road with no bus" | 18.5 s, the bus |

Removing the clause fixed it, and the third row shows the same effect without any before/after wording.

## Known limits

- The before/after clause is removed, not enforced. If the event happens both before and after, either may be returned.
- "Before" used for position ("standing before a counter") is also cut.
- Three added questions still miss: D01 (person mid-room), D02 (person at the doors) and D04 (bus entering). CLIP finds the right objects but not their position or direction. Next test: do smaller crops fix D01 and D02?
- Timestamps assume a constant frame rate, which holds for both supplied clips.

## Files

`main.py` (index and search), `test_main.py` (checks), `dev/` (labels, scoring, contact sheet), `AGENT_LOG.md`, `CHANGELOG.md`

## Credits

Footage: MEVA dataset, Kitware Inc. and IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [mevadata.org](https://mevadata.org/). Clips were trimmed and transcoded by AI2SEE. No endorsement is implied. The videos are not included here.
Model: [CLIP](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf) (Radford et al., 2021) through [OpenCLIP](https://github.com/mlfoundations/open_clip).
