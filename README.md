# Natural-language video search

Ask a question in plain English and get the video ID and timestamp of a matching frame, or `NOT_FOUND` if nothing matches.

## Run

Python 3.11. The first run downloads the models (about 6 GB). An NVIDIA GPU with 8 GB is recommended.

```
pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`index` and `search` are separate processes. `search` reads only the saved index and never opens the videos.
With less than 7 GB of GPU memory, `search` switches to a smaller verifier. Without a GPU, a query took about a minute; add `--verifier none` to skip rejection. Also add `--crops cover` to `index`. It is about 2.7 times faster on CPU but less accurate (26 of 35 instead of 30).

## How it works

1. **Sample** 2 frames per second. Times are measured from the start of the supplied MP4.
2. **Cut** each frame into square views: full-height squares that cover the whole frame (3 for 16:9), plus half-size tiles (4 x 3) so small things take up more pixels.
3. **Embed** each view with SigLIP 2. If a view has barely changed since it was last embedded, reuse that vector.
4. **Split the question** into the event requested, a before/after relation, and the other event. For "the bus, before the cyclist appears", search for the bus.
5. **Score** each frame as the average of its best full-height view and its best tile.
6. **Apply the order**: find when the other event happens in the same video, and drop frames on the wrong side of it.
7. **Verify** the best four moments in one batch with a small vision-language model (Qwen3.5-2B), which is asked whether every detail matches. Return the strongest yes, or `NOT_FOUND`.

**`score`** is that average cosine similarity. It is for ranking only: it is not a probability, and scores from different questions are not comparable. It does not decide rejection: the verifier does.

## Results

| | Checkpoint 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Public questions correct | 5 of 5 | 11 of 13 | 17 of 20 | **21 of 24** |
| Rejects absent requests | no | no | yes | yes |
| Enforces before and after | no | no | no | yes |
| Median warm latency, GPU | about 5 ms | 19 ms | 0.8 s | 2.2 s |
| Index size | 0.7 MB | 7.7 MB | 79 MB | 79 MB |

Each column uses the public questions and videos available at that checkpoint (two videos at checkpoint 1, four after). Checkpoints 3 and 4 were timed together in the checkpoint 4 benchmark. An RTX 4060 Laptop GPU was used throughout.

- **[REPORT.md](REPORT.md)**: checkpoint 4, with event order, the measured speed-up, two failure analyses and AI suggestions.
- [results/CALIBRATION.md](results/CALIBRATION.md): checkpoint 3, how the rejection rule was chosen.
- [results/CHECKPOINT2.md](results/CHECKPOINT2.md): checkpoint 2, small details, with before and after evidence.

![Best frame per query](contact_sheet.jpg)

## Known limits

- **Movement:** each frame is judged alone, so Q13 (getting up from a chair) returns the person standing.
- **Exact position:** Q22 returns the bus half a second before it reaches the lift.
- **Order depends on confirming the other event.** If the verifier cannot confirm it, the clause is ignored. Only one before/after clause is handled, and "before" used for position is read as time.
- **Right object, wrong setting:** the verifier accepted the car-park bus for "a white bus parked inside the gym".
- Timestamps assume a constant frame rate, which holds for all four supplied clips.
- If the verifier cannot be loaded, `search` prints a warning and rejects nothing.

## Reproduce

```
python test_main.py
python main.py search --index index --queries dev/heldout.json --out heldout.json
python dev/evaluate.py heldout.json results/checkpoint4_before.json results/checkpoint4_after.json
python dev/bench.py --index index --queries results/queries.json --passes 3 --out timings.json
python dev/calibrate.py --index index --queries dev/calibration.json --verifier Qwen/Qwen3.5-2B --out margins.json
```

Variants use `--model`, `--weights`, `--crops`, `--fps`, `--still`, `--raw-text`, `--verifier`, `--accept`, `--ignore-order` and `--one-at-a-time`. `--verifier none` gives checkpoint 2 behaviour. Earlier versions: checkpoint 1 is commit `06ee556`, checkpoint 2 is `3db0aba`, checkpoint 3 is `ebfc92a`.

## Credits

Footage: MEVA dataset, Kitware Inc. and IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [mevadata.org](https://mevadata.org/). Clips were trimmed and transcoded by AI2SEE. No endorsement is implied. The videos are not included here; still frames appear in the sheets and in `dev/fixtures/`.
Verifier: [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache 2.0) through Hugging Face Transformers.
Search models: [SigLIP 2](https://arxiv.org/abs/2502.14786) and [CLIP](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf) through [OpenCLIP](https://github.com/mlfoundations/open_clip).
