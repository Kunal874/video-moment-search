# Checkpoint 4: event order and repeated search

All 24 public answers are in `answers.json`. Labels and extra questions were written by the AI agent from the footage, and all questions use the same four videos, so expect lower accuracy elsewhere.

| Correct | Checkpoint 3 | Checkpoint 4 |
|---|---|---|
| Public questions | 19 of 24 | **21 of 24** |
| Held-out order questions | 3 of 9 | **5 of 9** |
| Held-out questions from checkpoint 3 | 23 of 26 | **24 of 26** |

The plan was committed before any code change (`89e783c`), and the rules before these runs (`7c10593`).

## What changed in the answers

**Event order.** The other event is located in the same video and confirmed by the verifier. Frames on the wrong side are removed *before* the shortlist is made. The first confirmed sighting is used, except for "after X has gone", which uses the last.

**Strongest yes, not first yes.** The verifier's margins already ranked the right moment higher for Q10 and Q21, but checkpoint 3 stopped at the first acceptable frame. Checking four moments and returning the highest margin found the right moment for 28 of 32 present calibration questions, up from 22 of 32, with one more false match (12 of 14 rejected, was 13). This fixed Q10 and Q21.

## Measured improvement: verify four frames in one batch

Profiling put embedding the question and searching at 7 ms and one verifier check at about 400 ms, so verification is the bottleneck.

| RTX 4060 Laptop, 24 questions, 3 timed passes | Median | p95 | Mean |
|---|---|---|---|
| Baseline: four separate checks | 2,882 ms | 5,773 ms | 3,352 ms |
| **Final: one batch of four** | **2,224 ms** | **4,447 ms** | **2,589 ms** |
| For reference: checkpoint 3, up to three checks, no order | 764 ms | 2,266 ms | 1,113 ms |

Batching is **23% faster** at the median and p95, and was faster in all 72 timed pairs. Checkpoint 4 is still slower than checkpoint 3, because it checks more frames.

| Same for baseline and final | |
|---|---|
| Indexed frames | 480 (four one-minute videos at 2 fps) |
| Index build time, including feature extraction | 20 s |
| Index size | 79 MB, of which about 71 MB is stored frames |
| Cold start, from launch to first answer written | 67 s (two runs; files already in the operating system's cache) |
| Peak GPU memory | 6.2 GB |

**Method** (`dev/bench.py`): one warm-up pass, then three passes over the full public list, timing each question. The GPU is synchronised before each clock reading. Times include text embedding, search, image loading and all verification. **Nothing is cached between questions.** The laptop GPU slows down when hot (about 85 °C), so the two modes alternate question by question.

**Trade-off in evidence quality.** Same model, images and questions, but not always the same frame. In half precision, a frame's margin moves by about 0.2 on average (at most 0.5) between a batch and a separate call. Five public answers returned a different frame. Four stayed correct. **Q22 was correct with separate checks (22.0 s) and is wrong with batching (17.0 s)**, so the baseline scores 22 of 24. Moment calibration questions went from 8 to 7 of 10, and held-out questions stayed at 24 of 26. The shifts go in both directions, so this looks like noise between near-ties. Batching was kept, since reversing it over one public question would be tuning on the test.

## Two failures

![Returned and correct frames](results/failures.jpg)

**Q13, "a person in a blue shirt getting up from the chair": returned V4 at 49.0 s, correct is about 8.8 to 10.3 s.** At 49.0 s the person is already standing. Getting up exists only across frames, and the frozen moment at 9.5 s looks like leaning. The best correct frame ranked 16th in search, so it was never checked, and the verifier would have given it only -0.4. A real fix is to show the verifier several consecutive frames.

**Q22, "the bus crossing in front of the orange lift, before the cyclist appears": returned V2 at 17.0 s, correct is about 17.5 to 22.0 s.** The order part works: the cyclist is found at 30.5 s. The position part fails. When the bus really is in front of the lift it hides it, so the correct frames show *less* evidence: the margin at 19.0 s was -2.2. The model prefers a frame where both are visible side by side. Tracking the bus past the lift's fixed position would address this.

Q12 is also wrong (52.5 s, just after the person draws back).

## AI suggestions

| Suggestion | Decision | Evidence |
|---|---|---|
| Batch the four checks | **Accepted** | 23% faster in 72 of 72 pairs. The agent first expected a batch to cost about the same as one check; measurement showed otherwise |
| Return the first frame the verifier accepts | **Changed** to the strongest | 22 to 28 right moments of 32 |
| Shrink the verifier's images (960/640 to 640/448 px) | **Rejected** | One check fell from 611 to 395 ms, but right moments fell from 28 to 25 of 32 |
| Stop early after a very strong yes | **Rejected** | Small estimated gain, and one more threshold to tune |
| Compute the final yes/no in full precision to stop answers changing | **Rejected** | Mean difference only fell from 0.20 to 0.19 |

## Limits

- If the other event cannot be confirmed, the before/after clause is ignored. This caused a false match in calibration (T08).
- The other event can be placed at the wrong time. For Q24, "someone in light blue has arrived there" was confirmed at 1.5 s, but the arrival is at about 42 s. The answer (54.5 s) is still right, so order did not decide it.
- Only one clause per question is handled.
