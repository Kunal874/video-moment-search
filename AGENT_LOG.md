# Agent log

Tool: Claude Code.

## Checkpoint 1
- **Instruction:** read the Stage 1 package, build the retrieval baseline, and check it against the footage.
- **Check:** viewed timestamped frames to find the true event times, then compared them with the output. Four of five answers were right, but Q05 returned the bus that the question says is gone. Re-ran the search with only the text changed: without "after the bus and bicycle are gone", the pedestrian ranked first.
- **Decision:** embed only the requested event and drop the before/after clause. On 17 labelled questions this raised hits from 13 to 14 with covering crops, and from 11 to 13 with a centre crop. Enforcing the actual order is left for later.

## Checkpoint 2
- **Instruction:** run the frozen baseline first, commit a prediction, then improve the search and compare.
- **Check:** ran smaller tiles with the original model, as predicted to fix Q11 and Q12. Both still missed. Then compared two stronger models on the same frames.
- **Decision:** the explanation (objects too small) was not enough, so the model was changed as well. Tiles were kept only because they helped the new model (26 to 30 of 35).
- **Agent mistakes caught by checks:** a faster image resize lowered hits from 30 to 28 and broke the Q11 test, so it was reverted. Running two GPU jobs at once exhausted memory, so batches are now limited to one at a time.

## Checkpoint 3
- **Instruction:** save the old results, split labelled questions into calibration and held-out, then find a rule that rejects absent requests without losing genuine ones.
- **Check:** tested whether a threshold on the search score could work. It could not (AUC 0.53), so two small vision-language models were compared as verifiers.
- **Decision:** use Qwen3.5-2B with one cut-off, committed before the held-out run. The 0.8B model later scored higher on the held-out set, but switching then would have meant tuning on it.
- **Reported, not hidden:** Q12 became a regression. Its label was checked against the footage and left unchanged.
