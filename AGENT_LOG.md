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

## Checkpoint 4
- **Instruction:** run checkpoint 3 unchanged on all 24 questions, commit order questions and a prediction, enforce before and after, then make one measured speed-up.
- **Check:** profiled one query, then timed separate and batched verification in alternation, because the laptop GPU slows down when hot.
- **Decision:** batch the checks (23% faster in 72 of 72 pairs). Smaller images were faster still but lost right moments, so they were rejected.
- **Agent assumptions proved wrong:** that a batch of four would cost about as much as one check, that batching would leave every answer unchanged (five moved, and Q22 became wrong), and that rounding at the final step explained it (it explained little). `REPORT.md` lists all suggestions with their evidence.
- **Prediction outcome:** Q21 was expected to stay wrong and was fixed, by returning the strongest yes and not by order.
