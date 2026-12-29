# Agent log

Tool: Claude Code.

## Checkpoint 1
- **Instruction:** read the Stage 1 package, build the retrieval baseline, and check it against the footage.
- **Check:** viewed timestamped frames to find the true event times, then compared them with the output. Four of five answers were right, but Q05 returned the bus that the question says is gone. Re-ran the search with only the text changed: without "after the bus and bicycle are gone", the pedestrian ranked first.
- **Decision:** embed only the requested event and drop the before/after clause. On 17 labelled questions this raised hits from 13 to 14 with covering crops, and from 11 to 13 with a centre crop. Enforcing the actual order is left for later.
