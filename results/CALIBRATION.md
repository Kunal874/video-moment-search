# Checkpoint 3: how the rejection rule was chosen

## The rule

1. Search returns its best three moments, at least 2 seconds apart.
2. For each, Qwen3.5-2B sees the whole frame and a close-up of the best-matching tile, and is asked whether every object, colour, action and place matches.
3. Its margin is `log P(yes) - log P(no)` for the next word. The first moment with a margin of **-0.75 or more** is returned.
4. If none passes, the answer is `NOT_FOUND`.

## Step 1: a score threshold is not enough

Best possible cut on the 36 calibration questions (22 present, 14 absent):

| Signal | AUC | Present kept | Absent rejected |
|---|---|---|---|
| Search score | 0.53 | 4 of 22 | 14 of 14 |
| Search score minus score of generic text | 0.52 | 19 of 22 | 5 of 14 |
| Best frame's z-score among all frames | 0.63 | 10 of 22 | 14 of 14 |

AUC 0.5 is a coin flip. An absent skateboarder scored 0.164, while pink striped leggings that are really there scored 0.047. The score measures resemblance, not truth.

## Step 2: verify with a model that can answer questions

First comparison, same questions, full-size frames, five moments each:

| Verifier | AUC, whole frame (960 px) | AUC, whole frame and close-up |
|---|---|---|
| Qwen3.5-0.8B | 0.96 | 0.96 |
| Qwen3.5-2B | 0.97 | 0.98 |

The 2B model was chosen because it handled wrong details better: 0.8B accepted "a white backpack on a black bench" (the backpack is camouflage) and 2B rejected it firmly. The difference in totals is only one or two questions. Three moments did about as well as five.

## Step 3: choose the cut

Final program, calibration questions (`python dev/calibrate.py`; margins in `calibration_2B.json` and `calibration_0.8B.json`):

| Cut | 2B: kept / right moment / rejected | 0.8B: kept / right moment / rejected |
|---|---|---|
| -1.50 | 21 / 19 / 11 | 20 / 19 / 12 |
| **-0.75** | **21 / 19 / 13** | **20 / 19 / 12** |
| 0.00 | 19 / 17 / 13 | 20 / 19 / 12 |
| +0.75 | 16 / 15 / 14 | 17 / 16 / 14 |

Of 22 present and 14 absent. AUC here: 0.97 for 2B and 0.93 for 0.8B. For 2B, -0.75 was also the best cut with full-size frames, and one question behind the best with 1600-pixel frames, so it is not specific to one setting. The rule was committed (`735c3a6`) before the held-out questions were run.

## Step 4: results on questions not used for tuning

| | Before | After |
|---|---|---|
| **Held-out, 26:** correct | 11 | **23** |
| false matches rejected | 0 of 14 | 12 of 14 |
| genuine matches lost | 0 of 12 | 0 of 12 |
| right moment | 11 of 12 | 11 of 12 |
| **Official, 20:** correct | 13 | **17** |
| false matches rejected | 0 of 4 | 4 of 4 |
| genuine matches lost | 0 of 16 | 0 of 16 |
| right moment | 13 of 16 | 13 of 16 |

"Lost" means a genuine request answered `NOT_FOUND`.

**Held-out false matches:** H03 (a white bus *inside the gym*) returned the bus in the car park, and H09 (a blue bicycle *locked to a lamp post*) returned the moving cyclist. The verifier saw the right object and overlooked the wrong place or state.

**0.8B, for information** (`heldout_after_0.8B.json`, `checkpoint3_after_0.8B.json`): 25 of 26 held-out and 16 of 20 official, losing Q07 and Q19. It was not adopted on this evidence, since that would have turned the held-out set into tuning data.

## All 20 official questions

| | Truth | Before | After | Question |
|---|---|---|---|---|
| Q01 | present | V1 45.5 s ✓ | V1 45.5 s ✓ | Find the indoor waiting area with several rows of benches. |
| Q02 | present | V2 15.5 s ✓ | V2 15.5 s ✓ | Show a large white bus passing through the foreground of a parking lot. |
| Q03 | present | V2 34.0 s ✓ | V2 34.0 s ✓ | Find someone riding a bicycle between parked cars. |
| Q04 | present | V1 20.5 s ✓ | V1 20.5 s ✓ | Find a person seated on a pink or red bench near a window. |
| Q05 | present | V2 51.5 s ✓ | V2 51.5 s ✓ | Show a pedestrian walking left across the foreground after the bus and bicycle are gone. |
| Q06 | present | V1 3.0 s ✓ | V1 3.0 s ✓ | Find a camouflage-pattern backpack resting on a black bench. |
| Q07 | present | V2 4.5 s ✓ | V2 4.5 s ✓ | Show a small red fire hydrant on grass at the edge of a parking lot. |
| Q08 | present | V3 26.5 s ✓ | V3 26.5 s ✓ | Find the silver drink dispensers on a table near the gym bleachers. |
| Q09 | present | V4 50.5 s ✓ | V4 50.5 s ✓ | Find the orange snack packets on a folding table near lockers. |
| Q10 | present | V3 35.0 s ✗ | V3 35.0 s ✗ | Show a person in a red top standing on the wooden gym floor to the left of the entire block of chairs. |
| Q11 | present | V4 27.5 s ✓ | V4 27.5 s ✓ | Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor. |
| Q12 | present | V3 46.0 s ✓ | V3 52.5 s ✗ | Find someone in light blue reaching toward the drinks on the table next to the gym bleachers. |
| Q13 | present | V4 51.0 s ✗ | V4 59.5 s ✗ | Find a person in a blue shirt getting up from the chair behind the snack table. |
| Q14 | **absent** | V3 48.5 s ✗ | NOT_FOUND ✓ | Show a cyclist riding across the wooden floor of the gym. |
| Q15 | present | V1 53.5 s ✓ | V1 53.5 s ✓ | Show the small freestanding sign on a slim black pole beside the pale wall in the waiting room. |
| Q16 | **absent** | V2 21.0 s ✗ | NOT_FOUND ✓ | Find a bright yellow school bus driving past the parked cars. |
| Q17 | present | V1 40.5 s ✓ | V1 40.5 s ✓ | Show a light-colored handbag on a black bench beside a seated person wearing a light top. |
| Q18 | **absent** | V4 8.5 s ✗ | NOT_FOUND ✓ | Find a person in the locker-lined hallway wearing a bright yellow motorcycle helmet. |
| Q19 | present | V4 13.5 s ✗ | V4 51.5 s ✓ | Show an exchange across the snack table as the customer in dark sunglasses reaches toward the seller. |
| Q20 | **absent** | V1 47.0 s ✗ | NOT_FOUND ✓ | Find a red bicycle parked beside the pink bench in the waiting room. |

- **Gained:** Q14, Q16, Q18 and Q20 are rejected. Q19 improved because the verifier refused the first moment, where the customer is not reaching.
- **Regression:** Q12. The verifier refused the correct frame at 46.0 s and accepted 52.5 s, when the person has already drawn back.
- **Still wrong:** Q10 (position) and Q13 (movement). The verifier accepted frames that do not show what was asked.

## Limits

- Small sets: one question is 4 to 7 percentage points. All questions use the same four videos.
- The AI agent that built the system wrote the calibration and held-out questions and all labels, by viewing the footage.
- The 22 present calibration questions had already been used to choose the checkpoint 2 model. The official questions were known when the rule was designed.
- A genuine moment outside the top three can never be confirmed.
