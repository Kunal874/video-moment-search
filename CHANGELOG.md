# Changelog

## Checkpoint 3: saying no match
- Added a verifier (Qwen3.5-2B, or 0.8B without a large GPU) that checks the best three moments. Queries with none accepted return `NOT_FOUND`.
- The index now stores 1280-pixel frames: rebuild any older index.
- Added calibration and held-out questions, a calibration script and a rejection test.

## Checkpoint 2: search for details
- Model changed from CLIP ViT-B/32 to SigLIP 2 ViT-B/16.
- Added half-size tiles. A frame's score is the average of its best full-height view and best tile.
- Views that have not changed reuse their last vector.
- Added a regression test for Q11, a before/after sheet, and 18 more labelled questions (35 in total).
- Index format changed: rebuild any checkpoint 1 index.

## Checkpoint 1: find the moment
- Index and search commands using CLIP ViT-B/32 at 2 fps, with crops covering the full frame.
- Before/after clauses are removed from the question before embedding.
- Labelled development set of 17 questions, scoring script and contact sheet.
