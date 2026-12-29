# Checkpoint 2: prediction, written before changing the code

**Baseline:** checkpoint 1 code (`06ee556`), unchanged, on all four videos. Results are in `checkpoint1_baseline.json`. Q10, Q11, Q12 and Q13 miss.

**The miss I looked at:** Q11, "a person in a black jacket, green shoes and a high bun bending over a bag on the floor". The baseline returned V1 at 58.5 s. In the footage it happens in V4 from about 26 s to 35 s.

**Why I think it fails:** the bending person is roughly 100 x 240 pixels in a 1920 x 1080 frame. Each crop is a 1080-pixel square resized to 224, so the person becomes about 21 x 50 pixels, narrower than one 32-pixel CLIP patch. The bag, shoes and hair are smaller still.

**The change:** also embed smaller square tiles, half the frame height (540 pixels) with 50% overlap. The person then covers about 42 x 100 pixels.

**Prediction:**
1. Q11 moves to V4 between 26 s and 35 s.
2. Q12 (reaching for the drinks) improves for the same reason.
3. Q13 (getting up from a chair) still misses. The difficulty is motion, and each frame is embedded alone.
4. Q10 (left of the entire block of chairs) still misses, because CLIP is weak at position.
5. Vectors per frame rise from 3 to 24, so the index grows about 8 times.
