# Handoff: tiny on-phone model that tells if a standing bicep curl is done correctly

Read this first. It explains what was built, why, what was tested, and what is still missing.

## 1. The user and the goal
- User: Atif, CS student, building this for a final-year project (offline app on a cheap Android phone, e.g. Samsung A06).
- Wants: a very small, fast, accurate neural network. Input = body points from **MediaPipe**. Output = which mistake the person makes.
- First exercise: **standing bicep curl, camera straight in front** (front view).
- He wants **production quality**, not only a prototype, and is open to a large dataset.
- Style: explain in easy words, no jargon, no bluffing. Keep answers short. Say clearly what is tested and what is not.

## 2. Main decisions and the reason for each
- **Front camera changes everything.** From the front, forward-back movement (elbow drift forward, body swing forward) is hard to see in 2D. So depth from MediaPipe *world landmarks* is used, and depth-based channels get a lower weight.
- **One rep at a time.** A set (10-30 s) is a long stream of frames. Plain code counts reps from the elbow angle, cuts each rep, and resizes it to 32 frames **by time** (so phones with different fps give a similar rep). The network only sees one rep.
- **Model = small 1D CNN** (about 12 input channels x 32 frames, ~20-30k parameters). Chosen because mistakes are shapes over time (when the shoulder rises, when the elbow flares). An MLP also works as a quick baseline.
- **Not strict.** Each mistake has a severity from 0 to 1. Below 0.35 counts as fine. Channels are scaled by weight in the model (arms 1.0, shoulders 0.9, depth-based 0.5-0.6, legs 0.3). Legs also count less in the loss (leg_drive 0.4).
- **Neural network only for movement shapes.** Speed, range, left-right difference are done with plain code (simple and exact).
- **Five model outputs, each 0..1 (use sigmoid):** shrug, elbow_flare, elbow_forward, body_sway, leg_drive. A rep can have several at once.
- **Five plain-code rules:** half_rep, too_fast, too_slow, dropped_fast (lowers the weight too quickly), uneven_arms.
- **Only the change matters.** Except elbow angles, every channel has its first frame subtracted inside each rep.
- **Phone differences** (body size, distance, fps, speed): use angles and torso-length units, resize by time, train with phones/people mixed, test on unseen people and phones, check camera setup in the app.

## 3. Pipeline
MediaPipe (every frame) -> 12 channels per frame -> rep counter (smoothed average elbow angle: start when above 150 deg, curl when below 125 deg, end when above 150 deg again; rep must last 0.5-10 s) -> cut rep -> resize to 32 frames by time -> subtract first frame (non-elbow channels) -> CNN -> 5 scores. Plain-code rules run beside it.

## 4. The 12 channels (order matters)
`elbowL, elbowR, shrug, flareL, flareR, fwdL, fwdR, sway, side_lean, lean_z, knee, hip_drop`

Planned real MediaPipe definitions (**NOT yet coded or tested on real video**):
- elbowL/R: 3D elbow angle from world landmarks (shoulder, elbow, wrist), divided by 180.
- shrug: (hip-mid y - shoulder-mid y) / torso length (world coords, y points down).
- flareL/R: |elbow x - same-side hip x| / torso (world).
- fwdL/R: (shoulder z - elbow z) / torso (world). **The sign of MediaPipe's z was not verified.**
- sway: hip-mid x in the image / torso length in pixels. (World coords are hip-centered, so body sway must come from image coords.)
- side_lean: (shoulder-mid x - hip-mid x) / torso (world). lean_z: (shoulder-mid z - hip-mid z) / torso (world).
- knee: average 3D knee angle of both legs / 180. hip_drop: hip-mid y in image / torso length in pixels.
Torso length = distance between shoulder-mid and hip-mid.

## 5. Files
- `make_synthetic_sets.py` - makes the fake data (v2).
- `synthetic_sets.csv` - one row per frame: `person,set_id,frame,t_sec,fps` + 12 channels. Empty cells = MediaPipe lost tracking.
- `synthetic_set_labels.csv` - one row per rep: `person,set_id,rep_index,start_s,end_s`, `rule_half_rep, rule_too_fast, rule_too_slow, rule_dropped_fast, rule_uneven_arms` (0/1), `sev_shrug, sev_elbow_flare, sev_elbow_forward, sev_body_sway, sev_leg_drive` (0..1, slightly noisy on purpose).
- `train_curl_front.py` - loads both CSVs, counts reps, cuts, trains, tests on unseen people, tests the rules, exports `curl_front.onnx` + `curl_front_info.json`.
- `visualize_sets.py` - graphs: `--person p07`, `--set p07_s3`, `--all-people`. Works with real data in the same format.
- Real-data labels may be **per set** (no `rep_index` column): then every counted rep in that set gets that set's severities.

## 6. The fake data (v2) and what it is for
60 people, 360 sets, 219,358 frames, 3,235 reps. Includes: lost-tracking gaps (~1.5% of frames), dropped frames and 8-30 fps, camera yaw 0-25 deg, borderline severities (~7%), mistakes that travel together (swing with leg drive, elbow forward with shrug), tired late reps, rater label noise, quick hand waves that must not count as reps, and rule cases (too fast/slow, drops weight, uneven arms, half rep).
**It only tests the pipeline. It is NOT real accuracy.** The mistake patterns are formulas written by the AI, not measured from lifters. The rule thresholds were tuned on this fake data too.

## 7. What was tested and what was not
Tested (on the fake data):
- Rep counter exactly right on 345 of 360 sets (lowering the minimum rep time from 1.0 s to 0.5 s fixed missed fast reps; the cost is that a few hand waves can be counted).
- Plain-code rules caught: half_rep 100%, too_fast 87%, too_slow 98%, dropped_fast 98%, uneven_arms 99%. Thresholds: TOO_FAST_S = 1.4 s, TOO_SLOW_S = 4.8 s (counted rep time).
- Big mistakes move the intended channels about 3-7 times more than clean reps.
- All scripts compile; loader and visualizer run.

**NOT tested:**
- The neural network training. The sandbox could not install PyTorch (disk full). `train_curl_front.py` must be run in Colab first; fix any error.
- Anything on real MediaPipe output or real videos. The real-video extractor script does not exist yet.
- ONNX on a phone, speed and memory on an A06.
- Accuracy for real people. Do not quote any score from fake data as real.

## 8. What production still needs (rough estimates, not rules)
- Real data: 30-50 people for a first release, 100+ for solid; 5+ phones; different light, clothes, camera heights.
- About 150-300 clear real examples of each mistake, from at least 15 different people each.
- Labels from 1-2 coaches, with agreement checked. The model cannot be better than its labels.
- A fixed real test set of people and phones never used in training.
- A "not sure" output; an in-app camera-setup check; a "was this wrong?" button to collect corrections.

## 9. Next steps, in order
1. Run `train_curl_front.py` in Colab on the fake CSVs; fix errors.
2. Write the real-video extractor: MediaPipe pose landmarker (Tasks API, with world landmarks) -> the 12 channels -> the same two CSV formats. Suggested file layout: `data/<person>/<label>_<low|med|high>.mp4`, one clean set per file, severity low/med/high = 0.2/0.5/0.9, `correct` = all zeros.
3. Check the sign and scale of MediaPipe world z on real video, and the counter thresholds (150/125 deg, 0.5 s).
4. Record real sets, view them with `visualize_sets.py`, retrain, report accuracy **only on unseen people and phones**.
5. Export ONNX, test speed/memory on a real A06 (MediaPipe is the slow part, not this network).

## 10. Open questions for the user
- Both arms together or one arm at a time? The counter only supports both arms together. Alternating or single-arm needs per-arm counting.
- Which phone height and distance will the camera really have? Which phones are the real targets?

## 11. Known limits of the current code
- The CSV holds 12 derived measurements, not raw joint x/y, so a moving stick figure cannot be drawn from it. To draw one, also save raw landmarks.
- `visualize_sets.py` has its own copy of the rep counter and cutting code (so it needs no torch). If you change thresholds in `train_curl_front.py`, change them there too.
- Elbow-forward and forward-lean from a front camera are weak signals. Expect lower accuracy there.
