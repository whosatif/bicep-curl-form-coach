# AI Bicep Curl Form Coach (`v6` Hybrid → `v7` 100% Full-NN)

An **offline, real-time front-camera gym coach** for **standing, both-arms-together bicep curls** (barbell curls or dual dumbbells lifted together).

- **`v7` (Latest — 100% Neural Network):** Predicts **all `15` form, posture, pose-gate, sync, and tempo checks** inside a single `197.6 KB` 1D CNN ONNX model (`0.145 ms/rep` on CPU) — **zero `if/else` form rules**.
- **`v6` (Hybrid Baseline):** Combines `5` NN form outputs with `10` deterministic Python rules.

Just stand in front of your laptop or phone camera, do your curls, and it **counts every clean rep** and **tells you in plain English** what went wrong if your form slips — completely **offline** (no internet, no cloud, no GPU needed).

> Looking for the Squat coach? See the sibling repo: [whosatif/squat-form-coach](https://github.com/whosatif/squat-form-coach)

---

## What's New in `v7` (`100%` Full-NN — Zero `if/else` Form Rules)

- **Run `v7` Live:** `python curl_coach_v7_live.py` (`curl_front_v7.onnx` + `curl_front_v7_info.json` + `curl_v7_common.py`)
- **`17` Input Channels (`32` frames):** All `12` `v6` channels + `uarm_max` (upper-arm abduction), `stand_ratio` (hip-to-knee drop), `stance_ratio` (ankle/knee width vs shoulders), `elbow_diff` (`|elbowL - elbowR|`), and linear `dur_norm` time ramp.
- **All `15` NN Sigmoid Outputs:** `shrug`, `elbow_flare`, `elbow_forward`, `body_sway`, `leg_drive`, `elbow_away`, `half_rep`, `too_fast`, `too_slow`, `dropped_fast`, `uneven_arms`, `alternate_arms`, `not_curl_pose`, `not_standing`, `legs_apart`. *(Lower leg weights preserved: `knee=0.3`, `hip_drop=0.3`, `leg_drive=0.4` loss weight / `0.60` threshold.)*
- **Measured `v7` Footprint (Intel 2-core / 4-thread CPU, `7.9 GB` RAM, `CUDA: False`):**
  - `curl_front_v7.onnx`: **`197.6 KB`** (`50,111` params), **`+6.6 MB`** ONNX RAM, **`446.4 MB`** total w/ MediaPipe Full + OpenCV, **`0.145 ms / rep`** CPU latency *(vs `v6`: `112.7 KB`, `28,405` params, `+6.3 MB` ONNX, `448.2 MB` total, `0.142 ms / rep`)*.
- **Unseen `50` Synthetic People (`5,969` test reps, `make_curl_dataset_v7.py` + `train_curl_v7.py`):**
  - `100%` caught (`0` FA): `elbow_away`, `too_fast`, `dropped_fast`, `uneven_arms`, `not_curl_pose`
  - `99%` caught (`0` FA): `too_slow`, `alternate_arms`, `not_standing`, `legs_apart`
  - `94–97%`: `shrug` (`97%`), `body_sway` (`97%`), `elbow_flare` (`95%`), `half_rep` (`94%`, `0` FA)
  - `91%`: `leg_drive` (`2` FA) | `76%`: `elbow_forward` *(conservative Z tolerance)*
- **Live `v7` Webcam Test (`17` reps + `1` flex, `live_coach_v7_reps.csv`):**
  - **`16/18` actions completely right** (`7/7` clean curls = `100% GOOD`, rejected `not_curl_pose` flex `0.76`, caught `too_fast + dropped_fast` combos, `body_sway`, `uneven_arms`, `too_slow`, `not_standing`, and `legs_apart`).

---

## Table of Contents
1. [How It Works (Simple Picture)](#how-it-works-simple-picture)
2. [How to Install & Run](#how-to-install--run)
3. [What the Coach Checks (All 14 Checks in Easy Words)](#what-the-coach-checks-all-14-checks-in-easy-words)
4. [Memory / RAM Usage (Measured)](#memory--ram-usage-measured)
5. [The 12 Body Signals & Lower Leg Weightage](#the-12-body-signals--lower-leg-weightage)
6. [Datasets Used (Synthetic + Real Humans + YouTube)](#datasets-used-synthetic--real-humans--youtube)
7. [Story of Versions (`v1` → `v6`) & Full Comparison Table](#story-of-versions-v1--v6--full-comparison-table)
8. [How to Regenerate Data or Retrain](#how-to-regenerate-data-or-retrain)
9. [Files in This Repo](#files-in-this-repo)

---

## How It Works (Simple Picture)

```text
  Webcam Frame
       │
       ▼
  MediaPipe PoseLandmarker Full (finds 33 body joints in 2D & 3D)
       │
       ├──► Live Posture & Safety Gates:
       │       • Are you standing? (sitting / squatting -> "Stand up!")
       │       • Feet shoulder-width apart? (too wide -> "Feet too wide")
       │       • Arms lifted up/wide to flex? (>71° sideways -> NOT counted)
       │       • Moving one arm at a time? (alternate -> NOT counted)
       │
       ▼  (When a valid both-arm curl finishes: angle goes >140° -> <118° -> >140°)
  Resample rep into 32 frames × 12 normalized body channels
       │
       ├──► Speed & Range Rules (half rep, too fast, too slow, dropped fast, uneven)
       └──► 1D CNN ONNX Model (curl_front_v6.onnx — only 112 KB!)
                 └─► Predicts: shrug, elbow_flare, elbow_forward, body_sway, leg_drive
       │
       ▼
  Live Screen Overlay + Coaching Advice + Saved Rep CSV & Video
```

---

## How to Install & Run

### 1. Install Python packages
```bash
pip install opencv-python mediapipe onnxruntime numpy pandas
```
*(PyTorch is only needed if you want to retrain models yourself with `train_curl_v6.py`.)*

### 2. Run live on your webcam
```bash
python curl_coach_live.py
```

**On-screen tips when starting:**
- Step back so your **head down to your knees** are visible.
- Stand straight for about **1.5 seconds** until the top bar turns green and says:
  `STANDING OK` / `Ready! Start your bicep curls.`
- Controls:
  - **`r`** — Reset rep counter back to `0`
  - **`q`** or **`ESC`** — Quit and save files (`live_coach_v6_test.mp4`, `live_coach_v6_reps.csv`, `live_coach_v6_12ch.csv`)

### 3. Run on a saved video file
```bash
python curl_coach_live.py --video path/to/your_video.mp4
```
Add `--headless` if you want to run without opening a window.

---

## What the Coach Checks (All 14 Checks in Easy Words)

Every time you do a rep, the system checks **14 things**: **5 learned by the AI neural network** + **9 live body/speed rules**. If everything looks clean, it counts the rep and shows **`GOOD FORM! Keep going.`**

### A. Checked by the AI Model (`curl_front_v6.onnx` — 5 Form Mistakes)

| Mistake Name | What You Are Doing Wrong | What the Coach Tells You | Threshold | Loss Weight |
| :--- | :--- | :--- | :---: | :---: |
| **`shrug`** | Lifting your shoulders up toward your ears to heave the weight | *"Relax your shoulders — don't shrug up."* | `0.50` | `1.0` |
| **`elbow_flare`** | Opening your elbows out wide sideways like wings while curling | *"Keep your elbows close to your body — don't flare out."* | `0.50` | `1.0` |
| **`elbow_forward`** | Swinging your elbows far forward away from your ribs | *"Keep your elbows pinned to your sides — don't swing forward."* | `0.58` | `0.7` |
| **`body_sway`** | Leaning back or swinging your upper body for momentum | *"Keep your body still — don't lean or swing."* | `0.50` | `0.8` |
| **`leg_drive`** | Bending knees / bouncing legs to push the bar up | *"Keep your knees still — don't bounce with your legs."* | `0.62` | `0.4` |

### B. Checked Live by Body, Sync & Timing Rules (`curl_coach_live.py` — 9 Rules)

| Rule Name | How It Detects It | What Happens / Coaching Message |
| :--- | :--- | :--- |
| **`not_curl_pose`** | Sideways angle of upper arm `> 71°` (double-bicep flex, T-pose, overhead raise) | **Not counted as a curl!** *"Keep your elbows down by your sides — don't lift arms out to flex."* |
| **`alternate_arms`** | Left & Right elbows move out of sync (`corr < 0.55`) or only one arm moves (`range ratio < 0.45`) | **Not counted!** *"Move both arms together at the same time — don't curl one by one."* |
| **`elbow_away`** | Sideways upper-arm angle stays between `49°–71°` | Counts rep + warns: *"Keep your elbows close to your body — don't flare out."* |
| **`not_standing`** | Knees visible inside frame (`y <= 0.985`, `vis >= 0.6`) and hip-to-knee drop `< 0.68` or thigh angle `> 52°` | *"Stand up! Do bicep curls while standing, not sitting."* *(Safe if you step close and knees go off-screen!)* |
| **`legs_apart`** | Feet (`> 1.85×`) or knees (`> 1.55×`) wider than shoulder width *(when visible in frame)* | *"Keep your feet shoulder-width apart — don't stand too wide."* |
| **`half_rep`** | Deepest average elbow bend stops above `90°` | *"Curl higher — bring the weights all the way up."* |
| **`too_fast`** | Rep finishes in less than `1.3` seconds | *"Do it slower — control the lift."* |
| **`too_slow`** | Rep takes longer than `5.0` seconds | *"Keep a steady pace — a bit too slow."* |
| **`dropped_fast`** | Lowering phase takes `< 0.6×` the lifting time | *"Lower the weight slowly — don't drop it."* |
| **`uneven_arms`** | Left vs Right peak differs by `> 20°`, or mid-rep lag `p90(|L - R|) > 25°` (`corr < 0.90`) | *"Lift both arms evenly at the same time."* |

---

## Memory / RAM Usage (Measured)

Measured directly on Windows (Python 3.12 CPU, `WorkingSet64`):

| Loaded Stage | Total Process RAM | Extra RAM Added |
| :--- | :---: | :---: |
| Python + `onnxruntime` base | `44.0 MB` | — |
| `+ curl_front_v6.onnx` (`112 KB`, `28,405` params) | `50.9 MB` | **`+6.9 MB`** |
| `+ MediaPipe PoseLandmarker Full` (`8.96 MB`) + OpenCV | **`449.7 MB`** | **`+398.8 MB`** |

- The curl neural network itself (`curl_front_v6.onnx`) is tiny (**`112 KB`** on disk, **`+6.9 MB`** in RAM).
- Almost all memory (`~399 MB`) comes from MediaPipe's pose detector and OpenCV camera frames, meaning the whole coach runs easily on a normal laptop CPU without a GPU.

---

## The 12 Body Signals & Lower Leg Weightage

Every rep is converted into **`32` evenly spaced time steps × `12` channels** (scaled by torso length so tall/short people and near/far camera distances look consistent; channels `3–12` are zeroed relative to the start of the rep):

| # | Channel | What It Measures | Training Weight |
| :---: | :--- | :--- | :---: |
| 1 | `elbowL` | Left elbow bend angle (`deg / 180`) | `1.0` |
| 2 | `elbowR` | Right elbow bend angle (`deg / 180`) | `1.0` |
| 3 | `shrug` | Shoulder rise relative to hips | `0.9` |
| 4 | `flareL` | Left elbow sideways distance from torso | `0.9` |
| 5 | `flareR` | Right elbow sideways distance from torso | `0.9` |
| 6 | `fwdL` | Left elbow forward/back Z-swing | `0.6` |
| 7 | `fwdR` | Right elbow forward/back Z-swing | `0.6` |
| 8 | `sway` | Upper torso sideways/total movement | `0.7` |
| 9 | `side_lean` | Shoulder tilt left/right | `0.7` |
| 10 | `lean_z` | Torso leaning backward/forward | `0.5` |
| 11 | `knee` | Knee bend bounce *(intentionally low weight)* | **`0.3`** |
| 12 | `hip_drop` | Vertical hip bounce *(intentionally low weight)* | **`0.3`** |

**Why legs have lower weightage:** From a front camera, slight knee movement or noisy MediaPipe depth happens naturally even during a clean standing curl. Keeping `knee` / `hip_drop` at `0.3`, `leg_drive` loss weight at `0.4`, and raising the `leg_drive` flag threshold to `0.62` prevents annoying false leg alerts while still catching real squat-bounces.

---

## Datasets Used (Synthetic + Real Humans + YouTube)

> **Note:** Large `.mp4` videos and `synthetic_sets*.csv` files (up to `147 MB`) are excluded by `.gitignore` so the repo stays lightweight (`27.9 MB`). All scripts to regenerate synthetic data and all extracted numeric real CSVs are included.

### 1. Synthetic Datasets (Simulated 3D MediaPipe Skeletons)
| Version | People | Total Sets | Included in `v6`? | Why It Changed |
| :--- | :---: | :---: | :---: | :--- |
| `v1` (`make_synthetic_sets.py`) | `60` | `3,235` | Superseded | First synthetic set; clean curls had almost zero Z-drift (caused false alarms on real cameras) |
| `v3` (`make_curl_dataset_v3.py`) | `120` | `9,250` | Superseded | Calibrated 12-channel layout + lower leg weightage |
| `v4` (`make_curl_dataset_v4.py`) | `140` | `10,645` | Superseded | Added forward-drift and torso sway variations |
| **`v5` (`make_curl_dataset_v5.py`)** | **`200`** | **`19,133`** (`1,391,222` frames) | **Yes** (`150` train / `10` val / **`40` unseen test**) | Largest synthetic set; added wide-bottom elbow flare, deep squats, sustained sway, and clean curls with `3–8°` natural knee jitter |

### 2. Real Human Videos (`v6` Training vs 100% Unseen Hold-Out)

- **User Webcam Recordings:**
  - **Training (`38` simultaneous reps, oversampled `22×`):** `30` visually labeled reps from `live_coach_v4_12ch.csv` + `8` simultaneous reps from `live_coach_v5_12ch.csv`.
  - **100% Held-Out Unseen (`17` reps):** `live_curl_frames.csv` (`live_curl.mp4`).
- **YouTube Standing Front Demos (`20` unique videos checked):**
  - **Training (`8` front / 45°-front clips = `47` reps, oversampled `22×`):** `5` barbell demos (`BfoePOn97HE`, `9BpYNH4nb_Q`, `hSTpqatft5k`, `JnLFSFurrqQ`, `N5x5M1x1Gd0`) + `3` added in `v6` (`QciWGMjD-nM`, `SVIxV2Ro_WE` EZ-bar, `HnHuhf4hEWY` dual dumbbell).
  - **100% Held-Out Unseen (`2` clips = `16` reps):** `6DeLZ6cbgWQ` & `dDI8ClxRS04`.
  - **Excluded (`10` clips):** `7` pure `90°` side-view videos (`ZQWL7omZh94`, `ajXnfC6FaU0`, `4LCNSa36IaE`, `Ws62HeM4fEE`, `u9XtfyqeJd4`, `-gSM-kqNlUw`, `xUdw3EtnTLM`) + `3` zoomed/outer-grip clips (`sZRYgQUzpow`, `F95ps05kwWk`, `KlguKtIXetQ`) — side-view angles distort front-camera channels.
- **Mendeley Real Gym Dataset (`real_dataset_100/`):**
  - **Training (`302` mirrored clean reps, oversampled `4×`):** `subject_001`–`020` (`good / none (clean)` active arm mirrored onto both Left & Right).
  - **100% Held-Out Unseen (`63` clean reps):** `subject_021`–`026`.
  - **Why Mendeley mistakes were excluded:** Testing mirrored side-view Mendeley `shrug`/`sway` examples caused false `shrug` alarms on straight-front YouTube curls, so only clean mirrored Mendeley reps were kept in `v6`.

---

## Story of Versions (`v1` → `v6`) & Full Comparison Table

- **`v1` / `v2` (`train_curl_front.py`):** Trained only on idealized synthetic data (`60` people). Because real front-camera curls naturally shift elbows slightly forward in MediaPipe 3D (`fwdL/R`), it triggered heavy false alarms on real humans.
- **`v3` (`train_curl_v3.py`):** Introduced explicit lower leg weightage (`0.3` / `0.4`). Still too many false alarms on real people (`1/16` clean on unseen YouTube, `389` synthetic false alarms).
- **`v4` (`train_curl_v4.py`):** Added realistic drift in `140` synthetic people; improved sway/leg accuracy (`141` false alarms), but still missed subtle front-camera elbow offsets (`4/16` on unseen YouTube) and had basic sitting rules.
- **`v5` (`train_curl_v5.py`):** Huge jump — scaled synthetic data to `200` people (`19,133` reps) AND mixed in real webcam + YouTube + clean Mendeley reps. False alarms plunged from `389 → 38`, and live rules gained double-bicep flex blocking (`not_curl_pose`), `legs_apart`, `elbow_away`, and squat-drop sitting detection.
- **`v6` (`train_curl_v6.py` + updated `curl_coach_live.py`):** Added `3` more straight-front YouTube clips + `v5` webcam reps, trained `120` epochs with **`CosineAnnealingLR` (`1e-3 → 1e-5`)** + best validation checkpoint (`epoch 106`), and fixed 3 real live issues discovered during webcam testing:
  1. Rejects **alternate / one-arm curls** (`corr < 0.55` or `rng_ratio < 0.45`).
  2. Catches mid-rep out-of-sync **`uneven_arms`**.
  3. Prevents false `"Stand up!"` alerts when stepping close to the camera crops knees below the bottom of the screen.

### Apples-to-Apples Benchmark (`v3` vs `v4` vs `v5` vs `v6`)

Tested on the **exact same `40` unseen synthetic people (`3,032` windows)** and **exact same unseen real videos**:

| Version | Trained On | Unseen Synthetic Clear-Mistake Catch % *(Shrug / Flare / Fwd / Sway / Leg)* | Synthetic False Alarms *(of `3,032`)* | Unseen Real Clean NN *(Atif `17` · YT `16` · Mendeley `63`)* | Live Rules |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`v3`** | `120` syn people (`80` ep) | `90% / 72% / 88% / 59% / 87%` | `389` | `9/17` · `1/16` · `60/63` | Basic thigh angle sitting check |
| **`v4`** | `140` syn people (`90` ep) | `88% / 76% / 81% / 82% / 92%` | `141` | `10/17` · `4/16` · `60/63` | Same basic sitting check |
| **`v5`** | `160` v5 syn + `30` Atif + `31` YT + `302` Mendeley (`75` ep) | `88% / 84% / 62% / 86% / 74%` | **`38`** | **`15/17` · `10/16` · `63/63`** | Anti-flex, `legs_apart`, `elbow_away`, hip-drop squat check |
| **`v6`** | `150` v5 syn + `38` Atif + `47` YT + `302` Mendeley (`120` ep + LR decay, best val ckpt) | `86% / 89% / 67% / 87% / 82%` *(best overall catch)* | `43` *(1 leg FA)* | `14/17` · `8/16` · **`63/63`** | **Same + blocks alternate curls, sync `uneven_arms`, close-up safe knees** |
| **`v7` (Full-NN)** | `187` v7 syn + `89×8` Atif/YT (`16ch`) + `466` Mendeley (`120` ep, `batch=128`) | `97% / 95% / 76% / 97% / 91%` + `94–100%` on all `10` new outputs | `0` on `10` new outputs (`2` leg FA) | `7/7` GOOD on live `v7`; `7/7` GOOD + `4/4` fast on unseen `v6` | **Zero `if/else` form rules — all `15` checks inside `curl_front_v7.onnx`** |

### Live `v6` Webcam Test Summary (`live_coach_v6_reps.csv`)
In the live `v6` test session (`24` counted reps + `6` skipped poses):
- **2 alternate curls** (`corr=-0.08`, `corr=+0.52`) → both rejected live (`"Not counted (alternate/one-arm curl)!"`)
- **4 double-bicep / arms-wide poses** (`76°–90°`) → all 4 rejected (`"Not counted as a curl!"`)
- **7 clean standing curls** (`#4, #6, #13, #18, #19, #20, #23`) → all `GOOD FORM!` with `0.00–0.06` NN noise
- **All mistakes caught cleanly:** `uneven_arms` (`#1–#3`), `elbow_away` (`#5, #7–#9, #24`), `half_rep` (`#5, #7–#12, #14–#15, #17, #21`), `too_fast` (`#16, #17, #22, #24`), with **zero false `"Stand up!"` alerts** when walking close (`#24`).

---

## How to Regenerate Data or Retrain

1. **Generate the `200`-person synthetic dataset** (`synthetic_sets_v5.csv`, ~`147 MB`):
   ```bash
   python make_curl_dataset_v5.py
   ```
2. **Train `curl_front_v6.onnx` + `curl_front_v6_info.json`** (requires `torch`):
   ```bash
   python train_curl_v6.py
   ```

---

## Files in This Repo

- **`curl_coach_v7_live.py`** & **`curl_v7_common.py`** — Main live webcam / video **100% Full-NN** curl coach & `17ch` pipeline (`v7`)
- **`curl_front_v7.onnx` & `curl_front_v7_info.json`** — `15`-output Full-NN ONNX model (`197.6 KB`) and thresholds
- **`make_curl_dataset_v7.py`**, **`extract_curl_v7_real.py`**, **`train_curl_v7.py`** — `v7` synthetic + deduplicated real training pipeline
- **`curl_coach_live.py`** — Previous `v6` hybrid coach (`5` NN + `10` rules)
- **`run_mediapipe_curl.py`** — MediaPipe PoseLandmarker 12-channel extractor & skeleton drawer
- **`curl_front_v3.onnx` – `v6.onnx` (+ `_info.json`)** — Previous model versions for comparison
- **`pose_landmarker_full.task`** — MediaPipe PoseLandmarker Full weights (`8.96 MB`)
- **`make_curl_dataset_v5.py`** *(plus `v3`, `v4`, `make_synthetic_sets.py`)* — Synthetic dataset generators
- **`train_curl_v6.py`** *(plus `v3`, `v4`, `v5`, `train_curl_front.py`)* — Model training scripts
- **`barbell_curl_out/`** — Extracted 12-channel CSVs & rep intervals from YouTube demos
- **`real_dataset_100/` & `mendeley_curls_out/`** — Extracted 12-channel CSVs & labels from Mendeley gym dataset
- **`live_coach_*_12ch.csv` & `live_coach_*_reps.csv`** — Numeric 12-channel coordinates and rep logs from live webcam tests
