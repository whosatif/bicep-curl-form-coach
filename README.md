# Standing Both-Arm Bicep Curl Form Coach (`v6`)

Offline front-camera AI form coach for **standing, both-arms-together bicep curls** (barbell or dual dumbbell moving simultaneously). Uses **MediaPipe PoseLandmarker (Full)** for 3D + 2D pose tracking, a lightweight **1D CNN (`curl_front_v6.onnx`, `112 KB`, `28,405` parameters)** for multi-label form mistakes, and real-time geometric posture/timing rules.

---

## Quick Start

```bash
pip install opencv-python mediapipe onnxruntime numpy pandas
python curl_coach_live.py
```

- **Stand back** (head to knees visible) for ~1.5s until the HUD displays `STANDING OK` / `Ready! Start your bicep curls.`
- Press **`r`** to reset rep count, **`q`** or **`ESC`** to quit.
- Automatically records `live_coach_v6_test.mp4`, `live_coach_v6_12ch.csv`, and `live_coach_v6_reps.csv`.
- To test on a pre-recorded video instead of webcam:
  ```bash
  python curl_coach_live.py --video path/to/video.mp4
  ```

---

## Live RAM Usage (Measured on Windows, Python 3.12 CPU)

Measured via `WorkingSet64` (`onnxruntime` `CPUExecutionProvider` + `mediapipe` `pose_landmarker_full.task`):

| Component | Working Set RAM | Delta |
| :--- | :---: | :---: |
| Python + `onnxruntime` base | `44.0 MB` | — |
| `+ curl_front_v6.onnx` (`112 KB`, `28,405` params) | `50.9 MB` | **`+6.9 MB`** |
| `+ MediaPipe PoseLandmarker Full` (`8.96 MB`) + `OpenCV` | **`449.7 MB`** | **`+398.8 MB`** |

> The curl neural network itself adds only **~`6.9 MB`**. Almost all memory (`~399 MB`) comes from MediaPipe PoseLandmarker + OpenCV video buffers.

---

## What It Checks (14 Checks per Rep)

### A. Learned by the 1D CNN (`curl_front_v6.onnx`, 5 form mistakes)
| Check | Threshold | Loss Weight | Coaching Message |
| :--- | :---: | :---: | :--- |
| `shrug` | `0.50` | `1.0` | *"Relax your shoulders — don't shrug up."* |
| `elbow_flare` | `0.50` | `1.0` | *"Keep your elbows close to your body — don't flare out."* |
| `elbow_forward` | `0.58` | `0.7` | *"Keep your elbows pinned to your sides — don't swing forward."* |
| `body_sway` | `0.50` | `0.8` | *"Keep your body still — don't lean or swing."* |
| `leg_drive` | `0.62` | `0.4` | *"Keep your knees still — don't bounce with your legs."* |

### B. Live Pose, Sync & Timing Rules (`curl_coach_live.py`)
| Check | Condition | Action / Coaching Message |
| :--- | :--- | :--- |
| `not_curl_pose` | Sideways upper-arm angle `> 71°` | **Not counted** — blocks double-bicep flexing, T-poses, and overhead/side raises |
| `alternate_arms` | L/R correlation `< 0.55` or range ratio `< 0.45` | **Not counted** — blocks one-arm or alternating seesaw curls (*"Move both arms together at the same time"*) |
| `elbow_away` | Sideways upper-arm angle `49°–71°` | *"Keep your elbows close to your body — don't flare out."* |
| `not_standing` | Hip-to-knee drop `< 0.68` or thigh angle `> 52°` *(only when knees are inside frame `y <= 0.985`, `vis >= 0.6`)* | *"Stand up! Do bicep curls while standing, not sitting."* |
| `legs_apart` | Ankle width `> 1.85×` or knee width `> 1.55×` shoulder width *(inside frame)* | *"Keep your feet shoulder-width apart — don't stand too wide."* |
| `half_rep` | Deepest avg elbow angle `> 90°` | *"Curl higher — bring the weights all the way up."* |
| `too_fast` | Rep duration `< 1.3s` | *"Do it slower — control the lift."* |
| `too_slow` | Rep duration `> 5.0s` | *"Keep a steady pace — a bit too slow."* |
| `dropped_fast` | Lowering phase `< 0.6 ×` lifting phase | *"Lower the weight slowly — don't drop it."* |
| `uneven_arms` | `|min_L - min_R| > 20°` or (`p90(|L - R|) > 25°` with `corr < 0.90`) | *"Lift both arms evenly at the same time."* |

---

## 12 Input Channels & Lower Leg Weightage

Every rep is resampled to **`32` frames** across **`12` normalized channels** (all channels except `elbowL`/`elbowR` are zeroed relative to rep start):

- **Arms (`weight 1.0 / 0.9 / 0.6`):** `elbowL` (`1.0`), `elbowR` (`1.0`), `shrug` (`0.9`), `flareL` (`0.9`), `flareR` (`0.9`), `fwdL` (`0.6`), `fwdR` (`0.6`)
- **Torso (`weight 0.7 / 0.5`):** `sway` (`0.7`), `side_lean` (`0.7`), `lean_z` (`0.5`)
- **Legs (`lower weight 0.3`):** `knee` (`0.3`), `hip_drop` (`0.3`) — intentionally down-weighted in loss (`leg_drive = 0.4`) with a high trigger threshold (`0.62`) so normal standing knee jitter never triggers false leg warnings.

---

## Datasets Used (and What Was Held Out)

### 1. Synthetic Datasets (Evolution `v1 → v5`)
| Dataset File | People | Sets | Included in `v6`? | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `synthetic_sets.csv` (`v1`) | `60` | `3,235` | Superseded | Early clean/idealized curls (lacked real Z-drift) |
| `synthetic_sets_v3.csv` | `120` | `9,250` | Superseded | Calibrated 12-channel setup |
| `synthetic_sets_v4.csv` | `140` | `10,645` | Superseded | Added forward-drift & sway variations |
| `synthetic_sets_v5.csv` *(regenerate with `make_curl_dataset_v5.py`)* | `200` | `19,133` (`1,391,222` frames) | **Yes** (`150` train / `10` val / **`40` unseen test**) | Includes wide-bottom flare, squats, sustained sway, and clean curls with mild `3–8°` knee jitter |

### 2. Real Human Videos (`v6` Training vs Unseen Hold-Out)
- **User live webcam recordings:**
  - **In training (`38` simultaneous reps, oversampled `22×`):** `30` visually verified reps from `live_coach_v4_12ch.csv` + `8` simultaneous reps from `live_coach_v5_12ch.csv`.
  - **Held out 100% unseen (`17` reps):** `live_curl.mp4` / `live_curl_frames.csv`.
- **YouTube standing barbell / dual-curl demos:**
  - **In training (`8` front / 45°-front clips = `47` reps, oversampled `22×`):** `BfoePOn97HE`, `9BpYNH4nb_Q`, `hSTpqatft5k`, `JnLFSFurrqQ`, `N5x5M1x1Gd0`, plus `3` added in `v6` (`QciWGMjD-nM`, `SVIxV2Ro_WE`, `HnHuhf4hEWY` in `barbell_curl_out/yt_barbell_new3_12ch.csv`).
  - **Held out 100% unseen (`2` clips = `16` reps):** `6DeLZ6cbgWQ`, `dDI8ClxRS04`.
  - **Excluded (`10` clips):** `90°` sideways camera demos (`ZQWL7omZh94`, `ajXnfC6FaU0`, `4LCNSa36IaE`, `Ws62HeM4fEE`, `u9XtfyqeJd4`, `-gSM-kqNlUw`, `xUdw3EtnTLM`) and zoomed/outer-grip clips (`sZRYgQUzpow`, `F95ps05kwWk`, `KlguKtIXetQ`).
- **Mendeley real gym dataset (`real_dataset_100/`):**
  - **In training (`302` mirrored clean reps, oversampled `4×`):** `subject_001`–`020` (`good` / `none (clean)` active arm mirrored onto both L & R).
  - **Held out 100% unseen (`63` clean reps):** `subject_021`–`026`.
  - **Excluded mistake clips:** An A/B ablation showed side-view Mendeley `shrug`/`sway` examples caused false `shrug` alerts on straight-front YouTube curls, so only clean mirrored Mendeley reps were kept in `v6`.

---

## Model Comparison (`v3` vs `v4` vs `v5` vs `v6`)

All models evaluated side-by-side on the **same `40` unseen synthetic people (`3,032` windows)** and **same unseen real videos**:

| Version | Training Setup | Unseen Synthetic Clear-Mistake Catch % *(Shrug / Flare / Fwd / Sway / Leg)* | Synthetic False Alarms *(of `3,032`)* | Unseen Real Clean NN *(Atif `17` · YT `16` · Mendeley `63`)* | Live Rules |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`v3`** (`train_curl_v3.py`) | `120` syn people, `80` ep | `90% / 72% / 88% / 59% / 87%` | `389` | `9/17` · `1/16` · `60/63` | Basic thigh sitting angle only |
| **`v4`** (`train_curl_v4.py`) | `140` syn people, `90` ep | `88% / 76% / 81% / 82% / 92%` | `141` | `10/17` · `4/16` · `60/63` | Same basic sitting check |
| **`v5`** (`train_curl_v5.py`) | `160` v5 syn + `30` Atif + `31` YT + `302` Mendeley, `75` ep | `88% / 84% / 62% / 86% / 74%` | **`38`** | **`15/17` · `10/16` · `63/63`** | Anti-flex (`not_curl_pose`), `legs_apart`, `elbow_away`, hip-drop squat check |
| **`v6`** (`train_curl_v6.py`) | `150` v5 syn + `38` Atif + `47` YT + `302` Mendeley, `120` ep + `CosineAnnealingLR`, best val ckpt (ep `106`) | `86% / 89% / 67% / 87% / 82%` | `43` *(1 leg FA)* | `14/17` · `8/16` · **`63/63`** | **Same + rejects alternate/one-arm curls, stricter sync `uneven_arms`, close-up safe knees** |

---

## Reproducing Data & Training

1. Regenerate the `v5` synthetic dataset (`synthetic_sets_v5.csv` & `synthetic_set_labels_v5.csv`):
   ```bash
   python make_curl_dataset_v5.py
   ```
2. Train `curl_front_v6.onnx` + `curl_front_v6_info.json`:
   ```bash
   python train_curl_v6.py
   ```

## Repository Contents

- `curl_coach_live.py` — Live webcam / video form coach (`v6` default)
- `run_mediapipe_curl.py` — 12-channel MediaPipe feature extraction helpers
- `curl_front_v6.onnx`, `curl_front_v6_info.json` — Latest production ONNX model & thresholds/advice
- `curl_front_v3.onnx` .. `curl_front_v5.onnx` (+ `*_info.json`) — Previous versions for comparison
- `make_curl_dataset_v5.py` — Synthetic dataset generator (`200` people × `10` sets)
- `train_curl_v3.py`, `train_curl_v4.py`, `train_curl_v5.py`, `train_curl_v6.py` — Training scripts across versions
- `pose_landmarker_full.task` — MediaPipe PoseLandmarker Full weights (`8.96 MB`)
- `barbell_curl_out/`, `real_dataset_100/`, `live_coach_*` — Extracted 12-channel real datasets & rep logs
