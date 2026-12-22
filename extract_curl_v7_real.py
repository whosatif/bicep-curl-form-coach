"""Extract 16 spatial curl channels from Atif's webcam videos + deduplicated YouTube barbell/dumbbell clips."""
import glob
import os

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from curl_v7_common import SPATIAL_CH_CURL_V7, detect_curl_reps, extract_16_curl_channels

OUT_DIR = "barbell_curl_out"
VID_DIR = r"C:\Users\ATIF\Desktop\barbell_curl_videos"
POSE_TASK = "pose_landmarker_full.task"

YT_TARGET_IDS = (
    "BfoePOn97HE", "9BpYNH4nb_Q", "hSTpqatft5k", "JnLFSFurrqQ", "N5x5M1x1Gd0",
    "QciWGMjD-nM", "SVIxV2Ro_WE", "HnHuhf4hEWY",
    "6DeLZ6cbgWQ", "dDI8ClxRS04",  # kept unseen for held-out test
)

LOCAL_VIDS = [
    ("live_coach_v4_test.mp4", "atif_curl_v4"),
    ("live_coach_v5_test.mp4", "atif_curl_v5"),
    ("live_coach_v6_test.mp4", "atif_curl_v6"),  # kept unseen
    ("live_curl.mp4", "atif_curl_orig"),           # kept unseen
]


def extract_video(path, tag):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, []
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 120:
        fps = 30.0
    stride = 2 if total_f > 1800 and fps >= 24.0 and tag.startswith("yt_") else 1

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_TASK),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    rows = []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        fi = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fi % stride == 0:
                h, w = fr.shape[:2]
                t_s = fi / fps
                res = lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)),
                    int(t_s * 1000) + 1,
                )
                vec = extract_16_curl_channels(res, w, h)
                vals = [np.nan] * 16 if vec is None else [round(float(v), 4) for v in vec]
                rows.append([tag, tag, fi, round(t_s, 3), round(fps / stride, 1)] + vals)
            fi += 1
    cap.release()
    if not rows:
        return None, []

    df = pd.DataFrame(rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + SPATIAL_CH_CURL_V7)
    raw_valid = (~df["elbowL"].isna()).values
    df[SPATIAL_CH_CURL_V7] = df[SPATIAL_CH_CURL_V7].interpolate(limit_direction="both")
    reps = detect_curl_reps(df)

    rep_rows = []
    for k, (i0, i1, t0, t1, dur) in enumerate(reps, 1):
        miss = float(1.0 - raw_valid[i0:i1 + 1].mean())
        if miss > 0.25:
            continue
        seg = df.iloc[i0:i1 + 1]
        rep_rows.append({
            "video": os.path.basename(path)[:50],
            "person": tag,
            "rep": k,
            "start_frame": int(df.loc[i0, "frame"]),
            "end_frame": int(df.loc[i1, "frame"]),
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "dur_s": round(dur, 2),
            "min_elbow_deg": round(float(((seg["elbowL"] + seg["elbowR"]) * 0.5).min() * 180.0), 1),
            "max_uarm_deg": round(float(seg["uarm_max"].max() * 90.0), 1),
            "min_stand": round(float(seg["stand_ratio"].min()), 2),
            "max_stance": round(float(seg["stance_ratio"].max()), 2),
        })
    print(f"{tag:16s}: {len(df):5d}f @ {fps:4.1f}fps | valid={raw_valid.mean()*100:4.0f}% | reps={len(rep_rows)}")
    return df, rep_rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dfs, all_reps = [], []

    # 1. Deduplicated YouTube front curl clips
    seen_ids = set()
    for vid in YT_TARGET_IDS:
        if vid in seen_ids:
            continue
        matches = sorted(glob.glob(os.path.join(VID_DIR, f"{vid}_*.mp4")))
        if not matches:
            print("Missing YT clip:", vid)
            continue
        seen_ids.add(vid)
        df, rws = extract_video(matches[0], vid)
        if df is not None and rws:
            dfs.append(df)
            all_reps.extend(rws)

    # 2. Local recorded Atif webcam videos
    for path, tag in LOCAL_VIDS:
        if os.path.exists(path):
            df, rws = extract_video(path, tag)
            if df is not None and rws:
                dfs.append(df)
                all_reps.extend(rws)

    if dfs:
        pd.concat(dfs, ignore_index=True).to_csv(os.path.join(OUT_DIR, "curl_v7_real_16ch.csv"), index=False)
        pd.DataFrame(all_reps).to_csv(os.path.join(OUT_DIR, "curl_v7_real_reps.csv"), index=False)
        print(f"Saved {len(all_reps)} unique real curl reps -> {OUT_DIR}/curl_v7_real_*.csv")


if __name__ == "__main__":
    main()
