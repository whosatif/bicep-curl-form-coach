"""Process 50 diagonal videos with MediaPipe Medium and merge with 50 front videos into real_dataset_100/."""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\ATIF\Downloads")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict_video as pv
from process_mendeley_curls import analyze_alternating

VID_ROOT = r"C:\Users\ATIF\Desktop\bicep_curl_videos"
POSE_TASK = "pose_landmarker_full.task"
FRONT_DIR = "mendeley_curls_out"
OUT_DIR = "real_dataset_100"


def auto_label_rep(row, ch_slice, is_bad):
    """Derive calibrated rule flags and 0..1 severities from real MediaPipe 3D geometry."""
    half_rep = int(row["best_elbow_deg"] > 85.0)
    too_fast = int(row["dur_s"] < 0.8)
    too_slow = int(row["dur_s"] > 4.8)
    dropped_fast = int("dropped_fast" in str(row.get("rule_flags", "")))
    uneven = 0  # alternating single-arm reps

    min_knee_deg = float(np.nanmin(ch_slice[:, 10]) * 180.0) if len(ch_slice) else 172.0
    s_shrug = float(np.clip((row["shrug"] - 0.015) / 0.055, 0.0, 1.0))
    s_flare = float(np.clip((row["uarm_deg"] - 38.0) / 24.0, 0.0, 1.0))
    s_fwd = float(np.clip((row["travel"] - 0.10) / 0.22, 0.0, 1.0))
    s_sway = float(np.clip((row["swing_deg"] - 3.5) / 8.0, 0.0, 1.0))
    s_leg = float(np.clip((170.0 - min_knee_deg) / 24.0, 0.0, 1.0))

    if not is_bad:
        s_shrug = min(s_shrug, 0.15)
        s_flare = min(s_flare, 0.15)
        s_fwd = min(s_fwd, 0.15)
        s_sway = min(s_sway, 0.15)
        s_leg = min(s_leg, 0.15)

    return {
        "rule_half_rep": half_rep,
        "rule_too_fast": too_fast,
        "rule_too_slow": too_slow,
        "rule_dropped_fast": dropped_fast,
        "rule_uneven_arms": uneven,
        "sev_shrug": round(s_shrug, 3),
        "sev_elbow_flare": round(s_flare, 3),
        "sev_elbow_forward": round(s_fwd, 3),
        "sev_body_sway": round(s_sway, 3),
        "sev_leg_drive": round(s_leg, 3),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    diag_videos = sorted(
        glob.glob(os.path.join(VID_ROOT, "diagonal_good", "*.mp4")) +
        glob.glob(os.path.join(VID_ROOT, "diagonal_bad", "*.mp4"))
    )
    print(f"Found {len(diag_videos)} diagonal videos", flush=True)

    diag_frames, diag_reps = [], []
    t_all = time.perf_counter()
    for idx, vpath in enumerate(diag_videos, 1):
        folder = os.path.basename(os.path.dirname(vpath))
        qual = "good" if folder.endswith("good") else "bad"
        fname = os.path.basename(vpath)
        subj = "_".join(fname.split("_")[:2])
        sid = f"{subj}_{qual}_diag"

        t0 = time.perf_counter()
        t, W, I, V, _ = pv.extract(vpath, POSE_TASK, every=1)
        ch = pv.channels(W, I, V)
        fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
        alt_reps = analyze_alternating(t, W, I, V)

        nan_mask = np.isnan(W[:, 0, 0])
        df = pd.DataFrame(np.round(ch, 4), columns=pv.CH)
        df.loc[nan_mask, pv.CH] = np.nan
        df.insert(0, "fps", round(fps, 1))
        df.insert(0, "t_sec", np.round(t, 3))
        df.insert(0, "frame", np.arange(len(t)))
        df.insert(0, "set_id", sid)
        df.insert(0, "person", subj)
        diag_frames.append(df)

        for k, r in enumerate(alt_reps):
            diag_reps.append({
                "person": subj, "set_id": sid, "view": "diagonal", "label": qual, "rep": k + 1, "arm": r["arm"],
                "start_s": round(r["start_s"], 2), "end_s": round(r["end_s"], 2), "dur_s": round(r["dur_s"], 2),
                "best_elbow_deg": round(r["best_elbow_deg"], 1),
                "uarm_deg": round(r["uarm_deg"], 1),
                "travel": round(r["travel"], 3),
                "shrug": round(r["shrug"], 3),
                "swing_deg": round(r["swing_deg"], 1),
                "rule_flags": ";".join(r["flags"]),
                "a": r["a"], "b": r["b"],
            })
        print(f"[{idx:2d}/{len(diag_videos)}] diag {qual:4s} {subj} | {len(t):3d}f body={(~nan_mask).mean():.0%} | "
              f"alt_reps={len(alt_reps)} | {time.perf_counter()-t0:.1f}s", flush=True)

    # Load front-view data and merge all 100 videos
    front_fr = pd.read_csv(os.path.join(FRONT_DIR, "mendeley_frames_12ch.csv"))
    front_fr["set_id"] = front_fr["set_id"] + "_front"
    diag_fr_df = pd.concat(diag_frames, ignore_index=True)
    all_fr = pd.concat([front_fr, diag_fr_df], ignore_index=True)
    all_fr.to_csv(os.path.join(OUT_DIR, "real_sets_12ch.csv"), index=False)

    front_reps = pd.read_csv(os.path.join(FRONT_DIR, "mendeley_alt_reps.csv"))
    front_reps["set_id"] = front_reps["set_id"] + "_front"
    front_reps["view"] = "front"
    diag_reps_df = pd.DataFrame(diag_reps)
    all_reps = pd.concat([front_reps, diag_reps_df], ignore_index=True)

    # Map set_id -> frame array for knee lookup
    by_sid = {sid: g.sort_values("frame") for sid, g in all_fr.groupby("set_id")}
    labeled_rows = []
    for _, r in all_reps.iterrows():
        sid = r["set_id"]
        g = by_sid[sid]
        m = (g["t_sec"] >= r["start_s"]) & (g["t_sec"] <= r["end_s"])
        ch_sl = g.loc[m, pv.CH].values
        is_bad = 1 if r["label"] == "bad" else 0
        lbls = auto_label_rep(r, ch_sl, is_bad)
        labeled_rows.append({
            "person": r["person"], "set_id": sid, "rep_index": int(r["rep"]) - 1,
            "start_s": r["start_s"], "end_s": r["end_s"],
            "view": r["view"], "arm": r["arm"], "quality": r["label"], "is_bad": is_bad,
            **lbls,
        })

    rep_lbl_df = pd.DataFrame(labeled_rows)
    rep_lbl_df.to_csv(os.path.join(OUT_DIR, "real_rep_labels.csv"), index=False)

    set_lbl_df = rep_lbl_df.groupby(["person", "set_id", "view", "quality", "is_bad"], as_index=False)[
        ["sev_shrug", "sev_elbow_flare", "sev_elbow_forward", "sev_body_sway", "sev_leg_drive"]
    ].mean().round(3)
    set_lbl_df.to_csv(os.path.join(OUT_DIR, "real_set_labels.csv"), index=False)

    print(f"\nMerged 100 videos in {time.perf_counter()-t_all:.1f}s -> {OUT_DIR}/")
    print(f"Total frames: {len(all_fr)} | Total sets: {len(set_lbl_df)} | Total labeled reps: {len(rep_lbl_df)}")
    print("Good vs Bad rep counts:", rep_lbl_df["quality"].value_counts().to_dict())


if __name__ == "__main__":
    main()
