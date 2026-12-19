"""Batch-process all 50 Mendeley front-view bicep curl videos with MediaPipe Medium + curl_front (1).onnx."""
import glob
import gzip
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\ATIF\Downloads")
import predict_video as pv

VID_ROOT = r"C:\Users\ATIF\Desktop\bicep_curl_videos"
POSE_TASK = "pose_landmarker_full.task"
ONNX_PATH = r"C:\Users\ATIF\Downloads\curl_front (1).onnx"
OUT_DIR = "mendeley_curls_out"


def count_single_arm_reps(t, elbow_deg, fps, down_deg=140.0, up_deg=115.0):
    """Count reps for one arm (handles alternating curls where the other arm rests)."""
    ang = pv.moving_avg(elbow_deg, max(1, int(0.3 * fps)))
    reps, state, last_down, start = [], "down", 0, 0
    for i, a in enumerate(ang):
        if state == "down":
            if a > down_deg:
                last_down = i
            elif a < up_deg:
                state, start = "up", last_down
        elif a > down_deg:
            if 0.5 <= t[i] - t[start] <= 10.0:
                reps.append((start, i))
            state, last_down = "down", i
    return reps


def analyze_alternating(t, W, I, V):
    """Per-arm rep analysis tailored for alternating front-view curls."""
    t = np.asarray(t, float)
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    Wf = W.copy()
    for j in range(33):
        for k in range(3):
            Wf[:, j, k] = pv.fill_nan(W[:, j, k])

    hipm = (Wf[:, 23] + Wf[:, 24]) * 0.5
    shm = (Wf[:, 11] + Wf[:, 12]) * 0.5
    earm = (Wf[:, 7] + Wf[:, 8]) * 0.5
    tl = float(np.median(np.linalg.norm(hipm - shm, axis=1))) + 1e-6
    sm, sn = max(1, round(0.15 * fps)), max(1, round(0.3 * fps))

    tv = hipm - shm
    tilt = pv.moving_avg(np.degrees(np.arccos(np.clip(tv[:, 1] / (np.linalg.norm(tv, axis=1) + 1e-9), -1, 1))), sn)
    gap = pv.moving_avg((shm[:, 1] - earm[:, 1]) / tl, sn)

    out_reps = []
    for s in ("l", "r"):
        elb = pv.moving_avg(pv.angle(Wf[:, pv.LM["sh_" + s]], Wf[:, pv.LM["el_" + s]], Wf[:, pv.LM["wr_" + s]]), sm)
        uarm = pv.moving_avg(pv.angle(Wf[:, pv.LM["el_" + s]], Wf[:, pv.LM["sh_" + s]], Wf[:, pv.LM["hip_" + s]]), sm)
        erel = np.stack([pv.moving_avg(c, sn) for c in ((Wf[:, pv.LM["el_" + s]] - Wf[:, pv.LM["sh_" + s]]) / tl).T], 1)

        for a, b in count_single_arm_reps(t, elb, fps):
            sl = slice(a, b + 1)
            dur = float(t[b] - t[a])
            best_elb = float(elb[sl].min())
            max_uarm = float(uarm[sl].max())
            d = erel[sl] - erel[a:a + 3].mean(0)
            travel = float(np.percentile(np.linalg.norm(d, axis=1), 95))
            shrug = float(gap[a:a + 3].mean() - np.percentile(gap[sl], 5))
            swing = float(np.percentile(tilt[sl], 95) - np.percentile(tilt[sl], 5))
            i_top = int(elb[sl].argmin())
            lift, lower = float(t[a + i_top] - t[a]), float(t[b] - t[a + i_top])

            flags = []
            if dur < pv.TOO_FAST_S:
                flags.append("too_fast")
            if dur > pv.TOO_SLOW_S:
                flags.append("too_slow")
            if best_elb > 85.0:
                flags.append("half_rep")
            if lower < pv.DROP_RATIO * lift:
                flags.append("dropped_fast")
            if max_uarm >= pv.THRESH["uarm"][0]:
                flags.append("elbow_away")
            if travel >= pv.THRESH["travel"][0]:
                flags.append("elbow_moving")
            if shrug >= pv.THRESH["shrug"][0]:
                flags.append("shrug")
            if swing >= pv.THRESH["swing"][0]:
                flags.append("body_swing")

            out_reps.append(dict(
                arm=s.upper(), a=a, b=b, start_s=float(t[a]), end_s=float(t[b]), dur_s=dur,
                best_elbow_deg=best_elb, uarm_deg=max_uarm, travel=travel,
                shrug=shrug, swing_deg=swing, flags=flags,
            ))
    out_reps.sort(key=lambda r: r["start_s"])
    return out_reps


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    videos = sorted(glob.glob(os.path.join(VID_ROOT, "*", "*.mp4")))
    print(f"Found {len(videos)} videos in {VID_ROOT}", flush=True)

    frame_dfs = []
    rep_rows = []
    alt_rep_rows = []
    vid_rows = []

    t_all = time.perf_counter()
    for idx, vpath in enumerate(videos, 1):
        qual = os.path.basename(os.path.dirname(vpath))  # good or bad
        fname = os.path.basename(vpath)
        subj = "_".join(fname.split("_")[:2])            # subject_001
        sid = f"{subj}_{qual}"

        t0 = time.perf_counter()
        t, W, I, V, kept = pv.extract(vpath, POSE_TASK, every=1)
        ch = pv.channels(W, I, V)
        res = pv.analyze(t, W, I, V, view="front")
        net_probs = pv.run_network(ONNX_PATH, t, ch, res["windows"])
        alt_reps = analyze_alternating(t, W, I, V)
        alt_probs = pv.run_network(ONNX_PATH, t, ch, [(r["a"], r["b"]) for r in alt_reps])

        body_pct = float((~np.isnan(W[:, 0, 0])).mean())
        fps = float(res["fps"])

        # Save 12-channel frame rows
        nan_mask = np.isnan(W[:, 0, 0])
        df = pd.DataFrame(np.round(ch, 4), columns=pv.CH)
        df.loc[nan_mask, pv.CH] = np.nan
        df.insert(0, "fps", round(fps, 1))
        df.insert(0, "t_sec", np.round(t, 3))
        df.insert(0, "frame", np.arange(len(t)))
        df.insert(0, "set_id", sid)
        df.insert(0, "person", subj)
        frame_dfs.append(df)

        # Standard predict_video.py reps + ONNX
        for k, r in enumerate(res["reps"]):
            probs = net_probs[k] if k < len(net_probs) and net_probs[k] is not None else [np.nan] * 5
            rep_rows.append({
                "person": subj, "set_id": sid, "label": qual, "rep": r["rep"],
                "start_s": round(r["start_s"], 2), "end_s": round(r["end_s"], 2), "dur_s": round(r["dur"], 2),
                "best_elbow_deg": round(r.get("best_elbow", np.nan), 1),
                "uarm_deg": round(r.get("uarm", np.nan), 1),
                "travel": round(r.get("travel", np.nan), 3),
                "shrug": round(r.get("shrug", np.nan), 3),
                "swing_deg": round(r.get("swing", np.nan), 1),
                "rule_flags": ";".join(n for n, _, _ in r["flags"]),
                "n_flags": len(r["flags"]),
                **{f"net_{m}": round(float(p), 3) for m, p in zip(pv.MIST, probs)},
            })

        # Alternating-arm reps + ONNX
        for k, r in enumerate(alt_reps):
            probs = alt_probs[k] if k < len(alt_probs) and alt_probs[k] is not None else [np.nan] * 5
            alt_rep_rows.append({
                "person": subj, "set_id": sid, "label": qual, "rep": k + 1, "arm": r["arm"],
                "start_s": round(r["start_s"], 2), "end_s": round(r["end_s"], 2), "dur_s": round(r["dur_s"], 2),
                "best_elbow_deg": round(r["best_elbow_deg"], 1),
                "uarm_deg": round(r["uarm_deg"], 1),
                "travel": round(r["travel"], 3),
                "shrug": round(r["shrug"], 3),
                "swing_deg": round(r["swing_deg"], 1),
                "rule_flags": ";".join(r["flags"]),
                "n_flags": len(r["flags"]),
                **{f"net_{m}": round(float(p), 3) for m, p in zip(pv.MIST, probs)},
            })

        valid_probs = [p for p in net_probs if p is not None]
        mean_net = np.mean(valid_probs, axis=0) if valid_probs else [np.nan] * 5
        vid_rows.append({
            "person": subj, "set_id": sid, "label": qual, "file": fname,
            "frames": len(t), "fps": round(fps, 1), "body_pct": round(body_pct * 100, 1),
            "pv_reps": len(res["reps"]),
            "pv_flagged_reps": sum(1 for r in res["reps"] if r["flags"]),
            "alt_reps": len(alt_reps),
            "alt_flagged_reps": sum(1 for r in alt_reps if r["flags"]),
            "alt_mean_uarm": round(float(np.mean([r["uarm_deg"] for r in alt_reps])), 1) if alt_reps else np.nan,
            "alt_mean_swing": round(float(np.mean([r["swing_deg"] for r in alt_reps])), 1) if alt_reps else np.nan,
            "alt_mean_travel": round(float(np.mean([r["travel"] for r in alt_reps])), 3) if alt_reps else np.nan,
            "alt_mean_shrug": round(float(np.mean([r["shrug"] for r in alt_reps])), 3) if alt_reps else np.nan,
            **{f"mean_net_{m}": round(float(p), 3) for m, p in zip(pv.MIST, mean_net)},
            "notes": "; ".join(res["notes"]),
        })
        print(f"[{idx:2d}/{len(videos)}] {qual:4s} {subj} | {len(t):3d}f {fps:.0f}fps body={body_pct:.0%} | "
              f"pv_reps={len(res['reps'])} alt_reps={len(alt_reps)} | {time.perf_counter()-t0:.1f}s", flush=True)

    pd.concat(frame_dfs, ignore_index=True).to_csv(os.path.join(OUT_DIR, "mendeley_frames_12ch.csv"), index=False)
    pd.DataFrame(rep_rows).to_csv(os.path.join(OUT_DIR, "mendeley_pv_reps.csv"), index=False)
    pd.DataFrame(alt_rep_rows).to_csv(os.path.join(OUT_DIR, "mendeley_alt_reps.csv"), index=False)
    vdf = pd.DataFrame(vid_rows)
    vdf.to_csv(os.path.join(OUT_DIR, "mendeley_video_summary.csv"), index=False)

    # Also write per-set label CSV compatible with train_curl_front.py
    lbl = vdf[["person", "set_id", "label"]].copy()
    lbl["is_bad"] = (lbl["label"] == "bad").astype(int)
    lbl.to_csv(os.path.join(OUT_DIR, "mendeley_set_labels.csv"), index=False)

    print(f"\nFinished all {len(videos)} videos in {time.perf_counter() - t_all:.1f}s -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
