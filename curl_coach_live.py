"""Live front-camera both-arm bicep curl coach v6 (MediaPipe Medium + curl_front_v6.onnx + anti-flex, anti-alternate, close-up safe posture)."""
import argparse
import json
import os
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from run_mediapipe_curl import (
    CH, MIST, FRAMES, L_SH, R_SH, L_EL, R_EL, L_HP, R_HP, L_KN, R_KN, L_AN, R_AN,
    _vec, angle_3d, draw_skeleton, extract_12_channels,
)


def check_posture(res):
    """Check standing vs sitting/squatting AND legs-too-wide stance from front MediaPipe landmarks."""
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return True, False
    img, w = res.pose_landmarks[0], res.pose_world_landmarks[0]

    standing = True
    knees_ok = (
        img[L_KN].visibility >= 0.6 and img[R_KN].visibility >= 0.6
        and img[L_KN].y <= 0.985 and img[R_KN].y <= 0.985
    )
    if knees_ok:
        sh_mid = (_vec(w[L_SH]) + _vec(w[R_SH])) * 0.5
        hp_mid = (_vec(w[L_HP]) + _vec(w[R_HP])) * 0.5
        kn_mid = (_vec(w[L_KN]) + _vec(w[R_KN])) * 0.5
        torso = float(np.linalg.norm(sh_mid - hp_mid)) + 1e-6
        # Vertical hip-to-knee drop (immune to front-camera Z depth error): ~0.9 standing, <0.65 sitting/squatting
        vert_ratio = float((kn_mid[1] - hp_mid[1]) / torso)
        angles = []
        for hp, kn in ((L_HP, L_KN), (R_HP, R_KN)):
            v = _vec(w[kn]) - _vec(w[hp])
            angles.append(float(np.degrees(np.arccos(np.clip(v[1] / (np.linalg.norm(v) + 1e-6), -1.0, 1.0)))))
        if vert_ratio < 0.68 or float(np.mean(angles)) > 52.0:
            standing = False

    legs_apart = False
    sh_w = abs(w[L_SH].x - w[R_SH].x) + 1e-6
    ankles_ok = (
        img[L_AN].visibility >= 0.6 and img[R_AN].visibility >= 0.6
        and img[L_AN].y <= 0.99 and img[R_AN].y <= 0.99
    )
    if ankles_ok:
        if abs(w[L_AN].x - w[R_AN].x) / sh_w > 1.85:
            legs_apart = True
    elif knees_ok:
        if abs(w[L_KN].x - w[R_KN].x) / sh_w > 1.55:
            legs_apart = True

    return standing, legs_apart


def upper_arm_max_deg(res):
    """Max frontal sideways upper-arm angle across L & R (immune to front-camera Z error); >71deg = flex/arms raised."""
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return 0.0
    w = res.pose_world_landmarks[0]
    fl_l = float(np.degrees(np.arctan2(abs(w[L_EL].x - w[L_SH].x), max(1e-4, w[L_EL].y - w[L_SH].y))))
    fl_r = float(np.degrees(np.arctan2(abs(w[R_EL].x - w[R_SH].x), max(1e-4, w[R_EL].y - w[R_SH].y))))
    return max(fl_l, fl_r)


def analyze_rep(rep_t, rep_arr, sess, inp_name, cfg):
    if len(rep_t) < 10:
        return None, "skipped (<10 frames)"
    if float(np.isnan(rep_arr).any(axis=1).mean()) > 0.2:
        return None, "skipped (>20% tracking lost)"

    df = pd.DataFrame(rep_arr, columns=CH).interpolate(limit_direction="both")
    t = np.asarray(rep_t, dtype=np.float64)
    tt = np.linspace(t[0], t[-1], FRAMES)
    X = np.stack([np.interp(tt, t, df[c].values) for c in CH]).astype(np.float32)
    for k, c in enumerate(CH):
        if not c.startswith("elbow"):
            X[k] -= X[k, 0]

    dur = float(t[-1] - t[0])
    L, R = X[0] * 180.0, X[1] * 180.0
    corr = float(np.corrcoef(L, R)[0, 1]) if np.std(L) > 1e-3 and np.std(R) > 1e-3 else 0.0
    rng_l, rng_r = float(np.ptp(L)), float(np.ptp(R))
    rng_ratio = min(rng_l, rng_r) / max(rng_l, rng_r, 1e-6)
    p90_diff = float(np.percentile(np.abs(L - R), 90))
    if corr < 0.55 or rng_ratio < 0.45:
        return {"alternate": True, "corr": corr, "rng_ratio": rng_ratio, "duration": dur}, None

    top = int(np.argmin((L + R) / 2.0))
    rules = {
        "half_rep": bool((L.min() + R.min()) / 2.0 > cfg["half_rep_above"]),
        "too_fast": bool(dur < cfg["too_fast_s"]),
        "too_slow": bool(dur > cfg["too_slow_s"]),
        "dropped_fast": bool((FRAMES - 1 - top) < 0.6 * top),
        "uneven_arms": bool(abs(L.min() - R.min()) > 20.0 or (p90_diff > 25.0 and corr < 0.90)),
    }

    logits = sess.run(None, {inp_name: X[None, ...]})[0][0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    nn_scores = {m: float(p) for m, p in zip(MIST, probs)}
    return {"alternate": False, "duration": dur, "rules": rules, "nn": nn_scores}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="curl_front_v6.onnx")
    ap.add_argument("--info", default="curl_front_v6_info.json")
    ap.add_argument("--task", default="pose_landmarker_full.task")
    ap.add_argument("--video", default=None)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--save-video", default="live_coach_v6_test.mp4")
    ap.add_argument("--save-csv", default="live_coach_v6_12ch.csv")
    ap.add_argument("--reps-csv", default="live_coach_v6_reps.csv")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.info)) if os.path.exists(args.info) else dict(
        down_deg=140.0, up_deg=118.0, half_rep_above=90.0,
        too_fast_s=1.3, too_slow_s=5.0, flag_at_probability=0.5,
        mistake_thresholds={m: 0.5 for m in MIST}, advice={},
    )
    thresh_map = cfg.get("mistake_thresholds", {m: cfg["flag_at_probability"] for m in MIST})
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open video source")
    is_webcam = args.video is None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps <= 1 or src_fps > 120:
        src_fps = 30.0

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.task),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    t_hist, ch_hist, sit_hist, wide_hist, uarm_hist = [], [], [], [], []
    rep_logs, csv_rows = [], []
    ang_smooth = deque(maxlen=max(1, int(0.3 * src_fps)))
    state, last_down, start_idx, rep_count = "down", 0, 0, 0
    ready_standing_frames = 0
    armed = not is_webcam
    last_coach = ["Step back (head to knees) & stand straight to start"] if is_webcam else ["Ready"]
    last_ok = True
    last_probs = {}
    t0, frame_idx, last_ms, misses = time.perf_counter(), 0, -1, 0
    writer, rec_buf, rec_t0 = None, [], None
    print(f"Live Curl Coach v6 started ({args.model}) - press 'q' or ESC to quit")

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                misses += 1
                if is_webcam and misses < 20:
                    time.sleep(0.05)
                    continue
                break
            misses = 0
            if is_webcam:
                frame = cv2.flip(frame, 1)
            if rec_t0 is None:
                rec_t0 = time.perf_counter()
            h, w = frame.shape[:2]
            t_sec = (time.perf_counter() - t0) if is_webcam else (frame_idx / src_fps)
            last_ms = max(last_ms + 1, int(t_sec * 1000))

            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                last_ms,
            )
            standing, legs_apart = check_posture(res)
            uarm_deg = upper_arm_max_deg(res)
            vec = extract_12_channels(res, w, h)

            t_hist.append(t_sec)
            sit_hist.append(0 if standing else 1)
            wide_hist.append(1 if legs_apart else 0)
            uarm_hist.append(uarm_deg)
            ch_hist.append(np.full(12, np.nan, np.float32) if vec is None else vec)
            if args.save_csv and is_webcam:
                vals = [np.nan] * 12 if vec is None else [round(float(v), 4) for v in vec]
                csv_rows.append(["atif", "atif_v6_live", frame_idx, round(t_sec, 3), round(src_fps, 1)] + vals)

            ang_txt = "no pose"
            if vec is not None:
                e_l, e_r = vec[0] * 180.0, vec[1] * 180.0
                ang_smooth.append((e_l + e_r) * 0.5)
                ang = float(np.mean(ang_smooth))
                ang_txt = f"L:{e_l:3.0f}deg R:{e_r:3.0f}deg"

                if not armed:
                    if standing and not legs_apart and ang > cfg["down_deg"]:
                        ready_standing_frames += 1
                        if ready_standing_frames >= max(10, int(1.2 * src_fps)):
                            armed = True
                            last_down = len(t_hist) - 1
                            last_coach = ["Ready! Start your bicep curls."]
                    else:
                        ready_standing_frames = 0
                else:
                    idx = len(t_hist) - 1
                    if state == "down":
                        if ang > cfg["down_deg"]:
                            last_down = idx
                        elif ang < cfg["up_deg"]:
                            state, start_idx = "up", last_down
                    elif ang > cfg["down_deg"]:
                        dur = t_hist[idx] - t_hist[start_idx]
                        if 0.5 <= dur <= 10.0:
                            max_uarm = float(np.max(uarm_hist[start_idx:idx + 1]))
                            if max_uarm > 71.0:
                                # Arms raised out/up (double-bicep flex / T-pose / overhead) -> NOT a valid curl
                                last_ok = False
                                last_coach = [
                                    "Not counted as a curl!",
                                    "- " + cfg["advice"].get("not_curl_pose", "Keep elbows down by your sides."),
                                ]
                                print("SKIPPED (not a curl / arms lifted wide):", f"max_uarm={max_uarm:.0f}deg")
                            else:
                                out, err = analyze_rep(t_hist[start_idx:idx + 1], np.array(ch_hist[start_idx:idx + 1]), sess, inp_name, cfg)
                                if out is not None and out.get("alternate"):
                                    last_ok = False
                                    last_coach = [
                                        "Not counted (alternate/one-arm curl)!",
                                        "- " + cfg["advice"].get("alternate_arms", "Move both arms together at the same time."),
                                    ]
                                    print(f"SKIPPED (alternate/one-arm curl): corr={out['corr']:+.2f} rng_ratio={out['rng_ratio']:.2f}")
                                elif out is not None:
                                    rep_count += 1
                                    last_probs = out["nn"]
                                    issues = [r for r, hit in out["rules"].items() if hit]
                                    issues += [m for m, p in out["nn"].items() if p > thresh_map.get(m, 0.5)]
                                    if max_uarm > 49.0 and "elbow_flare" not in issues:
                                        issues.append("elbow_away")
                                    if float(np.mean(sit_hist[start_idx:idx + 1])) >= 0.25:
                                        issues.insert(0, "not_standing")
                                    if float(np.mean(wide_hist[start_idx:idx + 1])) >= 0.35:
                                        issues.insert(0, "legs_apart")
                                    last_ok = len(issues) == 0
                                    if last_ok:
                                        last_coach = [f"Rep #{rep_count} ({out['duration']:.1f}s): GOOD FORM! Keep going."]
                                    else:
                                        last_coach = [f"Rep #{rep_count} ({out['duration']:.1f}s):"] + [
                                            "- " + cfg["advice"].get(k, k) for k in issues[:3]
                                        ]
                                    rep_logs.append({
                                        "rep": rep_count, "start_frame": start_idx, "end_frame": idx,
                                        "start_s": round(t_hist[start_idx], 2), "end_s": round(t_hist[idx], 2),
                                        "dur_s": round(out["duration"], 2), "max_uarm_deg": round(max_uarm, 1),
                                        "issues": ", ".join(issues) if issues else "GOOD",
                                        **{k: round(v, 3) for k, v in out["nn"].items()},
                                    })
                                    print(" | ".join(last_coach), "| nn:", {k: round(v, 2) for k, v in out["nn"].items()})
                        state, last_down = "down", idx

            if not args.headless:
                draw_skeleton(frame, res)
                cv2.rectangle(frame, (0, 0), (w, 122), (20, 20, 20), -1)
                if not armed:
                    posture_txt, p_col = "WARMUP (stand tall)", (80, 220, 255)
                elif not standing:
                    posture_txt, p_col = "SITTING! STAND UP", (60, 80, 255)
                elif legs_apart:
                    posture_txt, p_col = "FEET TOO WIDE", (60, 165, 255)
                else:
                    posture_txt, p_col = "STANDING OK", (80, 230, 120)
                cv2.putText(frame, f"Reps: {rep_count} | {ang_txt} | {posture_txt}",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, p_col, 2)
                c_col = (80, 230, 120) if last_ok else (80, 110, 255)
                for li, line in enumerate(last_coach[:3]):
                    cv2.putText(frame, line[:72], (12, 54 + li * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, c_col, 2 if li == 0 else 1)

                if last_probs:
                    y0 = 142
                    for m, p in last_probs.items():
                        th = thresh_map.get(m, 0.5)
                        col = (80, 90, 255) if p > th else (100, 210, 120)
                        cv2.putText(frame, f"{m:13s} {p:.2f}", (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
                        cv2.rectangle(frame, (170, y0 - 11), (170 + int(p * 120), y0 + 1), col, -1)
                        y0 += 20

                if args.save_video and is_webcam:
                    if writer is None:
                        rec_buf.append(frame.copy())
                        if len(rec_buf) >= 15:
                            real_fps = max(8.0, min(60.0, len(rec_buf) / max(time.perf_counter() - rec_t0, 0.2)))
                            writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), real_fps, (w, h))
                            for bf in rec_buf:
                                writer.write(bf)
                            rec_buf.clear()
                    else:
                        writer.write(frame)

                cv2.imshow("Curl Coach v6 REC (q to quit, r to reset)", frame)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("r"):
                    rep_count = 0
                    last_coach = ["Reset - ready"]
                    last_ok = True
            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved video -> {args.save_video}")
    if rep_logs:
        pd.DataFrame(rep_logs).to_csv(args.reps_csv, index=False)
        print(f"Saved reps -> {args.reps_csv}")
    if args.save_csv and csv_rows and is_webcam:
        pd.DataFrame(csv_rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + CH).to_csv(args.save_csv, index=False)
        print(f"Saved 12ch CSV -> {args.save_csv}")
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
