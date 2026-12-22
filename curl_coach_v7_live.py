"""Live front-camera both-arm Bicep Curl Coach v7 — 100% Neural Network (zero if/else form rules)."""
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

from curl_v7_common import (
    ABS_CH_CURL_V7, ADVICE_CURL_V7, DOWN_DEG, FRAMES, MIST_CURL_V7,
    REJECT_CURL_V7, SPATIAL_CH_CURL_V7, THRESH_CURL_V7, UP_DEG,
    extract_16_curl_channels,
)
from run_mediapipe_curl import draw_skeleton


def analyze_curl_v7_rep(rep_t, rep_arr, sess, inp_name):
    """Build 17x32 rep window and run CurlNet v7 ONNX directly — zero if/else form rules."""
    if len(rep_t) < 10:
        return None, "skipped (<10 frames)"
    if float(np.isnan(rep_arr).any(axis=1).mean()) > 0.25:
        return None, "skipped (>25% tracking lost)"

    df = pd.DataFrame(rep_arr, columns=SPATIAL_CH_CURL_V7).interpolate(limit_direction="both")
    t = np.asarray(rep_t, dtype=np.float64)
    dur = max(0.05, float(t[-1] - t[0]))
    tt = np.linspace(t[0], t[-1], FRAMES)
    spatial = np.stack([np.interp(tt, t, df[c].values) for c in SPATIAL_CH_CURL_V7]).astype(np.float32)
    for k, c in enumerate(SPATIAL_CH_CURL_V7):
        if c not in ABS_CH_CURL_V7:
            spatial[k] -= spatial[k, 0]
    dur_ramp = np.linspace(0.0, float(np.clip(dur / 6.0, 0.0, 1.8)), FRAMES, dtype=np.float32)[None, :]
    X = np.concatenate([spatial, dur_ramp], axis=0)

    logits = sess.run(None, {inp_name: X[None, ...]})[0][0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    nn_scores = {m: float(p) for m, p in zip(MIST_CURL_V7, probs)}
    return {
        "duration": dur,
        "min_elbow_deg": float(((X[0] + X[1]) * 0.5).min() * 180.0),
        "nn": nn_scores,
    }, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="curl_front_v7.onnx")
    ap.add_argument("--info", default="curl_front_v7_info.json")
    ap.add_argument("--task", default="pose_landmarker_full.task")
    ap.add_argument("--video", default=None)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--save-video", default="live_coach_v7_test.mp4")
    ap.add_argument("--save-csv", default="live_coach_v7_16ch.csv")
    ap.add_argument("--reps-csv", default="live_coach_v7_reps.csv")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.info)) if os.path.exists(args.info) else dict(
        down_deg=DOWN_DEG, up_deg=UP_DEG,
        mistake_thresholds=THRESH_CURL_V7, advice=ADVICE_CURL_V7,
    )
    thresh_map = cfg.get("mistake_thresholds", THRESH_CURL_V7)
    advice = cfg.get("advice", ADVICE_CURL_V7)
    down_deg = float(cfg.get("down_deg", DOWN_DEG))
    up_deg = float(cfg.get("up_deg", UP_DEG))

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

    t_hist, ch_hist = [], []
    rep_logs, csv_rows = [], []
    ang_smooth = deque(maxlen=max(1, int(0.3 * src_fps)))
    state, last_down, start_idx, rep_count = "down", 0, 0, 0
    ready_frames = 0
    armed = not is_webcam
    last_coach = ["Step back (head to knees) & stand straight"] if is_webcam else ["Ready"]
    last_ok = True
    last_probs = {}
    writer, rec_buf, rec_t0 = None, [], time.perf_counter()
    t0, frame_idx = time.perf_counter(), 0

    print(f"Live Curl Coach v7 Full-NN started ({args.model}, 15 NN outputs) - press 'q' or ESC to quit")
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if is_webcam:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            t_s = (frame_idx / src_fps) if not is_webcam else (time.perf_counter() - t0)
            res = lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                int(t_s * 1000) + 1,
            )
            vec = extract_16_curl_channels(res, w, h)
            t_hist.append(t_s)
            ch_hist.append(vec if vec is not None else np.full(16, np.nan, np.float32))
            if args.save_csv and is_webcam:
                vals = [np.nan] * 16 if vec is None else [round(float(v), 4) for v in vec]
                csv_rows.append(["atif", "atif_v7_live", frame_idx, round(t_s, 3), round(src_fps, 1)] + vals)

            ang_txt = "no pose"
            if vec is not None:
                e_l, e_r = float(vec[0] * 180.0), float(vec[1] * 180.0)
                ang_smooth.append((e_l + e_r) * 0.5)
                ang = float(np.mean(ang_smooth))
                ang_txt = f"L:{e_l:3.0f} R:{e_r:3.0f}"

                if not armed:
                    if ang > down_deg and vec[13] > 0.70 and t_s > 1.2:
                        ready_frames += 1
                        if ready_frames >= max(8, int(0.8 * src_fps)):
                            armed = True
                            state, last_down = "down", len(t_hist) - 1
                            last_coach = ["Ready! Start your bicep curls."]
                    else:
                        ready_frames = 0
                else:
                    idx = len(t_hist) - 1
                    if state == "down":
                        if ang > down_deg:
                            last_down = idx
                        elif ang < up_deg:
                            state, start_idx = "up", last_down
                    elif ang > down_deg:
                        dur = t_hist[idx] - t_hist[start_idx]
                        if 0.45 <= dur <= 10.0 and (idx - start_idx) >= 10:
                            out, err = analyze_curl_v7_rep(
                                t_hist[start_idx:idx + 1],
                                np.stack(ch_hist[start_idx:idx + 1]),
                                sess,
                                inp_name,
                            )
                            if out is not None:
                                last_probs = out["nn"]
                                flagged = [m for m in MIST_CURL_V7 if out["nn"][m] > float(thresh_map.get(m, 0.50))]
                                rejected = [m for m in flagged if m in REJECT_CURL_V7]
                                if rejected:
                                    last_ok = False
                                    last_coach = [f"Not counted ({', '.join(rejected)})!"] + [f"- {advice[m]}" for m in rejected[:2]]
                                    print("SKIPPED by NN:", rejected, "| nn:", {k: round(v, 2) for k, v in out["nn"].items() if v > 0.2})
                                else:
                                    rep_count += 1
                                    last_ok = (len(flagged) == 0)
                                    if last_ok:
                                        last_coach = [f"Rep #{rep_count} ({out['duration']:.1f}s): GOOD FORM! Keep going."]
                                    else:
                                        last_coach = [f"Rep #{rep_count} ({out['duration']:.1f}s):"] + [f"- {advice[m]}" for m in flagged[:3]]
                                    rep_logs.append({
                                        "rep": rep_count, "start_frame": start_idx, "end_frame": idx,
                                        "start_s": round(t_hist[start_idx], 2), "end_s": round(t_hist[idx], 2),
                                        "dur_s": round(out["duration"], 2),
                                        "min_elbow_deg": round(out["min_elbow_deg"], 1),
                                        "issues": ", ".join(flagged) if flagged else "GOOD",
                                        **{m: round(out["nn"][m], 3) for m in MIST_CURL_V7},
                                    })
                                    print(" | ".join(last_coach), "| nn:", {k: round(v, 2) for k, v in out["nn"].items() if v > 0.15})
                        state, last_down = "down", idx

            if not args.headless:
                draw_skeleton(frame, res)
                cv2.rectangle(frame, (0, 0), (w, 122), (20, 20, 20), -1)
                p_txt = "FULL-NN READY" if armed else "WARMUP (stand straight)"
                p_col = (80, 230, 120) if armed else (80, 220, 255)
                cv2.putText(frame, f"Curls (Full-NN): {rep_count} | {ang_txt} | {p_txt}",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, p_col, 2)
                c_col = (80, 230, 120) if last_ok else (80, 110, 255)
                for li, line in enumerate(last_coach[:3]):
                    cv2.putText(frame, line[:74], (12, 54 + li * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.49, c_col, 2 if li == 0 else 1)

                if last_probs:
                    y0 = 136
                    for m, p in last_probs.items():
                        th = float(thresh_map.get(m, 0.5))
                        col = (80, 90, 255) if p > th else (100, 210, 120)
                        cv2.putText(frame, f"{m:15s} {p:.2f}", (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1)
                        cv2.rectangle(frame, (182, y0 - 10), (182 + int(p * 100), y0 + 1), col, -1)
                        y0 += 17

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

                cv2.imshow("Curl Coach v7 Full-NN (q to quit, r to reset)", frame)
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
        pd.DataFrame(csv_rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + SPATIAL_CH_CURL_V7).to_csv(args.save_csv, index=False)
        print(f"Saved 16ch CSV -> {args.save_csv}")
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
