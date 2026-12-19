"""Record a live webcam video (3s countdown, press Q/ESC when done) for predict_video.py."""
import sys
import time
import cv2


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "live_curl.mp4"
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam 0")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 60:
        fps = 30.0

    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Failed to read from webcam")
    h, w = frame.shape[:2]

    # 3-second countdown so user can step back (and measure real webcam fps)
    t_start = time.perf_counter()
    cd_frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cd_frames += 1
        frame = cv2.flip(frame, 1)
        elapsed_cd = time.perf_counter() - t_start
        rem = 3.0 - elapsed_cd
        if rem <= 0:
            if cd_frames >= 5 and elapsed_cd > 0.5:
                fps = max(8.0, min(60.0, cd_frames / elapsed_cd))
            break
        cv2.rectangle(frame, (0, 0), (w, 72), (20, 20, 20), -1)
        cv2.putText(frame, f"Step back (head to knees) - starting in {int(rem) + 1}...",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 220, 255), 2)
        cv2.putText(frame, "Press Q or ESC anytime to cancel/finish",
                    (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Live Recorder for predict_video.py", frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            cap.release()
            cv2.destroyAllWindows()
            return

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rec_t0 = time.perf_counter()
    n_frames = 0
    print(f"Recording to {out_path} ({w}x{h} @ {fps:.1f} fps) - press Q or ESC in window when done...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        writer.write(frame)
        n_frames += 1

        elapsed = time.perf_counter() - rec_t0
        disp = frame.copy()
        cv2.rectangle(disp, (0, 0), (w, 52), (20, 20, 20), -1)
        cv2.circle(disp, (24, 26), 8, (0, 0, 255), -1)
        cv2.putText(disp, f"REC {elapsed:4.1f}s  |  Do bicep curls, press Q or ESC when done",
                    (42, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        cv2.imshow("Live Recorder for predict_video.py", disp)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved {n_frames} frames ({time.perf_counter() - rec_t0:.1f}s) -> {out_path}")


if __name__ == "__main__":
    main()
