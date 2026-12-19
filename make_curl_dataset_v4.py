"""v4: Realistic front-camera standing BOTH-ARMS-TOGETHER bicep curl synthetic dataset.

Upgrades over v3:
1. Non-cosine curl warps: top/bottom pauses, uneven lift/lower speed, small mid-rep stutters,
   and slight left-right timing jitter.
2. Multi-shape mistakes & cross-talk: early, full-rep, and late sway/shrug/leg_drive;
   big elbow_flare slightly leaks into fwd/shrug; barbell-style synced curls + dumbbell curls.
3. Real MediaPipe noise profile: slow low-frequency random-walk drift across the set,
   3-5 frame depth (z) jumps, and leg-visibility flicker (knee=0.955).
4. Hard negatives: clean curls with mild natural torso shift / wide stance so the model
   does not false-alarm on normal posture adjustments.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(101)
U = rng.uniform

N_PEOPLE, SETS_PER_PERSON = 140, 8
CH = ["elbowL", "elbowR", "shrug", "flareL", "flareR", "fwdL", "fwdR",
      "sway", "side_lean", "lean_z", "knee", "hip_drop"]
MIST = ["shrug", "elbow_flare", "elbow_forward", "body_sway", "leg_drive"]


def make_person():
    barbell = rng.random() < 0.45  # barbell curls have tighter L/R lockstep
    return dict(
        barbell=barbell,
        open=U(144, 173),
        top=U(54, 85),
        up=U(0.37, 0.53),
        dur=U(1.7, 4.3),
        noise=U(0.008, 0.022) * np.exp(rng.normal(0, 0.25)),
        asym=U(0.0, 0.025 if barbell else 0.065),
        cam_gain=U(0.85, 1.15),
        yaw=np.deg2rad(U(0, 22) * rng.choice([-1, 1])),
        habit=np.clip(rng.normal(0, 0.09, 5), 0, 0.20) * (rng.random(5) < 0.35),
        nat_fwd=U(0.18, 0.36),
        nat_lean_z=U(0.03, 0.15),
        base=dict(
            shrug=U(0.92, 1.05), flare=U(0.10, 0.25), fwd=U(-0.05, 0.06),
            sway=U(0.40, 3.20), side_lean=U(-0.04, 0.04), lean_z=U(-0.26, 0.06),
            knee=U(156, 176), hip_drop=U(0.45, 2.30),
        ),
    )


def warped_phase(u, up, pause_top, stutter_amp, stutter_c):
    """Realistic curl trajectory with optional top pause and mid-lift micro-stutter."""
    u = np.clip(u, 0.0, 1.0)
    # Stretch u smoothly to create a brief hold near the peak
    u_w = np.where(
        u < up - pause_top * 0.5,
        0.5 * u / max(up - pause_top * 0.5, 1e-4),
        np.where(
            u <= up + pause_top * 0.5,
            0.5,
            0.5 + 0.5 * (u - (up + pause_top * 0.5)) / max(1.0 - (up + pause_top * 0.5), 1e-4),
        ),
    )
    ph = 0.5 - 0.5 * np.cos(2.0 * np.pi * u_w)
    if stutter_amp > 0:
        ph = np.clip(ph - stutter_amp * np.exp(-0.5 * ((u - stutter_c) / 0.06) ** 2), 0.0, 1.0)
    return ph


def bump(u, c, w):
    return np.exp(-0.5 * ((u - c) / w) ** 2)


def draw_severities(style, focus, progress, p):
    s = np.zeros(5)
    if style == "single":
        s[MIST.index(focus)] = np.clip(rng.normal(0.68, 0.21), 0.18, 1.0)
    elif style == "mixed":
        for i in range(5):
            if rng.random() < 0.30:
                s[i] = U(0.22, 1.0)
    elif rng.random() < 0.12:
        s[rng.integers(0, 5)] = U(0.0, 0.22)

    if rng.random() < 0.18:
        s[rng.integers(0, 5)] = U(0.20, 0.46)
    if s[3] > 0.5 and rng.random() < 0.42:
        s[4] = max(s[4], s[3] * U(0.4, 0.85))
    if s[2] > 0.5 and rng.random() < 0.38:
        s[0] = max(s[0], s[2] * U(0.4, 0.80))

    s = s * (1.0 + 0.35 * progress)
    s = np.maximum(s, p["habit"])
    s = np.maximum(s, (rng.random(5) < 0.45) * U(0, 0.13, 5))
    return np.clip(s, 0, 1)


def simulate_set(p, fps, n_reps, style, focus):
    t = U(1.4, 2.8) if rng.random() < 0.3 else U(0.8, 1.4)
    reps, windows = [], []
    for k in range(n_reps):
        dur, up = p["dur"] * U(0.8, 1.25), p["up"]
        uneven = (rng.random() < 0.04) if p["barbell"] else (rng.random() < 0.07)
        r = rng.random()
        if r < 0.08:
            dur = U(0.85, 1.32)
        elif r < 0.13:
            dur = U(5.4, 8.5)
        if rng.random() < 0.08:
            up = U(0.66, 0.80)
        windows.append((t, t + dur))
        reps.append(dict(
            dur=dur, up=up, uneven=uneven, half=rng.random() < 0.09, k=k,
            pause=U(0.0, 0.14), stut_a=U(0.0, 0.08) if rng.random() < 0.35 else 0.0,
            stut_c=U(0.18, 0.42),
        ))
        t += dur + U(0.2, 0.9)

    T = t + U(0.8, 1.4)
    times = np.arange(0, T, 1.0 / fps)
    times = times + rng.normal(0, 0.04 / fps, len(times))
    n, b = len(times), p["base"]
    d = {c: np.zeros(n) for c in CH}
    inrep = np.zeros(n, bool)
    lag = U(-0.02, 0.02) if p["barbell"] else U(-0.045, 0.045)
    rows = []

    for rp, (a, e) in zip(reps, windows):
        sev = draw_severities(style, focus, rp["k"] / max(n_reps - 1, 1), p)
        m = (times >= a) & (times < e)
        inrep |= m
        u = (times[m] - a) / (e - a)
        phL = warped_phase(u, rp["up"], rp["pause"], rp["stut_a"], rp["stut_c"])
        phR = warped_phase(u + lag, rp["up"], rp["pause"], rp["stut_a"], rp["stut_c"])

        top = U(94, 122) if rp["half"] else p["top"]
        topR = top * (1 + p["asym"]) + (U(24, 40) if rp["uneven"] else 0)
        d["elbowL"][m] = (p["open"] + (top - p["open"]) * phL) / 180.0
        d["elbowR"][m] = (p["open"] + (topR - p["open"]) * phR) / 180.0

        s_sh, s_fl, s_fw, s_sw, s_lg = sev
        # Multi-shape shrug (peak mid-rep or sustained late)
        sh_shape = bump(u, U(0.35, 0.65), U(0.16, 0.28))
        d["shrug"][m] += (0.008 + s_sh * 0.11) * sh_shape

        # Elbow flare + realistic slight cross-talk into fwd/shrug when flaring big
        side = rng.choice([-1, 1])
        d["flareL"][m] += (0.025 + s_fl * 0.24) * phL * (1 + 0.25 * side)
        d["flareR"][m] += (0.025 + s_fl * 0.24) * phR * (1 - 0.25 * side)

        # Natural forward drift + bad forward swing + small flare crosstalk
        fwd_extra = s_fw * 0.34 + s_fl * U(0.0, 0.06)
        d["fwdL"][m] += (p["nat_fwd"] + fwd_extra) * phL
        d["fwdR"][m] += (p["nat_fwd"] + fwd_extra) * phR

        # Multi-shape body sway: early impulse OR full-rep lean-back
        if rng.random() < 0.55:
            bs = bump(u, U(0.12, 0.38), U(0.12, 0.22))
        else:
            bs = phL  # sustained lean-back through the whole curl
        # Hard negative: minor natural weight shift (~0.02-0.04) even on clean reps
        nat_sway = U(0.015, 0.045)
        d["sway"][m] += (nat_sway + s_sw * 0.16) * bs * rng.choice([-1, 1])
        d["side_lean"][m] += (U(0.008, 0.025) + s_sw * 0.14) * bs * rng.choice([-1, 1])
        d["lean_z"][m] += (p["nat_lean_z"] + s_sw * 0.28) * bs

        # Single or double-bounce leg drive
        bl = bump(u, U(0.08, 0.25), 0.11)
        if s_lg > 0.4 and rng.random() < 0.35:
            bl = np.maximum(bl, 0.6 * bump(u, U(0.55, 0.75), 0.10))
        nat_knee = U(2.0, 6.0) / 180.0
        d["knee"][m] += -(nat_knee + s_lg * 26.0 / 180.0) * bl
        d["hip_drop"][m] += (0.015 + s_lg * 0.12) * bl

        noisy = np.clip(sev + rng.normal(0, 0.055, 5), 0, 1)
        rows.append((a, e, noisy, rp))

    for c in ("elbowL", "elbowR"):
        d[c] = np.where(inrep, d[c], p["open"] / 180.0)

    # Resting hand waves outside reps
    for lo, hi in ((0.2, windows[0][0] - 0.9), (windows[-1][1] + 0.3, T - 0.9)):
        if hi - lo > 1 and rng.random() < 0.25:
            ws, wd = U(lo, hi), U(0.3, 0.65)
            m = (times >= ws) & (times < ws + wd) & ~inrep
            if m.any():
                depth = U(100, 128) / 180.0
                bump_ = np.sin(np.pi * (times[m] - ws) / wd) ** 2
                d["elbowL"][m] -= (p["open"] / 180.0 - depth) * bump_
                d["elbowR"][m] -= (p["open"] / 180.0 - depth * U(0.95, 1.08)) * bump_

    c_, s_ = np.cos(p["yaw"]), np.sin(p["yaw"])
    for fl, fw in (("flareL", "fwdL"), ("flareR", "fwdR"), ("side_lean", "lean_z")):
        d[fl], d[fw] = d[fl] * c_ + d[fw] * s_, d[fw] * c_ - d[fl] * s_

    d["shrug"] += b["shrug"]
    d["flareL"] += b["flare"]
    d["flareR"] += b["flare"]
    d["fwdL"] += b["fwd"]
    d["fwdR"] += b["fwd"]
    d["sway"] += b["sway"]
    d["side_lean"] += b["side_lean"]
    d["lean_z"] += b["lean_z"]
    d["knee"] += b["knee"] / 180.0
    d["hip_drop"] += b["hip_drop"]

    for c in CH:
        scale = p["noise"] * {"fwdL": 3.5, "fwdR": 3.5, "lean_z": 3.2, "sway": 2.0,
                              "side_lean": 1.6, "knee": 1.2, "hip_drop": 1.5}.get(c, 0.9)
        # Low-frequency random-walk drift (smoothed) + frame jitter
        drift = np.cumsum(rng.normal(0, scale * 0.22, n))
        drift = drift - np.linspace(drift[0], drift[-1], n)
        d[c] = d[c] * (1.0 if c in ("elbowL", "elbowR", "knee") else p["cam_gain"]) + drift + \
               np.convolve(rng.normal(0, scale, n + 2), [0.25, 0.5, 0.25], "valid")
        # Occasional 3-5 frame depth/occlusion jump
        if c in ("fwdL", "fwdR", "lean_z") and rng.random() < 0.35:
            j0 = rng.integers(0, max(n - 5, 1))
            d[c][j0:j0 + rng.integers(2, 5)] += rng.normal(0, scale * 4.0)
        for _ in range(int(n * 0.01)):
            d[c][rng.integers(0, n)] += rng.normal(0, scale * 5)

    # Knee out-of-frame flicker (like real webcam)
    if rng.random() < 0.28:
        flicker = rng.random(n) < U(0.05, 0.25)
        d["knee"] = np.where(flicker, 0.955, d["knee"])

    arr = np.stack([d[c] for c in CH], 1)
    keep = rng.random(n) > U(0, 0.12)
    keep[0] = keep[-1] = True
    times, arr = times[keep], arr[keep]
    n = len(times)
    for _ in range(int(rng.integers(0, 3)) if rng.random() < 0.45 else 0):
        s0 = rng.integers(0, max(n - 10, 1))
        arr[s0:s0 + rng.integers(2, 10)] = np.nan
    arr[rng.random(n) < 0.005] = np.nan
    return times, arr, rows


def main():
    frames, labels = [], []
    for pid in range(1, N_PEOPLE + 1):
        p = make_person()
        for s in range(SETS_PER_PERSON):
            style = rng.choice(["clean", "single", "mixed"], p=[0.35, 0.40, 0.25])
            fps = int(rng.choice([12, 15, 20, 24, 30]))
            sid = f"p{pid:03d}_s{s}"
            times, arr, reps = simulate_set(p, fps, int(rng.integers(7, 13)), style, rng.choice(MIST))
            df = pd.DataFrame(np.round(arr, 4), columns=CH)
            df.insert(0, "fps", fps)
            df.insert(0, "t_sec", np.round(times, 3))
            df.insert(0, "frame", np.arange(len(times)))
            df.insert(0, "set_id", sid)
            df.insert(0, "person", f"p{pid:03d}")
            frames.append(df)
            for k, (a, e, sev, rp) in enumerate(reps):
                labels.append([
                    f"p{pid:03d}", sid, k, round(a, 2), round(e, 2),
                    int(rp["half"]), int(rp["dur"] < 1.3), int(rp["dur"] > 5.0),
                    int(rp["up"] > 0.625), int(rp["uneven"]),
                ] + [round(float(x), 3) for x in sev])

    pd.concat(frames).to_csv("synthetic_sets_v4.csv", index=False)
    pd.DataFrame(
        labels,
        columns=["person", "set_id", "rep_index", "start_s", "end_s",
                 "rule_half_rep", "rule_too_fast", "rule_too_slow",
                 "rule_dropped_fast", "rule_uneven_arms"] + ["sev_" + m for m in MIST],
    ).to_csv("synthetic_set_labels_v4.csv", index=False)
    print(f"v4 dataset ready: {sum(len(f) for f in frames)} frames, {len(labels)} reps, {N_PEOPLE * SETS_PER_PERSON} sets")


if __name__ == "__main__":
    main()
