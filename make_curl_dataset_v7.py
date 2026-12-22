"""Synthetic Bicep Curl v7 generator: 250 people x 16 sets = 4,000 sets (~32k reps) for Full-NN (15 outputs)."""
import numpy as np
import pandas as pd

from curl_v7_common import MIST_CURL_V7, SPATIAL_CH_CURL_V7

RNG = np.random.default_rng(707)
PEOPLE = 250
SETS_PER_PERSON = 16
FPS = 30.0


def bump(u, center=0.5, width=0.20):
    return np.exp(-0.5 * ((u - center) / width) ** 2)


def smooth_pulse(u, peak_u):
    return np.where(
        u <= peak_u,
        0.5 - 0.5 * np.cos(np.pi * u / max(peak_u, 1e-4)),
        0.5 - 0.5 * np.cos(np.pi * (1.0 - u) / max(1.0 - peak_u, 1e-4)),
    )


def make_rep(cfg, m):
    shrug_m = m["shrug"]
    flare_m = m["elbow_flare"]
    fwd_m = m["elbow_forward"]
    sway_m = m["body_sway"]
    leg_m = m["leg_drive"]
    away_m = m["elbow_away"]
    half_m = m["half_rep"]
    fast_m = m["too_fast"]
    slow_m = m["too_slow"]
    drop_m = m["dropped_fast"]
    uneven_m = m["uneven_arms"]
    alt_m = m["alternate_arms"]
    notpose_m = m["not_curl_pose"]
    notsit_m = m["not_standing"]
    apart_m = m["legs_apart"]

    if fast_m > 0.5:
        dur = RNG.uniform(0.55, 1.22)
    elif slow_m > 0.5:
        dur = RNG.uniform(5.25, 8.20)
    elif RNG.random() < 0.16:
        dur = RNG.uniform(1.38, 1.62) if RNG.random() < 0.65 else RNG.uniform(4.20, 4.82)
    else:
        dur = RNG.uniform(1.75, 4.00)

    n = max(14, int(round(dur * FPS)))
    u = np.linspace(0.0, 1.0, n)

    if drop_m > 0.5:
        # Concentric slow/normal, eccentric drop < 0.55 * concentric time
        peak_u = RNG.uniform(0.66, 0.84)
    else:
        peak_u = RNG.uniform(0.36, 0.55)

    q_base = smooth_pulse(u, peak_u)
    stand_deg = cfg["open_deg"]
    top_deg = RNG.uniform(94.0, 115.0) if half_m > 0.5 else RNG.uniform(48.0, 84.0)
    if half_m <= 0.5 and RNG.random() < 0.12:
        top_deg = RNG.uniform(80.0, 86.5)  # hard negative near parallel boundary

    el_l = stand_deg - (stand_deg - top_deg) * q_base
    el_r = stand_deg - (stand_deg - top_deg) * q_base

    if alt_m > 0.5:
        if RNG.random() < 0.55:
            # One arm curls cleanly, other stays nearly relaxed
            side = RNG.choice([-1, 1])
            still_amp = RNG.uniform(2.0, 15.0)
            if side > 0:
                el_r = stand_deg - still_amp * q_base
            else:
                el_l = stand_deg - still_amp * q_base
        else:
            # Out-of-phase alternating curls (one curls while the other extends)
            q_opp = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.clip(u + RNG.uniform(0.35, 0.55), 0.0, 1.0))
            if RNG.random() < 0.5:
                el_r = stand_deg - (stand_deg - top_deg) * q_opp
            else:
                el_l = stand_deg - (stand_deg - top_deg) * q_opp
    elif uneven_m > 0.5:
        short_by = RNG.uniform(24.0, 46.0)
        if RNG.random() < 0.5:
            el_l = stand_deg - max(18.0, (stand_deg - top_deg - short_by)) * q_base
        else:
            el_r = stand_deg - max(18.0, (stand_deg - top_deg - short_by)) * q_base
    else:
        asym = RNG.uniform(-6.0, 6.0)
        el_l += 0.5 * asym * q_base
        el_r -= 0.5 * asym * q_base

    elbow_l = np.clip(el_l / 180.0, 0.15, 1.0)
    elbow_r = np.clip(el_r / 180.0, 0.15, 1.0)
    elbow_diff = np.abs(elbow_l - elbow_r)

    shrug = cfg["shrug0"] + shrug_m * RNG.uniform(0.08, 0.22) * q_base + RNG.uniform(0.0, 0.025) * q_base

    # Flare vs elbow_away vs not_curl_pose
    fl_base = cfg["flare0"]
    fl_l = fl_base + flare_m * RNG.uniform(0.16, 0.40) * bump(u, peak_u + RNG.uniform(-0.1, 0.2), 0.25)
    fl_r = fl_base + flare_m * RNG.uniform(0.16, 0.40) * bump(u, peak_u + RNG.uniform(-0.1, 0.2), 0.25)

    if notpose_m > 0.5:
        # Arms lifted > 72 deg (double-bicep flex / lateral hold)
        uarm_deg = RNG.uniform(75.0, 118.0) * (0.4 + 0.6 * q_base)
        fl_l += 0.25 * q_base
        fl_r += 0.25 * q_base
    elif away_m > 0.5:
        # Elbows held away 51-68 deg without full pose abduction
        uarm_deg = RNG.uniform(51.0, 68.0) * (0.45 + 0.55 * q_base)
        fl_l += 0.14 * q_base
        fl_r += 0.14 * q_base
    else:
        # Natural clean arm angle (up to 43 deg even with mild flare)
        uarm_deg = RNG.uniform(8.0, 26.0) + flare_m * RNG.uniform(8.0, 18.0) * q_base
        uarm_deg = np.clip(uarm_deg, 5.0, 44.0)
    uarm_max = np.clip(uarm_deg / 90.0, 0.0, 1.5)

    fwd_l = cfg["fwd0"] + cfg["nat_fwd"] * q_base + fwd_m * RNG.uniform(0.16, 0.34) * q_base
    fwd_r = cfg["fwd0"] + cfg["nat_fwd"] * q_base + fwd_m * RNG.uniform(0.16, 0.34) * q_base

    diag = cfg["yaw_sign"] * RNG.uniform(0.0, 0.04) * q_base
    sway = cfg["sway0"] + sway_m * RNG.choice([-1.0, 1.0]) * RNG.uniform(0.08, 0.22) * q_base + diag
    side_lean = cfg["side0"] + sway_m * RNG.choice([-1.0, 1.0]) * RNG.uniform(0.06, 0.18) * q_base
    lean_z = cfg["lean_z0"] - cfg["nat_lean_z"] * q_base - sway_m * RNG.uniform(0.10, 0.26) * q_base

    # Leg drive vs natural 2-6 deg knee jitter
    nat_knee_jit = RNG.uniform(-0.02, 0.03) * bump(u, 0.35, 0.2)
    knee = cfg["knee0"] - leg_m * RNG.uniform(0.07, 0.18) * (bump(u, 0.28, 0.14) + 0.5 * bump(u, 0.72, 0.14)) + nat_knee_jit
    hip_drop = cfg["hip0"] + leg_m * RNG.uniform(0.06, 0.18) * bump(u, 0.30, 0.16)

    # Stand ratio (1.0 standing, <0.65 sitting/squatting, 0.95 close-up)
    if notsit_m > 0.5:
        stand_ratio = np.full(n, RNG.uniform(0.18, 0.62), np.float32) + RNG.normal(0.0, 0.02, n)
    elif RNG.random() < 0.22:
        stand_ratio = np.full(n, 0.95, np.float32)  # close-up knees off frame
    else:
        stand_ratio = np.full(n, RNG.uniform(0.74, 1.12), np.float32) - leg_m * 0.12 * bump(u, 0.3, 0.2)

    # Stance ratio (<1.75 clean, >1.92 legs_apart, 1.0 close-up)
    if apart_m > 0.5:
        stance_ratio = np.full(n, RNG.uniform(1.94, 2.70), np.float32) + RNG.normal(0.0, 0.03, n)
    elif RNG.random() < 0.25:
        stance_ratio = np.full(n, 1.0, np.float32)  # close-up legs off frame
    else:
        stance_ratio = np.full(n, RNG.uniform(0.72, 1.72), np.float32) + RNG.normal(0.0, 0.02, n)

    arr = np.column_stack([
        elbow_l, elbow_r, shrug, fl_l, fl_r, fwd_l, fwd_r,
        sway, side_lean, lean_z, knee, hip_drop,
        uarm_max, np.clip(stand_ratio, 0.0, 1.4), np.clip(stance_ratio, 0.3, 3.0), elbow_diff,
    ])
    noise_sd = np.array([
        0.012, 0.012, 0.008, 0.012, 0.012, 0.015, 0.015,
        0.012, 0.010, 0.020, 0.012, 0.010,
        0.014, 0.015, 0.020, 0.012,
    ])
    arr += RNG.normal(0.0, noise_sd, (n, 16))
    return arr.astype(np.float32), dur, n


def generate():
    rows, labels = [], []
    archetypes = ["clean", "clean", "clean"] + MIST_CURL_V7 + ["combo", "combo", "fast_drop_combo", "mild"]

    for pi in range(1, PEOPLE + 1):
        p = f"c7_p{pi:03d}"
        barbell = (pi % 2 == 0)
        cfg = dict(
            barbell=barbell,
            open_deg=RNG.uniform(144, 174),
            shrug0=RNG.uniform(0.92, 1.05),
            flare0=RNG.uniform(0.10, 0.24),
            fwd0=RNG.uniform(-0.04, 0.06),
            nat_fwd=RNG.uniform(0.12, 0.30),
            sway0=RNG.uniform(0.50, 2.80),
            side0=RNG.uniform(-0.04, 0.04),
            lean_z0=RNG.uniform(-0.24, 0.06),
            nat_lean_z=RNG.uniform(0.03, 0.14),
            knee0=RNG.uniform(0.88, 0.98),
            hip0=RNG.uniform(0.50, 2.20),
            yaw_sign=RNG.choice([-1.0, 1.0]),
        )
        start_arch = (pi * 7) % len(archetypes)
        for si in range(SETS_PER_PERSON):
            sid = f"{p}_s{si:02d}"
            arch = "clean" if si < 2 else archetypes[(start_arch + si - 2) % len(archetypes)]
            base_m = {k: 0.0 for k in MIST_CURL_V7}

            if arch in MIST_CURL_V7:
                base_m[arch] = float(RNG.uniform(0.72, 0.98))
            elif arch == "fast_drop_combo":
                base_m["too_fast"] = float(RNG.uniform(0.80, 0.98))
                base_m["dropped_fast"] = float(RNG.uniform(0.80, 0.98))
            elif arch == "combo":
                a, b = RNG.choice(MIST_CURL_V7, size=2, replace=False)
                if {a, b} & {"alternate_arms", "not_curl_pose"} or {a, b} == {"too_fast", "too_slow"}:
                    b = "body_sway" if a != "body_sway" else "shrug"
                if {a, b} == {"elbow_away", "not_curl_pose"}:
                    b = "shrug"
                base_m[a] = float(RNG.uniform(0.70, 0.96))
                base_m[b] = float(RNG.uniform(0.70, 0.96))
            elif arch == "mild":
                k = RNG.choice(["shrug", "elbow_flare", "elbow_forward", "body_sway", "leg_drive"])
                base_m[k] = float(RNG.uniform(0.22, 0.42))

            n_reps = int(RNG.integers(6, 10))
            t_cur, f_idx, set_frames = 0.0, 0, []
            idle = np.array([
                cfg["open_deg"] / 180.0, cfg["open_deg"] / 180.0,
                cfg["shrug0"], cfg["flare0"], cfg["flare0"], cfg["fwd0"], cfg["fwd0"],
                cfg["sway0"], cfg["side0"], cfg["lean_z0"], cfg["knee0"], cfg["hip0"],
                0.20, 0.95, 1.0, 0.0,
            ], np.float32)

            for _ in range(int(0.35 * FPS)):
                set_frames.append((f_idx, t_cur, idle + RNG.normal(0.0, 0.008, 16)))
                f_idx += 1
                t_cur += 1.0 / FPS

            for ri in range(n_reps):
                rm = {k: float(np.clip(v * RNG.uniform(0.90, 1.08) if v > 0 else 0.0, 0.0, 1.0)) for k, v in base_m.items()}
                arr, dur, n = make_rep(cfg, rm)
                t0 = t_cur
                for k in range(n):
                    set_frames.append((f_idx, t_cur, arr[k]))
                    f_idx += 1
                    t_cur += 1.0 / FPS
                t1 = t_cur - 1.0 / FPS
                labels.append({"person": p, "set_id": sid, "rep": ri + 1, "start_s": round(t0, 3), "end_s": round(t1, 3), **rm})
                for _ in range(int(RNG.uniform(0.25, 0.55) * FPS)):
                    set_frames.append((f_idx, t_cur, idle + RNG.normal(0.0, 0.008, 16)))
                    f_idx += 1
                    t_cur += 1.0 / FPS

            for fi, ts, vals in set_frames:
                rows.append([p, sid, fi, round(ts, 3), FPS] + [round(float(x), 4) for x in vals])

    fr_df = pd.DataFrame(rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + SPATIAL_CH_CURL_V7)
    lb_df = pd.DataFrame(labels)
    fr_df.to_csv("synthetic_curl_sets_v7.csv", index=False)
    lb_df.to_csv("synthetic_curl_labels_v7.csv", index=False)
    print(f"Saved synthetic_curl_sets_v7.csv ({len(fr_df):,} frames) and synthetic_curl_labels_v7.csv ({len(lb_df):,} reps, {PEOPLE} people)")


if __name__ == "__main__":
    generate()
