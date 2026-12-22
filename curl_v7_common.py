"""Shared Bicep Curl v7 Full-NN features (17 channels, 15 NN mistake outputs — zero if/else form rules)."""
import numpy as np
import pandas as pd

CH_CURL_V7 = [
    "elbowL", "elbowR", "shrug", "flareL", "flareR", "fwdL", "fwdR",
    "sway", "side_lean", "lean_z", "knee", "hip_drop",
    "uarm_max", "stand_ratio", "stance_ratio", "elbow_diff", "dur_norm",
]
SPATIAL_CH_CURL_V7 = CH_CURL_V7[:-1]  # 16 per-frame spatial channels

# Absolute angle/pose/diff/duration channels stay un-zeroed; drift channels zeroed at rep start
ABS_CH_CURL_V7 = {
    "elbowL", "elbowR", "uarm_max", "stand_ratio", "stance_ratio", "elbow_diff", "dur_norm",
}

MIST_CURL_V7 = [
    "shrug",
    "elbow_flare",
    "elbow_forward",
    "body_sway",
    "leg_drive",
    "elbow_away",
    "half_rep",
    "too_fast",
    "too_slow",
    "dropped_fast",
    "uneven_arms",
    "alternate_arms",
    "not_curl_pose",
    "not_standing",
    "legs_apart",
]

# Rejected poses/reps (do not add to simultaneous valid rep count)
REJECT_CURL_V7 = {"alternate_arms", "not_curl_pose"}

FRAMES = 32
DOWN_DEG = 140.0
UP_DEG = 118.0
FLAG_AT = 0.35

# Explicit weightage: upper-arm/elbows high (0.9-1.0); lower-body legs low (0.30-0.55)
CH_WEIGHT_CURL_V7 = dict(
    elbowL=1.0, elbowR=1.0, shrug=0.9, flareL=0.9, flareR=0.9,
    fwdL=0.6, fwdR=0.6, sway=0.7, side_lean=0.7, lean_z=0.5,
    knee=0.3, hip_drop=0.3,
    uarm_max=1.0, stand_ratio=0.75, stance_ratio=0.55, elbow_diff=1.0, dur_norm=1.0,
)

MIST_WEIGHT_CURL_V7 = dict(
    shrug=1.0,
    elbow_flare=1.0,
    elbow_forward=0.7,
    body_sway=0.8,
    leg_drive=0.4,
    elbow_away=0.9,
    half_rep=1.0,
    too_fast=0.95,
    too_slow=0.85,
    dropped_fast=0.85,
    uneven_arms=0.9,
    alternate_arms=1.0,
    not_curl_pose=1.0,
    not_standing=0.85,
    legs_apart=0.60,
)

THRESH_CURL_V7 = {m: 0.50 for m in MIST_CURL_V7}
THRESH_CURL_V7["elbow_forward"] = 0.56
THRESH_CURL_V7["leg_drive"] = 0.60

ADVICE_CURL_V7 = {
    "not_standing": "Stand up! Do bicep curls while standing, not sitting.",
    "half_rep": "Curl higher — bring the weights all the way up.",
    "too_fast": "Do it slower — control the lift.",
    "too_slow": "Keep a steady pace — a bit too slow.",
    "dropped_fast": "Lower the weight slowly — don't drop it.",
    "uneven_arms": "Lift both arms evenly at the same time.",
    "shrug": "Relax your shoulders — don't shrug up.",
    "elbow_flare": "Keep your elbows close to your body — don't flare out.",
    "elbow_forward": "Keep your elbows pinned to your sides — don't swing forward.",
    "body_sway": "Keep your body still — don't lean or swing.",
    "leg_drive": "Keep your knees still — don't bounce with your legs.",
    "not_curl_pose": "Keep your elbows down by your sides — don't lift arms out to flex.",
    "legs_apart": "Keep your feet shoulder-width apart — don't stand too wide.",
    "elbow_away": "Keep your elbows close to your body — don't flare out.",
    "alternate_arms": "Move both arms together at the same time — don't curl one by one.",
}

# MediaPipe 33-landmark indices
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HP, R_HP = 23, 24
L_KN, R_KN = 25, 26
L_AN, R_AN = 27, 28
REQ_VIS = (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HP, R_HP)


def _vec(lm):
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def angle_3d(a, b, c):
    v1, v2 = a - b, c - b
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def extract_16_curl_channels(res, img_w, img_h, z_sign=1.0):
    """Extract 16 spatial curl channels (v6 12ch + uarm_max, stand_ratio, stance_ratio, elbow_diff)."""
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return None
    img, w = res.pose_landmarks[0], res.pose_world_landmarks[0]
    if any(img[i].visibility < 0.45 for i in REQ_VIS):
        return None

    sh_mid_w = (_vec(w[L_SH]) + _vec(w[R_SH])) * 0.5
    hp_mid_w = (_vec(w[L_HP]) + _vec(w[R_HP])) * 0.5
    torso_w = float(np.linalg.norm(sh_mid_w - hp_mid_w))

    sh_mid_px = np.array([(img[L_SH].x + img[R_SH].x) * 0.5 * img_w,
                          (img[L_SH].y + img[R_SH].y) * 0.5 * img_h], dtype=np.float32)
    hp_mid_px = np.array([(img[L_HP].x + img[R_HP].x) * 0.5 * img_w,
                          (img[L_HP].y + img[R_HP].y) * 0.5 * img_h], dtype=np.float32)
    torso_px = float(np.linalg.norm(sh_mid_px - hp_mid_px))
    if torso_w < 1e-4 or torso_px < 10.0:
        return None

    elbow_l = angle_3d(_vec(w[L_SH]), _vec(w[L_EL]), _vec(w[L_WR])) / 180.0
    elbow_r = angle_3d(_vec(w[R_SH]), _vec(w[R_EL]), _vec(w[R_WR])) / 180.0
    if np.isnan(elbow_l) or np.isnan(elbow_r):
        return None

    shrug = float((hp_mid_w[1] - sh_mid_w[1]) / torso_w)
    flare_l = float(abs(w[L_EL].x - w[L_HP].x) / torso_w)
    flare_r = float(abs(w[R_EL].x - w[R_HP].x) / torso_w)
    fwd_l = float(z_sign * (w[L_SH].z - w[L_EL].z) / torso_w)
    fwd_r = float(z_sign * (w[R_SH].z - w[R_EL].z) / torso_w)
    sway = float(hp_mid_px[0] / torso_px)
    side_lean = float((sh_mid_w[0] - hp_mid_w[0]) / torso_w)
    lean_z = float(z_sign * (sh_mid_w[2] - hp_mid_w[2]) / torso_w)

    knees_vis = (
        img[L_KN].visibility > 0.4 and img[R_KN].visibility > 0.4
        and img[L_AN].visibility > 0.4 and img[R_AN].visibility > 0.4
    )
    if knees_vis:
        knee_l = angle_3d(_vec(w[L_HP]), _vec(w[L_KN]), _vec(w[L_AN]))
        knee_r = angle_3d(_vec(w[R_HP]), _vec(w[R_KN]), _vec(w[R_AN]))
        knee = float(((knee_l + knee_r) * 0.5) / 180.0)
    else:
        knee = 172.0 / 180.0

    hip_drop = float(hp_mid_px[1] / torso_px)

    # Frontal upper-arm elevation angle / 90deg (catches elbow_away & not_curl_pose without Z drift)
    fl_l = float(np.degrees(np.arctan2(abs(w[L_EL].x - w[L_SH].x), max(1e-4, w[L_EL].y - w[L_SH].y))))
    fl_r = float(np.degrees(np.arctan2(abs(w[R_EL].x - w[R_SH].x), max(1e-4, w[R_EL].y - w[R_SH].y))))
    uarm_max = float(np.clip(max(fl_l, fl_r) / 90.0, 0.0, 1.5))

    # Standing vs sitting/squatting ratio (only when knees inside frame; safe close-up default 0.95)
    knees_in = (
        img[L_KN].visibility >= 0.6 and img[R_KN].visibility >= 0.6
        and img[L_KN].y <= 0.985 and img[R_KN].y <= 0.985
    )
    if knees_in:
        kn_mid_w = (_vec(w[L_KN]) + _vec(w[R_KN])) * 0.5
        stand_ratio = float(np.clip((kn_mid_w[1] - hp_mid_w[1]) / torso_w, 0.0, 1.4))
    else:
        stand_ratio = 0.95

    # Stance width ratio (ankles/knees vs shoulders; safe close-up default 1.0)
    sh_w = abs(w[L_SH].x - w[R_SH].x) + 1e-6
    ankles_in = (
        img[L_AN].visibility >= 0.6 and img[R_AN].visibility >= 0.6
        and img[L_AN].y <= 0.99 and img[R_AN].y <= 0.99
    )
    if ankles_in:
        stance_ratio = float(np.clip(abs(w[L_AN].x - w[R_AN].x) / sh_w, 0.3, 3.0))
    elif knees_in:
        stance_ratio = float(np.clip((abs(w[L_KN].x - w[R_KN].x) / sh_w) * 1.19, 0.3, 3.0))
    else:
        stance_ratio = 1.0

    elbow_diff = float(abs(elbow_l - elbow_r))

    return np.array([
        elbow_l, elbow_r, shrug, flare_l, flare_r, fwd_l, fwd_r,
        sway, side_lean, lean_z, knee, hip_drop,
        uarm_max, stand_ratio, stance_ratio, elbow_diff,
    ], dtype=np.float32)


def prepare_curl_v7_window(df, t0, t1):
    """Interpolate, resample to 32 frames, normalize drift channels, and append linear dur_norm ramp."""
    sl = df[(df["t_sec"] >= t0) & (df["t_sec"] <= t1)]
    if len(sl) < 6:
        return None
    t = sl["t_sec"].values
    dur = max(0.05, float(t[-1] - t[0]))
    tt = np.linspace(t[0], t[-1], FRAMES)
    spatial = np.stack([np.interp(tt, t, sl[c].values) for c in SPATIAL_CH_CURL_V7]).astype(np.float32)
    for k, c in enumerate(SPATIAL_CH_CURL_V7):
        if c not in ABS_CH_CURL_V7:
            spatial[k] -= spatial[k, 0]
    dur_ramp = np.linspace(0.0, float(np.clip(dur / 6.0, 0.0, 1.8)), FRAMES, dtype=np.float32)[None, :]
    return np.concatenate([spatial, dur_ramp], axis=0)


def detect_curl_reps(df, down_deg=DOWN_DEG, up_deg=UP_DEG):
    """Detect curl rep start/end intervals from 16ch frame DataFrame (supports simultaneous & alt curls)."""
    d = df.copy()
    d[SPATIAL_CH_CURL_V7] = d[SPATIAL_CH_CURL_V7].interpolate(limit_direction="both")
    ang = pd.Series(((d["elbowL"].values + d["elbowR"].values) * 0.5) * 180.0).rolling(3, min_periods=1, center=True).mean().values
    ts = d["t_sec"].values
    reps, state, last_down, start = [], "down", 0, 0
    for i, a in enumerate(ang):
        if state == "down":
            if a > down_deg:
                last_down = i
            elif a < up_deg:
                state, start = "up", last_down
        elif a > down_deg:
            dur = float(ts[i] - ts[start])
            if 0.45 <= dur <= 10.0 and (i - start) >= 8:
                reps.append((start, i, float(ts[start]), float(ts[i]), dur))
            state, last_down = "down", i
    return reps
