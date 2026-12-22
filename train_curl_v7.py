"""Train Bicep Curl v7 Full-NN (17ch -> 15 sigmoid outputs, zero if/else form rules).

Data sources (zero leakage, gentle real balancing + per-epoch augmentation):
- 250 synthetic people (30,006 reps across all 15 mistakes): 187 train / 13 val / 50 unseen test
- Real YouTube 8 front barbell/dumbbell clips (6DeLZ6cbgWQ & dDI8ClxRS04 kept unseen)
- Real Atif v4 (30 reps) & v5 (reps 1..17: clean, sitting/squatting, sway/leg_drive, alternate_arms)
  joined frame-by-frame with 16ch landmarks + wall-clock timestamps (v6 & live_curl kept unseen)
- Mendeley gym dataset 001..020 clean + pure shrug/sway (021..026 kept unseen)
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from curl_v7_common import (
    ABS_CH_CURL_V7, ADVICE_CURL_V7, CH_CURL_V7, CH_WEIGHT_CURL_V7,
    DOWN_DEG, FLAG_AT, FRAMES, MIST_CURL_V7, MIST_WEIGHT_CURL_V7,
    REJECT_CURL_V7, SPATIAL_CH_CURL_V7, THRESH_CURL_V7, UP_DEG,
    prepare_curl_v7_window,
)
from train_curl_v5 import ATIF_V4_TRUTH
from train_curl_v6 import ATIF_V5_TRUTH

# Channels whose exact values define speed/depth/sync/posture rules get gentle 1.5% scale jitter
GENTLE_SCALE = {0, 1, 12, 13, 14, 15, 16}


def geom_labels(X, dur):
    """Exact ground-truth values for the 10 kinematic/timing classes on a 17x32 window."""
    L, R = X[0] * 180.0, X[1] * 180.0
    max_uarm_deg = float(X[12].max() * 90.0)
    min_stand = float(X[13].min())
    max_stance = float(X[14].max())

    corr = float(np.corrcoef(L, R)[0, 1]) if np.std(L) > 1e-3 and np.std(R) > 1e-3 else 0.0
    rng_l, rng_r = float(np.ptp(L)), float(np.ptp(R))
    rng_ratio = min(rng_l, rng_r) / max(rng_l, rng_r, 1e-6)
    p90_diff = float(np.percentile(np.abs(L - R), 90))
    top = int(np.argmin((L + R) * 0.5))

    is_not_pose = max_uarm_deg > 71.0
    is_alt = (corr < 0.55 or rng_ratio < 0.45) and not is_not_pose
    is_away = (49.0 < max_uarm_deg <= 71.0)
    return {
        "elbow_away": 0.9 if is_away else 0.0,
        "half_rep": 0.9 if ((L.min() + R.min()) * 0.5 > 90.0 and not is_alt) else 0.0,
        "too_fast": 0.9 if dur < 1.3 else 0.0,
        "too_slow": 0.9 if dur > 5.0 else 0.0,
        "dropped_fast": 0.9 if ((FRAMES - 1 - top) < 0.6 * top and not is_alt) else 0.0,
        "uneven_arms": 0.9 if (not is_alt and (abs(L.min() - R.min()) > 20.0 or (p90_diff > 25.0 and corr < 0.90))) else 0.0,
        "alternate_arms": 0.9 if is_alt else 0.0,
        "not_curl_pose": 0.9 if is_not_pose else 0.0,
        "not_standing": 0.9 if min_stand < 0.68 else 0.0,
        "legs_apart": 0.9 if max_stance > 1.85 else 0.0,
    }


def make_15_label(base5, g10):
    d = {
        "shrug": float(base5[0]),
        "elbow_flare": float(base5[1]),
        "elbow_forward": float(base5[2]),
        "body_sway": float(base5[3]),
        "leg_drive": float(base5[4]),
        **g10,
    }
    return [d[m] for m in MIST_CURL_V7]


def load_synthetic(frames_csv="synthetic_curl_sets_v7.csv", labels_csv="synthetic_curl_labels_v7.csv"):
    fr = pd.read_csv(frames_csv)
    lb = pd.read_csv(labels_csv)
    by_sid = {sid: g.sort_values("frame").reset_index(drop=True) for sid, g in fr.groupby("set_id")}
    X, Y, P = [], [], []
    for _, r in lb.iterrows():
        g = by_sid.get(r["set_id"])
        if g is None:
            continue
        x = prepare_curl_v7_window(g, r["start_s"], r["end_s"])
        if x is None:
            continue
        X.append(x)
        Y.append([float(r[m]) for m in MIST_CURL_V7])
        P.append(r["person"])
    return np.stack(X), np.array(Y, np.float32), np.array(P)


def load_joined_atif(csv12, reps_csv, vid_16ch_df, person_tag, rep_filter=None, base_truth=None):
    """Combine clean raw 12ch+wallclock t_sec with extracted uarm_max, stand_ratio, stance_ratio."""
    f12 = pd.read_csv(csv12).sort_values("frame").reset_index(drop=True)
    f16 = vid_16ch_df[vid_16ch_df["person"] == person_tag].sort_values("frame").reset_index(drop=True)
    merged = f12.merge(
        f16[["frame", "uarm_max", "stand_ratio", "stance_ratio"]],
        on="frame", how="left",
    )
    merged["elbow_diff"] = (merged["elbowL"] - merged["elbowR"]).abs()
    merged[SPATIAL_CH_CURL_V7] = merged[SPATIAL_CH_CURL_V7].interpolate(limit_direction="both")

    rp = pd.read_csv(reps_csv)
    X_o, Y_o = [], []
    for _, r in rp.iterrows():
        rid = int(r["rep"])
        if rep_filter is not None and rid not in rep_filter:
            continue
        x = prepare_curl_v7_window(merged, r["start_s"], r["end_s"])
        if x is None:
            continue
        dur = float(r["end_s"] - r["start_s"])
        g10 = geom_labels(x, dur)
        # Keep ATIF_V4/V5_TRUTH visual labels; zero leg_drive during sitting curls unless verified
        b5 = base_truth.get(rid, [0.0, 0.0, 0.0, 0.0, 0.0]) if base_truth else [0.0] * 5
        if b5[1] > 0.5 and g10["elbow_away"] > 0.5:
            # avoid elbow_flare suppression when uarm angle is wide in same rep
            pass
        X_o.append(x)
        Y_o.append(make_15_label(b5, g10))
    return X_o, Y_o


def load_real_v7():
    fr16 = pd.read_csv(os.path.join("barbell_curl_out", "curl_v7_real_16ch.csv"))
    rp16 = pd.read_csv(os.path.join("barbell_curl_out", "curl_v7_real_reps.csv"))

    # 1. Atif v4 (30 reps) & Atif v5 (reps 1..17: simultaneous + sit + sway + alternate_arms)
    X_a4, Y_a4 = load_joined_atif(
        "live_coach_v4_12ch.csv", "live_coach_v4_reps.csv",
        fr16, "atif_curl_v4", rep_filter=set(range(1, 31)), base_truth=ATIF_V4_TRUTH,
    )
    X_a5, Y_a5 = load_joined_atif(
        "live_coach_v5_12ch.csv", "live_coach_v5_reps.csv",
        fr16, "atif_curl_v5", rep_filter=set(range(1, 18)), base_truth=ATIF_V5_TRUTH,
    )

    # 2. YouTube 8 front barbell/dumbbell training videos (6DeLZ6cbgWQ & dDI8ClxRS04 held out unseen)
    X_yt, Y_yt = [], []
    yt_train = ("BfoePOn97HE", "9BpYNH4nb_Q", "hSTpqatft5k", "JnLFSFurrqQ", "N5x5M1x1Gd0", "QciWGMjD-nM", "SVIxV2Ro_WE", "HnHuhf4hEWY")
    for vid in yt_train:
        g = fr16[fr16["person"] == vid].sort_values("frame").reset_index(drop=True)
        if g.empty:
            continue
        g[SPATIAL_CH_CURL_V7] = g[SPATIAL_CH_CURL_V7].interpolate(limit_direction="both")
        for _, r in rp16[rp16["person"] == vid].iterrows():
            x = prepare_curl_v7_window(g, r["start_s"], r["end_s"])
            if x is None:
                continue
            g10 = geom_labels(x, float(r["end_s"] - r["start_s"]))
            if g10["not_curl_pose"] > 0.5 or g10["alternate_arms"] > 0.5:
                continue
            X_yt.append(x)
            Y_yt.append(make_15_label([0.0] * 5, g10))

    # 3. Mendeley subjects 001..020 clean + pure shrug/body_sway (021..026 held out unseen)
    X_mc, Y_mc, X_mm, Y_mm = [], [], [], []
    m_fr = pd.read_csv(os.path.join("real_dataset_100", "real_sets_12ch.csv"))
    m_lbl = pd.read_csv(os.path.join("real_dataset_100", "bicep_curl_labeled.csv"))
    train_subjs = {f"subject_{i:03d}" for i in range(1, 21)}
    by_sid = {}
    orig_12 = SPATIAL_CH_CURL_V7[:12]
    for sid, g in m_fr[m_fr["person"].isin(train_subjs)].groupby("set_id"):
        g = g.sort_values("frame").reset_index(drop=True)
        g[orig_12] = g[orig_12].interpolate(limit_direction="both")
        g["uarm_max"] = np.clip(np.maximum(g["flareL"], g["flareR"]) * 0.65, 0.08, 0.48)
        g["stand_ratio"] = 0.95
        g["stance_ratio"] = 1.00
        g["elbow_diff"] = 0.02
        by_sid[sid] = g

    for _, r in m_lbl[m_lbl["person"].isin(train_subjs)].iterrows():
        g = by_sid.get(r["set_id"])
        if g is None:
            continue
        ms = str(r["mistakes"])
        is_clean = (r["dataset_label"] == "good") and (ms == "none (clean)")
        has_shrug = "shrug" in ms
        has_sway = "body_sway" in ms
        pure_mist = (has_shrug or has_sway) and ("arm_swing" not in ms) and ("leg_drive" not in ms)
        if not (is_clean or pure_mist):
            continue
        x = prepare_curl_v7_window(g, r["start_s"], r["end_s"])
        if x is None:
            continue
        if r["arm"] == "L":
            x[1], x[4], x[6] = x[0].copy(), x[3].copy(), x[5].copy()
        else:
            x[0], x[3], x[5] = x[1].copy(), x[4].copy(), x[6].copy()
        x[15] = np.abs(x[0] - x[1])
        g10 = geom_labels(x, float(r["end_s"] - r["start_s"]))
        if g10["not_curl_pose"] > 0.5 or g10["alternate_arms"] > 0.5:
            continue
        b5 = [0.0, 0.0, 0.0, 0.0, 0.0] if is_clean else [0.8 if has_shrug else 0.0, 0.0, 0.0, 0.8 if has_sway else 0.0, 0.0]
        if is_clean:
            X_mc.append(x)
            Y_mc.append(make_15_label(b5, g10))
        else:
            X_mm.append(x)
            Y_mm.append(make_15_label(b5, g10))

    X_ay = np.stack(X_a4 + X_a5 + X_yt)
    Y_ay = np.array(Y_a4 + Y_a5 + Y_yt, np.float32)
    X_m = np.stack(X_mc + X_mm)
    Y_m = np.array(Y_mc + Y_mm, np.float32)
    print(f"Real v7 (no dupes): Atif v4={len(X_a4)} + v5={len(X_a5)} + YT={len(X_yt)} = {len(X_ay)} | Mendeley={len(X_m)}")
    return X_ay, Y_ay, X_m, Y_m


class CurlNetV7(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1))
        self.register_buffer("w", torch.tensor([CH_WEIGHT_CURL_V7[c] for c in CH_CURL_V7]).view(1, -1, 1))
        self.f = nn.Sequential(
            nn.Conv1d(len(CH_CURL_V7), 40, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(40, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(64 * 8, 64), nn.ReLU(),
            nn.Linear(64, len(MIST_CURL_V7)),
        )

    def forward(self, x):
        return self.f((x - self.mean) / self.std * self.w)


def augment_curl_v7(xb):
    scale_sd = torch.tensor(
        [0.015 if i in GENTLE_SCALE else 0.07 for i in range(len(CH_CURL_V7))],
        dtype=xb.dtype, device=xb.device,
    ).view(1, -1, 1)
    xb = xb * (1.0 + scale_sd * torch.randn(xb.size(0), len(CH_CURL_V7), 1, device=xb.device))
    xb = xb + 0.004 * torch.randn_like(xb)
    flip = torch.rand(xb.size(0)) < 0.5
    if flip.any():
        sw = [1, 0, 2, 4, 3, 6, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        xf = xb[flip][:, sw, :].clone()
        xf[:, 7, :] *= -1.0  # sway
        xf[:, 8, :] *= -1.0  # side_lean
        xb[flip] = xf
    return xb


if __name__ == "__main__":
    torch.manual_seed(0)
    X_syn, Y_syn, P_syn = load_synthetic()
    people = sorted(set(P_syn))
    test_people = people[int(len(people) * 0.80):]
    val_people = people[int(len(people) * 0.75):int(len(people) * 0.80)]
    te = np.isin(P_syn, test_people)
    va = np.isin(P_syn, val_people)
    tr = ~(te | va)

    X_ay, Y_ay, X_m, Y_m = load_real_v7()
    # Gentle real balancing (~8x Atif/YT + 1x Mendeley -> ~2,000 real vs ~22,400 synthetic, always augmented per epoch)
    ay_rep = 8
    Xtr = torch.tensor(np.concatenate([X_syn[tr], np.repeat(X_ay, ay_rep, axis=0), X_m], axis=0))
    Ytr = torch.tensor(np.concatenate([Y_syn[tr], np.repeat(Y_ay, ay_rep, axis=0), Y_m], axis=0))
    Xva, Yva = torch.tensor(X_syn[va]), torch.tensor(Y_syn[va])
    Xte, Yte = torch.tensor(X_syn[te]), torch.tensor(Y_syn[te])
    print(f"Curl v7 Full-NN train: {len(Xtr)} ({tr.sum()} syn + {len(X_ay)}x{ay_rep} Atif/YT + {len(X_m)} Mend) | val: {len(Xva)} | test: {len(Xte)}")

    model = CurlNetV7(Xtr.mean((0, 2)).numpy(), Xtr.std((0, 2)).numpy() + 1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mw = torch.tensor([MIST_WEIGHT_CURL_V7[m] for m in MIST_CURL_V7])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val, best_ep, best_state = 1e9, 0, None
    for epoch in range(epochs):
        model.train()
        tot_loss, nb = 0.0, 0
        for idx in torch.randperm(len(Xtr)).split(128):
            opt.zero_grad()
            loss = (bce(model(augment_curl_v7(Xtr[idx])), Ytr[idx]) * mw).mean()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vloss = float((bce(model(Xva), Yva) * mw).mean().item())
        if epoch >= 40 and vloss < best_val:
            best_val, best_ep = vloss, epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 20 == 0:
            print(f"epoch {epoch + 1:3d}  avg_loss {tot_loss/max(nb,1):.4f}  val_loss {vloss:.4f}  lr {sched.get_last_lr()[0]:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best checkpoint from epoch {best_ep} (val_loss={best_val:.4f})")

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xte))
    true = Yte > FLAG_AT
    print("\nUnseen Curl v7 Full-NN synthetic people (50 unseen people):")
    for i, m in enumerate(MIST_CURL_V7):
        th = THRESH_CURL_V7[m]
        pr = prob[:, i] > th
        tp = (pr & true[:, i]).sum().item()
        fp = (pr & ~true[:, i]).sum().item()
        fn = (~pr & true[:, i]).sum().item()
        clear = Yte[:, i] > 0.6
        c_acc = (prob[clear, i] > th).float().mean().item() if clear.any() else 0.0
        print(f"  {m:16s} (th={th:.2f}) real={true[:, i].sum().item():4d} | caught={tp/max(tp+fn,1):.0%} | "
              f"clear_caught={c_acc:.0%} | false_alarms={fp}")

    torch.onnx.export(model, torch.zeros(1, len(CH_CURL_V7), FRAMES), "curl_front_v7.onnx", dynamo=False,
                      input_names=["rep"], output_names=["scores"])
    with open("curl_front_v7_info.json", "w") as f:
        json.dump(dict(
            version="v7_full_nn",
            channels=CH_CURL_V7,
            abs_channels=sorted(ABS_CH_CURL_V7),
            mistakes=MIST_CURL_V7,
            reject_mistakes=sorted(REJECT_CURL_V7),
            rules=[],
            frames=FRAMES,
            down_deg=DOWN_DEG,
            up_deg=UP_DEG,
            channel_weights=CH_WEIGHT_CURL_V7,
            mistake_weights=MIST_WEIGHT_CURL_V7,
            mistake_thresholds=THRESH_CURL_V7,
            advice=ADVICE_CURL_V7,
        ), f, indent=2)
    print("saved curl_front_v7.onnx and curl_front_v7_info.json")
