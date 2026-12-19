"""v5 Training script: 2,000 v5 synthetic sets + Atif's real video + YouTube barbell clips + clean Mendeley gym reps.

Strictly held-out UNSEEN evaluation (never seen in training):
- 40 unseen v5 synthetic people
- Atif's earlier live_curl.mp4 (17 real reps)
- 2 unseen YouTube people (6DeLZ6cbgWQ, dDI8ClxRS04)
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from train_curl_v3 import (
    CH, MIST, FRAMES, FLAG_AT, RULES, DOWN_DEG, UP_DEG,
    HALF_REP_ABOVE, TOO_FAST_S, TOO_SLOW_S, CH_WEIGHT, MIST_WEIGHT, ADVICE,
    load, Net, augment,
)

ADVICE_V5 = {
    **ADVICE,
    "not_curl_pose": "Keep your elbows down by your sides — don't lift arms out to flex.",
    "legs_apart": "Keep your feet shoulder-width apart — don't stand too wide.",
    "elbow_away": "Keep your elbows close to your body — don't flare out.",
}

# Visually verified ground truth [shrug, elbow_flare, elbow_forward, body_sway, leg_drive]
# for all 30 reps in live_coach_v4_12ch.csv
ATIF_V4_TRUTH = {
    1: [0.0, 0.0, 0.0, 0.0, 0.0],
    2: [0.0, 0.0, 0.0, 0.0, 0.0],
    3: [0.0, 0.0, 0.0, 0.0, 0.0],
    4: [0.0, 0.0, 0.0, 0.0, 0.0],
    5: [0.0, 0.0, 0.0, 0.0, 0.0],
    6: [0.0, 0.0, 0.0, 0.0, 0.0],
    7: [0.0, 0.9, 0.0, 0.0, 0.0],
    8: [0.0, 0.9, 0.0, 0.0, 0.0],
    9: [0.0, 0.9, 0.0, 0.0, 0.0],
    10: [0.0, 0.3, 0.0, 0.0, 0.0],
    11: [0.0, 0.0, 0.0, 0.0, 0.0],
    12: [0.0, 0.0, 0.0, 0.0, 0.0],
    13: [0.0, 0.0, 0.0, 0.0, 0.0],
    14: [0.0, 0.0, 0.0, 0.0, 0.0],
    15: [0.0, 0.0, 0.0, 0.0, 0.0],
    16: [0.0, 0.0, 0.0, 0.0, 0.0],
    17: [0.0, 0.0, 0.0, 0.0, 0.0],
    18: [0.0, 0.0, 0.0, 0.85, 0.0],
    19: [0.0, 0.0, 0.0, 0.8, 0.0],
    20: [0.0, 0.0, 0.0, 0.0, 0.0],
    21: [0.0, 0.85, 0.0, 0.3, 0.3],
    22: [0.0, 0.0, 0.0, 0.0, 0.2],
    23: [0.0, 0.0, 0.7, 0.0, 0.2],
    24: [0.0, 0.0, 0.0, 0.0, 0.0],
    25: [0.0, 0.0, 0.0, 0.0, 0.0],
    26: [0.0, 0.0, 0.0, 0.0, 0.0],
    27: [0.0, 0.0, 0.0, 0.0, 0.85],
    28: [0.0, 0.0, 0.0, 0.0, 0.85],
    29: [0.0, 0.0, 0.0, 0.0, 0.85],
    30: [0.0, 0.7, 0.0, 0.0, 0.85],
}


def cut_window(df, t0, t1):
    sl = df[(df["t_sec"] >= t0) & (df["t_sec"] <= t1)]
    if len(sl) < 6:
        return None
    t = sl["t_sec"].values
    tt = np.linspace(t[0], t[-1], FRAMES)
    X = np.stack([np.interp(tt, t, sl[c].values) for c in CH]).astype(np.float32)
    for k, c in enumerate(CH):
        if not c.startswith("elbow"):
            X[k] -= X[k, 0]
    return X


def load_real_training():
    X_real, Y_real = [], []

    # 1. Atif's visually verified v4 live recording (30 reps)
    fr = pd.read_csv("live_coach_v4_12ch.csv").sort_values("frame").reset_index(drop=True)
    fr[CH] = fr[CH].interpolate(limit_direction="both")
    rp = pd.read_csv("live_coach_v4_reps.csv")
    n_atif = 0
    for _, r in rp.iterrows():
        x = cut_window(fr, r["start_s"], r["end_s"])
        if x is not None:
            X_real.append(x)
            Y_real.append(ATIF_V4_TRUTH[int(r["rep"])])
            n_atif += 1

    # 2. YouTube standing barbell demos (5 clips; 6DeLZ6cbgWQ & dDI8ClxRS04 held out)
    yt_fr = pd.read_csv("barbell_curl_out/yt_barbell_12ch.csv")
    yt_rp = pd.read_csv("barbell_curl_out/yt_barbell_reps.csv")
    clean_yt = ("BfoePOn97HE", "9BpYNH4nb_Q", "hSTpqatft5k", "JnLFSFurrqQ", "N5x5M1x1Gd0")
    n_yt = 0
    for vid in clean_yt:
        g = yt_fr[yt_fr["person"] == vid].sort_values("frame").reset_index(drop=True)
        if g.empty:
            continue
        g[CH] = g[CH].interpolate(limit_direction="both")
        sub_r = yt_rp[yt_rp["video"].str.startswith(vid)]
        for _, r in sub_r.iterrows():
            if r["dur_s"] > 4.8:
                continue
            x = cut_window(g, r["start_s"], r["end_s"])
            if x is not None:
                X_real.append(x)
                Y_real.append([0.0, 0.0, 0.0, 0.0, 0.0])
                n_yt += 1

    # 3. Clean Mendeley real gym reps (subjects 001..020 only, active arm mirrored to both arms)
    m_fr = pd.read_csv("real_dataset_100/real_sets_12ch.csv")
    m_lbl = pd.read_csv("real_dataset_100/bicep_curl_labeled.csv")
    train_subjs = {f"subject_{i:03d}" for i in range(1, 21)}
    clean_m = m_lbl[
        (m_lbl["person"].isin(train_subjs)) &
        (m_lbl["dataset_label"] == "good") &
        (m_lbl["mistakes"] == "none (clean)")
    ]
    by_sid = {}
    for sid, g in m_fr[m_fr["person"].isin(train_subjs)].groupby("set_id"):
        g = g.sort_values("frame").reset_index(drop=True)
        g[CH] = g[CH].interpolate(limit_direction="both")
        by_sid[sid] = g

    n_mend = 0
    for _, r in clean_m.iterrows():
        g = by_sid.get(r["set_id"])
        if g is None:
            continue
        x = cut_window(g, r["start_s"], r["end_s"])
        if x is None:
            continue
        # Mirror active arm onto both L & R so alternating reps look like clean both-arms curls
        if r["arm"] == "L":
            x[1], x[4], x[6] = x[0].copy(), x[3].copy(), x[5].copy()
        else:
            x[0], x[3], x[5] = x[1].copy(), x[4].copy(), x[6].copy()
        X_real.append(x)
        Y_real.append([0.0, 0.0, 0.0, 0.0, 0.0])
        n_mend += 1

    print(f"Real training reps -> Atif: {n_atif}, YouTube: {n_yt}, Clean Mendeley (mirrored): {n_mend} | Total: {len(X_real)}")
    return np.stack(X_real), np.array(Y_real, np.float32), n_atif, n_yt, n_mend


if __name__ == "__main__":
    torch.manual_seed(0)
    X_syn, Y_syn, P_syn, D_syn, _ = load("synthetic_sets_v5.csv", "synthetic_set_labels_v5.csv")
    people = sorted(set(P_syn))
    test_people = people[int(len(people) * 0.8):]
    te = np.isin(P_syn, test_people)

    X_real, Y_real, n_atif, n_yt, n_mend = load_real_training()
    # Balance weights: repeat Atif/YT 25x (explicitly has mistake examples) and Mendeley clean 4x
    n_ay = n_atif + n_yt
    X_ay = np.repeat(X_real[:n_ay], 25, axis=0)
    Y_ay = np.repeat(Y_real[:n_ay], 25, axis=0)
    X_mc = np.repeat(X_real[n_ay:], 4, axis=0)
    Y_mc = np.repeat(Y_real[n_ay:], 4, axis=0)

    Xtr = torch.tensor(np.concatenate([X_syn[~te], X_ay, X_mc], axis=0))
    Ytr = torch.tensor(np.concatenate([Y_syn[~te], Y_ay, Y_mc], axis=0))
    Xte, Yte = torch.tensor(X_syn[te]), torch.tensor(Y_syn[te])
    print(f"v5 train total: {len(Xtr)} ({len(X_syn[~te])} syn + {len(X_ay)} Atif/YT-os + {len(X_mc)} Mend-os) | unseen syn test: {len(Xte)}")

    model = Net(Xtr.mean((0, 2)).numpy(), Xtr.std((0, 2)).numpy() + 1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    mw = torch.tensor([MIST_WEIGHT[m] for m in MIST])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    for epoch in range(75):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            loss = (bce(model(augment(Xtr[idx])), Ytr[idx]) * mw).mean()
            loss.backward()
            opt.step()
        if (epoch + 1) % 25 == 0:
            print(f"epoch {epoch + 1:3d}  loss {loss.item():.4f}")

    model.eval()
    per_mist_thresh = {"shrug": 0.50, "elbow_flare": 0.50, "elbow_forward": 0.58, "body_sway": 0.50, "leg_drive": 0.62}
    with torch.no_grad():
        prob = torch.sigmoid(model(Xte))
    true = Yte > FLAG_AT
    print("\nUnseen v5 synthetic people (40 unseen people):")
    for i, m in enumerate(MIST):
        th = per_mist_thresh[m]
        pr = prob[:, i] > th
        tp = (pr & true[:, i]).sum().item()
        fp = (pr & ~true[:, i]).sum().item()
        fn = (~pr & true[:, i]).sum().item()
        clear = Yte[:, i] > 0.6
        c_acc = (prob[clear, i] > th).float().mean().item() if clear.any() else 0.0
        print(f"  {m:14s} (th={th:.2f}) real={true[:, i].sum().item():4d} | caught={tp / max(tp + fn, 1):.0%} | "
              f"clear_caught={c_acc:.0%} | false_alarms={fp}")

    torch.onnx.export(model, torch.zeros(1, 12, FRAMES), "curl_front_v5.onnx", dynamo=False,
                      input_names=["rep"], output_names=["scores"])
    with open("curl_front_v5_info.json", "w") as f:
        json.dump(dict(
            channels=CH, mistakes=MIST, rules=RULES, frames=FRAMES,
            down_deg=DOWN_DEG, up_deg=UP_DEG, half_rep_above=HALF_REP_ABOVE,
            too_fast_s=TOO_FAST_S, too_slow_s=TOO_SLOW_S,
            channel_weights=CH_WEIGHT, mistake_weights=MIST_WEIGHT,
            flag_at_probability=0.5, mistake_thresholds=per_mist_thresh,
            advice=ADVICE_V5,
        ), f, indent=2)
    print("saved curl_front_v5.onnx and curl_front_v5_info.json")
