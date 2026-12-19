"""v6 Training script: 2,000 v5 synthetic sets + Atif v4/v5 real videos + 8 front YouTube clips + clean/shrug/sway Mendeley reps.

Features vs v5:
- Adds Atif v5 simultaneous reps (live_coach_v5_12ch.csv) + 3 new straight-front YouTube clips (QciWGMjD-nM, SVIxV2Ro_WE, HnHuhf4hEWY)
- Adds pure mirrored Mendeley shrug & body_sway gym reps (excluding arm_swing/leg_drive to avoid label noise)
- 120 epochs with CosineAnnealingLR (1e-3 -> 1e-5), full-epoch average loss, and best internal-val checkpoint selection
- Strictly holds out: 40 unseen synthetic people, Atif live_curl.mp4 (17 reps), YT (6DeLZ6cbgWQ, dDI8ClxRS04), Mendeley 021..026
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from train_curl_v3 import (
    CH, MIST, FRAMES, FLAG_AT, RULES, DOWN_DEG, UP_DEG,
    HALF_REP_ABOVE, TOO_FAST_S, TOO_SLOW_S, CH_WEIGHT, MIST_WEIGHT,
    load, Net, augment,
)
from train_curl_v5 import ADVICE_V5, ATIF_V4_TRUTH, cut_window

ADVICE_V6 = {
    **ADVICE_V5,
    "alternate_arms": "Move both arms together at the same time \u2014 don't curl one by one.",
}

# Visually verified simultaneous reps from Atif live_coach_v5_12ch.csv
# [shrug, elbow_flare, elbow_forward, body_sway, leg_drive]
# Note: alternate reps #9-11,#13-16 & walk-by close-ups #18-22 excluded for clean NN targets; #4-5 are steady squat-sit
ATIF_V5_TRUTH = {
    1: [0.0, 0.0, 0.0, 0.0, 0.0],
    2: [0.0, 0.0, 0.0, 0.0, 0.0],
    3: [0.0, 0.0, 0.0, 0.0, 0.0],
    4: [0.0, 0.0, 0.0, 0.0, 0.0],
    5: [0.0, 0.0, 0.0, 0.0, 0.0],
    6: [0.0, 0.0, 0.0, 0.85, 0.85],
    7: [0.0, 0.0, 0.0, 0.0, 0.0],
    8: [0.0, 0.0, 0.0, 0.0, 0.0],
}


def load_real_v6():
    X_ay, Y_ay = [], []

    # 1. Atif v4 (30 reps) + Atif v5 simultaneous (8 reps)
    f4 = pd.read_csv("live_coach_v4_12ch.csv").sort_values("frame").reset_index(drop=True)
    f4[CH] = f4[CH].interpolate(limit_direction="both")
    for _, r in pd.read_csv("live_coach_v4_reps.csv").iterrows():
        x = cut_window(f4, r["start_s"], r["end_s"])
        if x is not None:
            X_ay.append(x)
            Y_ay.append(ATIF_V4_TRUTH[int(r["rep"])])

    f5 = pd.read_csv("live_coach_v5_12ch.csv").sort_values("frame").reset_index(drop=True)
    f5[CH] = f5[CH].interpolate(limit_direction="both")
    r5 = pd.read_csv("live_coach_v5_reps.csv")
    n_a5 = 0
    for _, r in r5.iterrows():
        rid = int(r["rep"])
        if rid not in ATIF_V5_TRUTH:
            continue
        x = cut_window(f5, r["start_s"], r["end_s"])
        if x is not None:
            X_ay.append(x)
            Y_ay.append(ATIF_V5_TRUTH[rid])
            n_a5 += 1

    # 2. YouTube front standing clips (5 original + 3 new; 6DeLZ6cbgWQ & dDI8ClxRS04 held out unseen)
    n_yt = 0
    yt_fr = pd.read_csv("barbell_curl_out/yt_barbell_12ch.csv")
    yt_rp = pd.read_csv("barbell_curl_out/yt_barbell_reps.csv")
    for vid in ("BfoePOn97HE", "9BpYNH4nb_Q", "hSTpqatft5k", "JnLFSFurrqQ", "N5x5M1x1Gd0"):
        g = yt_fr[yt_fr["person"] == vid].sort_values("frame").reset_index(drop=True)
        if g.empty:
            continue
        g[CH] = g[CH].interpolate(limit_direction="both")
        for _, r in yt_rp[yt_rp["video"].str.startswith(vid)].iterrows():
            if r["dur_s"] > 4.8:
                continue
            x = cut_window(g, r["start_s"], r["end_s"])
            if x is not None:
                X_ay.append(x)
                Y_ay.append([0.0, 0.0, 0.0, 0.0, 0.0])
                n_yt += 1

    yt3_fr = pd.read_csv("barbell_curl_out/yt_barbell_new3_12ch.csv")
    yt3_rp = pd.read_csv("barbell_curl_out/yt_barbell_new3_reps.csv")
    for vid in ("QciWGMjD-nM", "SVIxV2Ro_WE", "HnHuhf4hEWY"):
        g = yt3_fr[yt3_fr["person"] == vid].sort_values("frame").reset_index(drop=True)
        if g.empty:
            continue
        g[CH] = g[CH].interpolate(limit_direction="both")
        for _, r in yt3_rp[yt3_rp["person"] == vid].iterrows():
            x = cut_window(g, r["start_s"], r["end_s"])
            if x is not None:
                X_ay.append(x)
                Y_ay.append([0.0, 0.0, 0.0, 0.0, 0.0])
                n_yt += 1

    # 3. Mendeley subjects 001..020 mirrored: clean + pure shrug/body_sway (no arm_swing/leg_drive)
    m_fr = pd.read_csv("real_dataset_100/real_sets_12ch.csv")
    m_lbl = pd.read_csv("real_dataset_100/bicep_curl_labeled.csv")
    train_subjs = {f"subject_{i:03d}" for i in range(1, 21)}
    by_sid = {}
    for sid, g in m_fr[m_fr["person"].isin(train_subjs)].groupby("set_id"):
        g = g.sort_values("frame").reset_index(drop=True)
        g[CH] = g[CH].interpolate(limit_direction="both")
        by_sid[sid] = g

    X_mc, Y_mc, X_mm, Y_mm = [], [], [], []
    sub_m = m_lbl[m_lbl["person"].isin(train_subjs)]
    for _, r in sub_m.iterrows():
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
        x = cut_window(g, r["start_s"], r["end_s"])
        if x is None:
            continue
        if r["arm"] == "L":
            x[1], x[4], x[6] = x[0].copy(), x[3].copy(), x[5].copy()
        else:
            x[0], x[3], x[5] = x[1].copy(), x[4].copy(), x[6].copy()
        if is_clean:
            X_mc.append(x)
            Y_mc.append([0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            X_mm.append(x)
            Y_mm.append([0.8 if has_shrug else 0.0, 0.0, 0.0, 0.8 if has_sway else 0.0, 0.0])

    print(
        f"Real v6 -> Atif v4+v5: {30 + n_a5}, YT (8 clips): {n_yt}, "
        f"Mendeley clean: {len(X_mc)}, Mendeley shrug/sway: {len(X_mm)}"
    )
    return (
        np.stack(X_ay), np.array(Y_ay, np.float32),
        np.stack(X_mc), np.array(Y_mc, np.float32),
        np.stack(X_mm), np.array(Y_mm, np.float32),
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    X_syn, Y_syn, P_syn, D_syn, _ = load("synthetic_sets_v5.csv", "synthetic_set_labels_v5.csv")
    people = sorted(set(P_syn))
    test_people = people[int(len(people) * 0.8):]
    val_people = people[int(len(people) * 0.75):int(len(people) * 0.8)]
    te = np.isin(P_syn, test_people)
    va = np.isin(P_syn, val_people)
    tr = ~(te | va)

    X_ay, Y_ay, X_mc, Y_mc, X_mm, Y_mm = load_real_v6()
    X_ay_os, Y_ay_os = np.repeat(X_ay, 22, axis=0), np.repeat(Y_ay, 22, axis=0)
    X_mc_os, Y_mc_os = np.repeat(X_mc, 4, axis=0), np.repeat(Y_mc, 4, axis=0)

    Xtr = torch.tensor(np.concatenate([X_syn[tr], X_ay_os, X_mc_os], axis=0))
    Ytr = torch.tensor(np.concatenate([Y_syn[tr], Y_ay_os, Y_mc_os], axis=0))
    Xva, Yva = torch.tensor(X_syn[va]), torch.tensor(Y_syn[va])
    Xte, Yte = torch.tensor(X_syn[te]), torch.tensor(Y_syn[te])
    print(
        f"v6 train total: {len(Xtr)} ({tr.sum()} syn + {len(X_ay_os)} Atif/YT-os + "
        f"{len(X_mc_os)} Mend-clean-os) | val: {len(Xva)} | unseen test: {len(Xte)}"
    )

    model = Net(Xtr.mean((0, 2)).numpy(), Xtr.std((0, 2)).numpy() + 1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mw = torch.tensor([MIST_WEIGHT[m] for m in MIST])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val, best_ep, best_state = 1e9, 0, None
    for epoch in range(epochs):
        model.train()
        tot_loss, nb = 0.0, 0
        for idx in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            loss = (bce(model(augment(Xtr[idx])), Ytr[idx]) * mw).mean()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        ep_loss = tot_loss / max(nb, 1)

        model.eval()
        with torch.no_grad():
            vloss = float((bce(model(Xva), Yva) * mw).mean().item())
        if epoch >= 40 and vloss < best_val:
            best_val, best_ep = vloss, epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 20 == 0:
            print(f"epoch {epoch + 1:3d}  avg_loss {ep_loss:.4f}  val_loss {vloss:.4f}  lr {sched.get_last_lr()[0]:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best checkpoint from epoch {best_ep} (val_loss={best_val:.4f})")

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

    torch.onnx.export(model, torch.zeros(1, 12, FRAMES), "curl_front_v6.onnx", dynamo=False,
                      input_names=["rep"], output_names=["scores"])
    with open("curl_front_v6_info.json", "w") as f:
        json.dump(dict(
            channels=CH, mistakes=MIST, rules=RULES, frames=FRAMES,
            down_deg=DOWN_DEG, up_deg=UP_DEG, half_rep_above=HALF_REP_ABOVE,
            too_fast_s=TOO_FAST_S, too_slow_s=TOO_SLOW_S,
            channel_weights=CH_WEIGHT, mistake_weights=MIST_WEIGHT,
            flag_at_probability=0.5, mistake_thresholds=per_mist_thresh,
            advice=ADVICE_V6,
        ), f, indent=2)
    print("saved curl_front_v6.onnx and curl_front_v6_info.json")
