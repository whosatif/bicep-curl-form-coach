"""v3 Training script: calibrated rules + 1D CNN (low leg weightage) -> curl_front_v3.onnx."""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CH = ["elbowL", "elbowR", "shrug", "flareL", "flareR", "fwdL", "fwdR",
      "sway", "side_lean", "lean_z", "knee", "hip_drop"]
MIST = ["shrug", "elbow_flare", "elbow_forward", "body_sway", "leg_drive"]
FRAMES = 32

# Explicit weightage: legs and weak depth signals get lower weightage
CH_WEIGHT = dict(
    elbowL=1.0, elbowR=1.0,
    shrug=0.9, flareL=0.9, flareR=0.9,
    fwdL=0.6, fwdR=0.6,
    sway=0.7, side_lean=0.7, lean_z=0.5,
    knee=0.3, hip_drop=0.3,
)
MIST_WEIGHT = dict(
    shrug=1.0, elbow_flare=1.0, elbow_forward=0.7, body_sway=0.8, leg_drive=0.4,
)

FLAG_AT = 0.35
RULES = ["half_rep", "too_fast", "too_slow", "dropped_fast", "uneven_arms"]
TOO_FAST_S, TOO_SLOW_S = 1.3, 5.0
HALF_REP_ABOVE = 90.0
DOWN_DEG, UP_DEG = 140.0, 118.0

ADVICE = {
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
}


def moving_avg(x, win):
    win = max(1, int(win))
    pad = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(pad, np.ones(win) / win, "valid")


def count_reps(t, elbowL, elbowR, fps):
    ang = moving_avg((elbowL + elbowR) / 2.0 * 180.0, int(0.3 * fps))
    reps, state, last_down, start = [], "down", 0, 0
    for i, a in enumerate(ang):
        if state == "down":
            if a > DOWN_DEG:
                last_down = i
            elif a < UP_DEG:
                state, start = "up", last_down
        elif a > DOWN_DEG:
            if 0.5 <= t[i] - t[start] <= 10.0:
                reps.append((start, i))
            state, last_down = "down", i
    return reps


def cut_rep(g, a, b):
    t = g["t_sec"].values[a:b + 1]
    if g["_na"].values[a:b + 1].mean() > 0.2:
        return None
    if len(t) < 10:
        return None
    tt = np.linspace(t[0], t[-1], FRAMES)
    X = np.stack([np.interp(tt, t, g[c].values[a:b + 1]) for c in CH])
    for k, c in enumerate(CH):
        if not c.startswith("elbow"):
            X[k] -= X[k, 0]
    return X.astype(np.float32), float(t[-1] - t[0])


def rule_checks(X, duration):
    L, R = X[0] * 180.0, X[1] * 180.0
    top = int(np.argmin((L + R) / 2.0))
    return {
        "half_rep": bool((L.min() + R.min()) / 2.0 > HALF_REP_ABOVE),
        "too_fast": bool(duration < TOO_FAST_S),
        "too_slow": bool(duration > TOO_SLOW_S),
        "dropped_fast": bool((FRAMES - 1 - top) < 0.6 * top),
        "uneven_arms": bool(abs(L.min() - R.min()) > 20.0),
    }


def load(frames_csv="synthetic_sets_v3.csv", labels_csv="synthetic_set_labels_v3.csv"):
    fr, lb = pd.read_csv(frames_csv), pd.read_csv(labels_csv)
    sev_cols = ["sev_" + m for m in MIST]
    rule_cols = ["rule_" + r for r in RULES]
    X, Y, P, D, R = [], [], [], [], []
    ok = bad = 0
    for sid, g in fr.groupby("set_id"):
        g = g.sort_values("frame").reset_index(drop=True)
        g["_na"] = g[CH].isna().any(axis=1).astype(float)
        g[CH] = g[CH].interpolate(limit_direction="both")
        reps = count_reps(g["t_sec"].values, g["elbowL"].values, g["elbowR"].values, g["fps"].iloc[0])
        truth = lb[lb.set_id == sid]
        if len(truth) != len(reps):
            bad += 1
            continue
        ok += 1
        for k, (a, b) in enumerate(reps):
            cut = cut_rep(g, a, b)
            if cut is None:
                continue
            X.append(cut[0])
            D.append(cut[1])
            P.append(g["person"].iloc[0])
            Y.append(truth[sev_cols].values[k])
            R.append(truth[rule_cols].values[k])
    print(f"rep counter matched truth on {ok}/{ok + bad} sets")
    return np.stack(X), np.array(Y, np.float32), np.array(P), np.array(D), np.array(R)


class Net(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1))
        self.register_buffer("w", torch.tensor([CH_WEIGHT[c] for c in CH]).view(1, -1, 1))
        self.f = nn.Sequential(
            nn.Conv1d(12, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 48, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(48 * 8, 48), nn.ReLU(),
            nn.Linear(48, len(MIST)),
        )

    def forward(self, x):
        return self.f((x - self.mean) / self.std * self.w)


def augment(xb):
    xb = xb * (1 + 0.1 * torch.randn(xb.size(0), 12, 1))
    xb = xb + 0.005 * torch.randn_like(xb)
    flip = torch.rand(xb.size(0)) < 0.5
    if flip.any():
        sw = [1, 0, 2, 4, 3, 6, 5, 7, 8, 9, 10, 11]
        f = xb[flip][:, sw, :].clone()
        f[:, 7] *= -1
        f[:, 8] *= -1
        xb[flip] = f
    return xb


if __name__ == "__main__":
    torch.manual_seed(0)
    X, Y, P, D, R = load()
    people = sorted(set(P))
    test_people = people[int(len(people) * 0.8):]
    te = np.isin(P, test_people)
    Xtr, Ytr, Xte, Yte = map(torch.tensor, (X[~te], Y[~te], X[te], Y[te]))
    print(f"reps train/test: {len(Xtr)} / {len(Xte)} | unseen test people: {len(test_people)}")

    model = Net(Xtr.mean((0, 2)).numpy(), Xtr.std((0, 2)).numpy() + 1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    mw = torch.tensor([MIST_WEIGHT[m] for m in MIST])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    for epoch in range(80):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            loss = (bce(model(augment(Xtr[idx])), Ytr[idx]) * mw).mean()
            loss.backward()
            opt.step()
        if (epoch + 1) % 20 == 0:
            print(f"epoch {epoch + 1:3d}  loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xte))
    true = Yte > FLAG_AT
    print("\nUnseen synthetic people - per mistake (flagged at 0.50):")
    for i, m in enumerate(MIST):
        pr = prob[:, i] > 0.5
        tp = (pr & true[:, i]).sum().item()
        fp = (pr & ~true[:, i]).sum().item()
        fn = (~pr & true[:, i]).sum().item()
        clear = Yte[:, i] > 0.6
        c_acc = (prob[clear, i] > 0.5).float().mean().item() if clear.any() else 0.0
        print(f"  {m:14s} real={true[:, i].sum().item():4d} | caught={tp / max(tp + fn, 1):.0%} | "
              f"clear_caught={c_acc:.0%} | false_alarms={fp}")

    print("\nPlain-code rules on unseen synthetic people:")
    hits = np.array([[rule_checks(x, d)[r] for r in RULES] for x, d in zip(X[te], D[te])])
    for i, r in enumerate(RULES):
        tp = (hits[:, i] & (R[te][:, i] == 1)).sum()
        fp = (hits[:, i] & (R[te][:, i] == 0)).sum()
        fn = (~hits[:, i] & (R[te][:, i] == 1)).sum()
        print(f"  {r:13s} real={R[te][:, i].sum():4d} | caught={tp / max(tp + fn, 1):.0%} | false_alarms={fp}")

    torch.onnx.export(model, torch.zeros(1, 12, FRAMES), "curl_front_v3.onnx", dynamo=False,
                      input_names=["rep"], output_names=["scores"])
    with open("curl_front_v3_info.json", "w") as f:
        json.dump(dict(
            channels=CH, mistakes=MIST, rules=RULES, frames=FRAMES,
            down_deg=DOWN_DEG, up_deg=UP_DEG, half_rep_above=HALF_REP_ABOVE,
            too_fast_s=TOO_FAST_S, too_slow_s=TOO_SLOW_S,
            channel_weights=CH_WEIGHT, mistake_weights=MIST_WEIGHT,
            flag_at_probability=0.5, advice=ADVICE,
        ), f, indent=2)
    print("saved curl_front_v3.onnx and curl_front_v3_info.json")
