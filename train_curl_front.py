# Front-camera standing bicep curl: whole sets -> count reps -> cut -> train -> ONNX
# Needs:  synthetic_sets.csv + synthetic_set_labels.csv   (or the same two files made from REAL videos)
# Frames CSV columns: person,set_id,frame,t_sec,fps + the 12 channels in CH
# Labels CSV: per rep (has rep_index) OR per set (no rep_index) -> sev_<mistake> columns 0..1
import json
import numpy as np, pandas as pd, torch, torch.nn as nn

CH = ["elbowL", "elbowR", "shrug", "flareL", "flareR", "fwdL", "fwdR",
      "sway", "side_lean", "lean_z", "knee", "hip_drop"]
MIST = ["shrug", "elbow_flare", "elbow_forward", "body_sway", "leg_drive"]
FRAMES = 32
# how much the model listens to each channel (legs low, depth-based ones lower)
CH_WEIGHT = dict(elbowL=1, elbowR=1, shrug=.9, flareL=.9, flareR=.9, fwdL=.6, fwdR=.6,
                 sway=.7, side_lean=.7, lean_z=.5, knee=.3, hip_drop=.3)
# how much each mistake counts in the training loss
MIST_WEIGHT = dict(shrug=1, elbow_flare=1, elbow_forward=.7, body_sway=.8, leg_drive=.4)
FLAG_AT = .35        # severity under this = "fine, not strict"
RULES = ["half_rep", "too_fast", "too_slow", "dropped_fast", "uneven_arms"]
TOO_FAST_S, TOO_SLOW_S = 1.4, 4.8      # on COUNTED rep time (start of arm movement to arm straight again)
DOWN_DEG, UP_DEG = 150, 125   # rep counter guesses: arm straight / arm curled (tune on real videos)

def moving_avg(x, win):
    win = max(1, win)
    pad = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(pad, np.ones(win) / win, "valid")

def count_reps(t, elbowL, elbowR, fps):
    ang = moving_avg((elbowL + elbowR) / 2 * 180, int(.3 * fps))
    reps, state, last_down, start = [], "down", 0, 0
    for i, a in enumerate(ang):
        if state == "down":
            if a > DOWN_DEG: last_down = i
            elif a < UP_DEG: state, start = "up", last_down
        elif a > DOWN_DEG:
            if .5 <= t[i] - t[start] <= 10: reps.append((start, i))
            state, last_down = "down", i
    return reps

def cut_rep(g, a, b):
    t = g["t_sec"].values[a:b + 1]
    if g["_na"].values[a:b + 1].mean() > .2: return None   # tracking was lost for too much of this rep
    if len(t) < 10: return None                      # too few frames = too low fps, skip
    tt = np.linspace(t[0], t[-1], FRAMES)            # resample by TIME, so fps doesn't matter
    X = np.stack([np.interp(tt, t, g[c].values[a:b + 1]) for c in CH])
    for k, c in enumerate(CH):
        if not c.startswith("elbow"): X[k] -= X[k, 0]    # only the CHANGE matters
    return X.astype(np.float32), t[-1] - t[0]

def rule_checks(X, duration):
    """plain-code rules (no network): speed, range, left-right difference"""
    L, R = X[0] * 180, X[1] * 180
    out = {}
    out["half_rep"] = bool((L.min() + R.min()) / 2 > 75)
    out["too_fast"] = bool(duration < TOO_FAST_S)
    out["too_slow"] = bool(duration > TOO_SLOW_S)
    top = int(np.argmin((L + R) / 2))
    out["dropped_fast"] = bool((FRAMES - 1 - top) < .6 * top)
    out["uneven_arms"] = bool(abs(L.min() - R.min()) > 20)
    return out

def load(frames_csv="synthetic_sets.csv", labels_csv="synthetic_set_labels.csv"):
    fr, lb = pd.read_csv(frames_csv), pd.read_csv(labels_csv)
    sev_cols = ["sev_" + m for m in MIST]
    X, Y, P, D, R = [], [], [], [], []
    rule_cols = ["rule_" + r for r in RULES]
    has_rules = all(c in lb.columns for c in rule_cols)
    ok = bad = 0
    for sid, g in fr.groupby("set_id"):
        g = g.sort_values("frame").reset_index(drop=True)
        g["_na"] = g[CH].isna().any(axis=1).astype(float)          # remember where tracking was lost
        g[CH] = g[CH].interpolate(limit_direction="both")
        reps = count_reps(g["t_sec"].values, g["elbowL"].values, g["elbowR"].values, g["fps"].iloc[0])
        truth = lb[lb.set_id == sid]
        per_rep = "rep_index" in truth.columns
        if per_rep and len(truth) != len(reps):
            bad += 1; continue                       # counter disagreed with the truth: skip + report
        ok += 1
        for k, (a, b) in enumerate(reps):
            cut = cut_rep(g, a, b)
            if cut is None: continue
            X.append(cut[0]); D.append(cut[1]); P.append(g["person"].iloc[0])
            Y.append(truth[sev_cols].values[k] if per_rep else truth[sev_cols].values[0])
            if has_rules and per_rep: R.append(truth[rule_cols].values[k])
    print(f"rep counter exactly right on {ok}/{ok + bad} sets")
    return (np.stack(X), np.array(Y, np.float32), np.array(P), np.array(D),
            np.array(R) if len(R) == len(X) else None)

class Net(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1))
        self.register_buffer("w", torch.tensor([CH_WEIGHT[c] for c in CH]).view(1, -1, 1))
        self.f = nn.Sequential(
            nn.Conv1d(12, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 48, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Dropout(.3), nn.Linear(48 * 8, 48), nn.ReLU(),
            nn.Linear(48, len(MIST)))
    def forward(self, x):                            # output = scores; use sigmoid in the app
        return self.f((x - self.mean) / self.std * self.w)

def augment(xb):
    xb = xb * (1 + .1 * torch.randn(xb.size(0), 12, 1))          # camera/phone differences
    xb = xb + .003 * torch.randn_like(xb)
    flip = torch.rand(xb.size(0)) < .5                           # mirror left <-> right
    if flip.any():
        sw = [1, 0, 2, 4, 3, 6, 5, 7, 8, 9, 10, 11]
        f = xb[flip][:, sw, :].clone()
        f[:, 7] *= -1; f[:, 8] *= -1
        xb[flip] = f
    return xb

if __name__ == "__main__":
    torch.manual_seed(0)
    X, Y, P, D, R = load()
    people = sorted(set(P)); test_people = people[int(len(people) * .8):]   # unseen people
    te = np.isin(P, test_people)
    Xtr, Ytr, Xte, Yte = map(torch.tensor, (X[~te], Y[~te], X[te], Y[te]))
    print("reps train/test:", len(Xtr), len(Xte), "| test people:", test_people)

    model = Net(Xtr.mean((0, 2)).numpy(), Xtr.std((0, 2)).numpy() + 1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    mw = torch.tensor([MIST_WEIGHT[m] for m in MIST])
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for epoch in range(120):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(32):
            opt.zero_grad()
            loss = (bce(model(augment(Xtr[idx])), Ytr[idx]) * mw).mean()
            loss.backward(); opt.step()
        if (epoch + 1) % 20 == 0: print(f"epoch {epoch + 1}  loss {loss.item():.3f}")

    model.eval()
    with torch.no_grad(): pred = torch.sigmoid(model(Xte)) > .5
    true = Yte > FLAG_AT
    print("\nunseen people - per mistake (flagged vs real):")
    for i, m in enumerate(MIST):
        tp = (pred[:, i] & true[:, i]).sum().item(); fp = (pred[:, i] & ~true[:, i]).sum().item()
        fn = (~pred[:, i] & true[:, i]).sum().item()
        print(f"  {m:14s} real cases {true[:, i].sum().item():4d} | caught {tp / max(tp + fn, 1):.0%} | "
              f"false alarms {fp}")

    if R is not None:
        print("\nplain-code rules on unseen people (check/tune thresholds on REAL data):")
        hits = np.array([[rule_checks(x, d)[r] for r in RULES] for x, d in zip(X[te], D[te])])
        for i, r in enumerate(RULES):
            tp = (hits[:, i] & (R[te][:, i] == 1)).sum(); fp = (hits[:, i] & (R[te][:, i] == 0)).sum()
            fn = (~hits[:, i] & (R[te][:, i] == 1)).sum()
            print(f"  {r:13s} real cases {R[te][:, i].sum():4d} | caught {tp / max(tp + fn, 1):.0%} | false alarms {fp}")

    torch.onnx.export(model, torch.zeros(1, 12, FRAMES), "curl_front.onnx", dynamo=False,
                      input_names=["rep"], output_names=["scores"])
    json.dump(dict(channels=CH, mistakes=MIST, frames=FRAMES, flag_at_probability=.5),
              open("curl_front_info.json", "w"), indent=1)
    print("saved curl_front.onnx and curl_front_info.json")
