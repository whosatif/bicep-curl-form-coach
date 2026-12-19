# Look at your data as graphs.   pip install matplotlib pandas numpy
#
#   python visualize_sets.py                          -> first person, first set
#   python visualize_sets.py --person p07             -> that person's first set + all their reps
#   python visualize_sets.py --set p07_s3             -> one exact set
#   python visualize_sets.py --all-people             -> one overlay picture for every person
#
# Works with the synthetic files AND with real files in the same format.
# (Rep counting + cutting is copied from train_curl_front.py so this needs no torch.)
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CH = ["elbowL", "elbowR", "shrug", "flareL", "flareR", "fwdL", "fwdR",
      "sway", "side_lean", "lean_z", "knee", "hip_drop"]
MIST = ["shrug", "elbow_flare", "elbow_forward", "body_sway", "leg_drive"]
CH_WEIGHT = dict(elbowL=1, elbowR=1, shrug=.9, flareL=.9, flareR=.9, fwdL=.6, fwdR=.6,
                 sway=.7, side_lean=.7, lean_z=.5, knee=.3, hip_drop=.3)
NICE = dict(elbowL="Left elbow angle (deg)", elbowR="Right elbow angle (deg)",
            shrug="Shoulder height (torso lengths)", flareL="Left elbow out to the side",
            flareR="Right elbow out to the side", fwdL="Left elbow forward (depth, weak)",
            fwdR="Right elbow forward (depth, weak)", sway="Body sway left-right",
            side_lean="Upper body tilt sideways", lean_z="Upper body lean forward-back (depth, weak)",
            knee="Knee angle (deg)", hip_drop="Hips going down")
DEG = {"elbowL", "elbowR", "knee"}            # stored as degrees/180, shown in degrees
COLOR = dict(elbowL="#1f77b4", elbowR="#1f77b4", shrug="#ff7f0e", flareL="#1f77b4", flareR="#1f77b4",
             fwdL="#1f77b4", fwdR="#1f77b4", sway="#ff7f0e", side_lean="#ff7f0e", lean_z="#ff7f0e",
             knee="#2ca02c", hip_drop="#2ca02c")   # blue = arms, orange = shoulders/body, green = legs
FRAMES, FLAG_AT = 32, .35
DOWN_DEG, UP_DEG = 150, 125

def moving_avg(x, win):
    win = max(1, win)
    pad = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(pad, np.ones(win) / win, "valid")

def count_reps(t, eL, eR, fps):
    ang = moving_avg((eL + eR) / 2 * 180, int(.3 * fps))
    reps, state, last_down, start = [], "down", 0, 0
    for i, a in enumerate(ang):
        if state == "down":
            if a > DOWN_DEG: last_down = i
            elif a < UP_DEG: state, start = "up", last_down
        elif a > DOWN_DEG:
            if .5 <= t[i] - t[start] <= 10: reps.append((start, i))
            state, last_down = "down", i
    return reps

def prepare(g):
    g = g.sort_values("frame").reset_index(drop=True)
    raw = g[CH].copy()                                     # keep gaps visible in the plots
    g["_na"] = g[CH].isna().any(axis=1).astype(float)
    g[CH] = g[CH].interpolate(limit_direction="both")
    return g, raw

def cut(g, a, b):
    t = g["t_sec"].values[a:b + 1]
    if len(t) < 10 or g["_na"].values[a:b + 1].mean() > .2: return None
    tt = np.linspace(t[0], t[-1], FRAMES)
    X = np.stack([np.interp(tt, t, g[c].values[a:b + 1]) for c in CH])
    for k, c in enumerate(CH):
        if not c.startswith("elbow"): X[k] -= X[k, 0]
    return X

def show(c, v): return v * 180 if c in DEG else v

def timeline(g, raw, reps, truth, title, path):
    fig, axes = plt.subplots(len(CH), 1, figsize=(14, 2.0 * len(CH)), sharex=True)
    t = g["t_sec"].values
    paired = truth is not None and len(truth) == len(reps)
    for ax, c in zip(axes, CH):
        ax.plot(t, show(c, raw[c].values), color=COLOR[c], lw=1.2)
        for i, (a, b) in enumerate(reps):
            ax.axvspan(t[a], t[b], color="#999999", alpha=.12 if i % 2 == 0 else .25, lw=0)
        bad = g["_na"].values > 0
        if bad.any():
            ax.plot(t[bad], np.full(bad.sum(), ax.get_ylim()[0]), "|", color="red", ms=6)
        ax.set_ylabel(NICE[c], rotation=0, ha="right", va="center", fontsize=8)
        ax.text(1.002, .5, f"model weight {CH_WEIGHT[c]}", transform=ax.transAxes, fontsize=7, va="center")
        ax.grid(alpha=.25)
    for i, (a, b) in enumerate(reps):
        txt = f"#{i + 1}"
        if paired:
            flagged = [m for m, s in zip(MIST, truth[i]) if s > FLAG_AT]
            txt += "\n" + ("\n".join(flagged) if flagged else "ok")
        axes[0].text((t[a] + t[b]) / 2, 1.04, txt, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=7, color="darkred" if paired and "ok" not in txt else "black")
    axes[-1].set_xlabel("time (seconds)   |   grey bands = reps found by the counter   |   red ticks = tracking lost")
    fig.suptitle(title, y=.995, fontsize=12)
    fig.tight_layout(rect=(0, 0, .93, .97)); fig.savefig(path, dpi=110); plt.close(fig)

def overlay(person_reps, title, path):
    """person_reps: list of (X[12,32], severity array or None)"""
    fig, axes = plt.subplots(4, 3, figsize=(15, 12), sharex=True)
    u = np.linspace(0, 100, FRAMES)
    good = [x for x, s in person_reps if s is not None and (s <= FLAG_AT).all()]
    for ax, (k, c) in zip(axes.T.ravel(), enumerate(CH)):
        for x, s in person_reps:
            bad = s is not None and (s > FLAG_AT).any()
            ax.plot(u, show(c, x[k]), color="#d62728" if bad else "#8c8c8c", alpha=.35, lw=1)
        if good: ax.plot(u, show(c, np.mean([x[k] for x in good], 0)), color="black", lw=2.2)
        ax.set_title(NICE[c], fontsize=9); ax.grid(alpha=.25)
    for ax in axes[-1]: ax.set_xlabel("progress through the rep (%)")
    fig.suptitle(title + "\ngrey = no flagged mistake, red = at least one mistake (severity > 0.35), black = average of the good reps",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(path, dpi=100); plt.close(fig)

def reps_of_person(fr, lb, person):
    out = []
    for sid, g in fr[fr.person == person].groupby("set_id"):
        g, _ = prepare(g)
        reps = count_reps(g["t_sec"].values, g["elbowL"].values, g["elbowR"].values, g["fps"].iloc[0])
        truth = None
        if lb is not None:
            tr = lb[lb.set_id == sid]
            sev = ["sev_" + m for m in MIST]
            if "rep_index" in tr.columns and len(tr) == len(reps): truth = tr[sev].values
            elif "rep_index" not in tr.columns and len(tr): truth = np.repeat(tr[sev].values[:1], len(reps), 0)
        for k, (a, b) in enumerate(reps):
            x = cut(g, a, b)
            if x is not None: out.append((x, None if truth is None else truth[k]))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="synthetic_sets.csv")
    ap.add_argument("--labels", default="synthetic_set_labels.csv")
    ap.add_argument("--person"); ap.add_argument("--set")
    ap.add_argument("--all-people", action="store_true")
    ap.add_argument("--out", default="viz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fr = pd.read_csv(a.frames)
    lb = pd.read_csv(a.labels) if os.path.exists(a.labels) else None
    people = sorted(fr.person.unique())
    if a.all_people:
        for p in people:
            overlay(reps_of_person(fr, lb, p), f"Person {p}", f"{a.out}/{p}_overlay.png")
        print("saved", len(people), "pictures in", a.out)
    else:
        sid = a.set or sorted(fr[fr.person == (a.person or people[0])].set_id.unique())[0]
        person = fr[fr.set_id == sid].person.iloc[0]
        g, raw = prepare(fr[fr.set_id == sid])
        reps = count_reps(g["t_sec"].values, g["elbowL"].values, g["elbowR"].values, g["fps"].iloc[0])
        truth = None
        if lb is not None and "rep_index" in lb.columns:
            truth = lb[lb.set_id == sid][["sev_" + m for m in MIST]].values
        timeline(g, raw, reps, truth, f"{person} - set {sid} - {g['fps'].iloc[0]} fps - {len(reps)} reps found",
                 f"{a.out}/{sid}_timeline.png")
        overlay(reps_of_person(fr, lb, person), f"Person {person} - all reps", f"{a.out}/{person}_overlay.png")
        print("saved pictures in", a.out)
