# v2: fake FRONT-camera standing bicep curl SETS (both arms together), frame by frame.
# Output: synthetic_sets.csv (one row per frame) + synthetic_set_labels.csv (one row per rep)
# This only tests your pipeline. It is NOT a replacement for real recordings.
import numpy as np, pandas as pd

rng = np.random.default_rng(11)
U = rng.uniform
N_PEOPLE, SETS_PER_PERSON = 60, 6
CH = ["elbowL", "elbowR", "shrug", "flareL", "flareR", "fwdL", "fwdR",
      "sway", "side_lean", "lean_z", "knee", "hip_drop"]
MIST = ["shrug", "elbow_flare", "elbow_forward", "body_sway", "leg_drive"]

def person():
    return dict(open=U(155, 176), top=U(30, 58), up=U(.38, .52), dur=U(2.0, 4.5),
                noise=U(.004, .012) * np.exp(rng.normal(0, .35)),     # clothes, light, phone
                asym=U(0, .06), cam_gain=U(.85, 1.15),
                yaw=np.deg2rad(U(0, 25) * rng.choice([-1, 1])),       # not facing camera exactly
                habit=np.clip(rng.normal(0, .12, 5), 0, .3) * (rng.random(5) < .4),
                base=dict(shrug=U(.95, 1.05), flare=U(.1, .3), fwd=U(-.05, .05), sway=U(.3, .7),
                          side_lean=U(-.03, .03), lean_z=U(-.05, .05), knee=U(168, 178),
                          hip_drop=U(.3, .6)))

def phase_curve(u, up):
    u = np.clip(u, 0, 1)
    return np.where(u < up, .5 - .5 * np.cos(np.pi * u / up),
                    .5 + .5 * np.cos(np.pi * (u - up) / (1 - up)))

def bump(u, c, w): return np.exp(-.5 * ((u - c) / w) ** 2)

def draw_severities(style, focus, progress, p):
    s = np.zeros(5)
    if style == "single":
        s[MIST.index(focus)] = np.clip(rng.normal(.6, .28), .05, 1)
    elif style == "mixed":
        for i in range(5):
            if rng.random() < .25: s[i] = U(.1, 1)
    elif rng.random() < .1:
        s[rng.integers(0, 5)] = U(0, .25)
    if rng.random() < .2:                                  # borderline cases near the 0.35 line
        s[rng.integers(0, 5)] = U(.2, .5)
    if s[3] > .5 and rng.random() < .4: s[4] = max(s[4], s[3] * U(.4, .9))   # swing -> leg drive
    if s[2] > .5 and rng.random() < .4: s[0] = max(s[0], s[2] * U(.4, .9))   # elbow forward -> shrug
    s = s * (1 + .4 * progress)                            # tired: late reps are worse
    s = np.maximum(s, p["habit"])
    s = np.maximum(s, (rng.random(5) < .5) * U(0, .15, 5))
    return np.clip(s, 0, 1)

def simulate_set(p, fps, n_reps, style, focus):
    waves_lead = rng.random() < .3
    t = U(2.0, 3.5) if waves_lead else U(.8, 1.5)
    reps, windows = [], []
    for k in range(n_reps):
        dur, up, uneven = p["dur"] * U(.8, 1.25), p["up"], rng.random() < .05
        r = rng.random()
        if r < .06: dur = U(1.0, 1.5)                      # too fast
        elif r < .10: dur = U(6.5, 9.0)                    # too slow
        if rng.random() < .06: up = U(.68, .8)             # drops the weight fast
        windows.append((t, t + dur))
        reps.append(dict(dur=dur, up=up, uneven=uneven, half=rng.random() < .08, k=k))
        t += dur + U(.1, .9)
    T = t + U(.8, 1.5)
    times = np.arange(0, T, 1 / fps)
    times = times + rng.normal(0, .05 / fps, len(times))
    n, b = len(times), p["base"]
    d = {c: np.zeros(n) for c in CH}
    inrep = np.zeros(n, bool)
    lag, rows = U(-.04, .04), []
    for rp, (a, e) in zip(reps, windows):
        sev = draw_severities(style, focus, rp["k"] / max(n_reps - 1, 1), p)
        m = (times >= a) & (times < e); inrep |= m
        u = (times[m] - a) / (e - a)
        phL, phR = phase_curve(u, rp["up"]), phase_curve(u + lag, rp["up"])
        top = U(85, 115) if rp["half"] else p["top"]
        topR = top * (1 + p["asym"]) + (U(25, 45) if rp["uneven"] else 0)
        d["elbowL"][m] = (p["open"] + (top - p["open"]) * phL) / 180
        d["elbowR"][m] = (p["open"] + (topR - p["open"]) * phR) / 180
        s_sh, s_fl, s_fw, s_sw, s_lg = sev
        d["shrug"][m] += s_sh * .12 * bump(u, U(.4, .6), .2)
        side = rng.choice([-1, 1])
        d["flareL"][m] += s_fl * .25 * phL * (1 + .3 * side); d["flareR"][m] += s_fl * .25 * phR * (1 - .3 * side)
        d["fwdL"][m] += s_fw * .35 * phL; d["fwdR"][m] += s_fw * .35 * phR
        bs = bump(u, U(.1, .35), .12)
        d["sway"][m] += s_sw * .10 * bs * rng.choice([-1, 1])
        d["side_lean"][m] += s_sw * .12 * bs * rng.choice([-1, 1])
        d["lean_z"][m] += s_sw * .25 * bs
        bl = bump(u, U(.05, .2), .1)
        d["knee"][m] += -s_lg * 25 / 180 * bl; d["hip_drop"][m] += s_lg * .10 * bl
        noisy = np.clip(sev + rng.normal(0, .08, 5), 0, 1)           # raters never agree exactly
        rows.append((a, e, noisy, rp))
    for c in ("elbowL", "elbowR"):
        d[c] = np.where(inrep, d[c], p["open"] / 180)
    # quick hand waves while resting (must NOT count as reps)
    for lo, hi in ((.2, windows[0][0] - .9), (windows[-1][1] + .3, T - .9)):
        if hi - lo > 1 and rng.random() < .3:
            ws, wd = U(lo, hi), U(.3, .7)
            m = (times >= ws) & (times < ws + wd) & ~inrep
            if m.any():
                depth = U(95, 125) / 180
                bump_ = np.sin(np.pi * (times[m] - ws) / wd) ** 2
                d["elbowL"][m] -= (p["open"] / 180 - depth) * bump_
                d["elbowR"][m] -= (p["open"] / 180 - depth * U(.95, 1.1)) * bump_
    # camera yaw mixes sideways and forward-back movement
    c_, s_ = np.cos(p["yaw"]), np.sin(p["yaw"])
    for fl, fw in (("flareL", "fwdL"), ("flareR", "fwdR"), ("side_lean", "lean_z")):
        d[fl], d[fw] = d[fl] * c_ + d[fw] * s_, d[fw] * c_ - d[fl] * s_
    d["shrug"] += b["shrug"]; d["flareL"] += b["flare"]; d["flareR"] += b["flare"]
    d["fwdL"] += b["fwd"]; d["fwdR"] += b["fwd"]; d["sway"] += b["sway"]
    d["side_lean"] += b["side_lean"]; d["lean_z"] += b["lean_z"]
    d["knee"] += b["knee"] / 180; d["hip_drop"] += b["hip_drop"]
    for c in CH:
        scale = p["noise"] * {"fwdL": 4, "fwdR": 4, "lean_z": 4, "knee": 1, "hip_drop": .6}.get(c, .8)
        d[c] = d[c] * (1 if c in ("elbowL", "elbowR", "knee") else p["cam_gain"]) + \
               np.convolve(rng.normal(0, scale, n + 2), [.25, .5, .25], "valid")
        for _ in range(int(n * .01)): d[c][rng.integers(0, n)] += rng.normal(0, scale * 6)
    arr = np.stack([d[c] for c in CH], 1)
    # phone drops frames (variable fps) and MediaPipe loses tracking for a moment
    keep = rng.random(n) > U(0, .15); keep[0] = keep[-1] = True
    times, arr = times[keep], arr[keep]
    n = len(times)
    for _ in range(int(rng.integers(0, 4)) if rng.random() < .5 else 0):
        s0 = rng.integers(0, max(n - 12, 1)); arr[s0:s0 + rng.integers(3, 13)] = np.nan
    arr[rng.random(n) < .005] = np.nan
    return times, arr, rows

frames, labels = [], []
for pid in range(1, N_PEOPLE + 1):
    p = person()
    for s in range(SETS_PER_PERSON):
        style = rng.choice(["clean", "single", "mixed"], p=[.35, .4, .25])
        fps = int(rng.choice([8, 10, 12, 15, 20, 24, 30]))
        sid = f"p{pid:02d}_s{s}"
        times, arr, reps = simulate_set(p, fps, int(rng.integers(6, 13)), style, rng.choice(MIST))
        df = pd.DataFrame(np.round(arr, 4), columns=CH)
        df.insert(0, "fps", fps); df.insert(0, "t_sec", np.round(times, 3))
        df.insert(0, "frame", np.arange(len(times))); df.insert(0, "set_id", sid)
        df.insert(0, "person", f"p{pid:02d}")
        frames.append(df)
        for k, (a, e, sev, rp) in enumerate(reps):
            labels.append([f"p{pid:02d}", sid, k, round(a, 2), round(e, 2), int(rp["half"]),
                           int(rp["dur"] < 1.8), int(rp["dur"] > 6.0), int(rp["up"] > .625),
                           int(rp["uneven"])] + [round(float(x), 3) for x in sev])
pd.concat(frames).to_csv("synthetic_sets.csv", index=False)
pd.DataFrame(labels, columns=["person", "set_id", "rep_index", "start_s", "end_s", "rule_half_rep",
             "rule_too_fast", "rule_too_slow", "rule_dropped_fast", "rule_uneven_arms"] +
             ["sev_" + m for m in MIST]).to_csv("synthetic_set_labels.csv", index=False)
print(sum(len(f) for f in frames), "frames,", len(labels), "reps,", N_PEOPLE * SETS_PER_PERSON, "sets")
