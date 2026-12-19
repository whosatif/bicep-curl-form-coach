"""v4 Training script: trains 1D CNN on synthetic_sets_v4.csv (with low leg weightage) -> curl_front_v4.onnx."""
import json
import numpy as np
import torch
import torch.nn as nn

from train_curl_v3 import (
    CH, MIST, FRAMES, FLAG_AT, RULES, DOWN_DEG, UP_DEG,
    HALF_REP_ABOVE, TOO_FAST_S, TOO_SLOW_S, CH_WEIGHT, MIST_WEIGHT, ADVICE,
    load, Net, augment, rule_checks,
)


if __name__ == "__main__":
    torch.manual_seed(0)
    X, Y, P, D, R = load("synthetic_sets_v4.csv", "synthetic_set_labels_v4.csv")
    people = sorted(set(P))
    test_people = people[int(len(people) * 0.8):]
    te = np.isin(P, test_people)
    Xtr, Ytr, Xte, Yte = map(torch.tensor, (X[~te], Y[~te], X[te], Y[te]))
    print(f"v4 reps train/test: {len(Xtr)} / {len(Xte)} | unseen test people: {len(test_people)}")

    model = Net(Xtr.mean((0, 2)).numpy(), Xtr.std((0, 2)).numpy() + 1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    mw = torch.tensor([MIST_WEIGHT[m] for m in MIST])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    for epoch in range(90):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            loss = (bce(model(augment(Xtr[idx])), Ytr[idx]) * mw).mean()
            loss.backward()
            opt.step()
        if (epoch + 1) % 30 == 0:
            print(f"epoch {epoch + 1:3d}  loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xte))
    true = Yte > FLAG_AT
    print("\nUnseen v4 synthetic people - per mistake (flagged at 0.50):")
    for i, m in enumerate(MIST):
        pr = prob[:, i] > 0.5
        tp = (pr & true[:, i]).sum().item()
        fp = (pr & ~true[:, i]).sum().item()
        fn = (~pr & true[:, i]).sum().item()
        clear = Yte[:, i] > 0.6
        c_acc = (prob[clear, i] > 0.5).float().mean().item() if clear.any() else 0.0
        print(f"  {m:14s} real={true[:, i].sum().item():4d} | caught={tp / max(tp + fn, 1):.0%} | "
              f"clear_caught={c_acc:.0%} | false_alarms={fp}")

    torch.onnx.export(model, torch.zeros(1, 12, FRAMES), "curl_front_v4.onnx", dynamo=False,
                      input_names=["rep"], output_names=["scores"])
    with open("curl_front_v4_info.json", "w") as f:
        json.dump(dict(
            channels=CH, mistakes=MIST, rules=RULES, frames=FRAMES,
            down_deg=DOWN_DEG, up_deg=UP_DEG, half_rep_above=HALF_REP_ABOVE,
            too_fast_s=TOO_FAST_S, too_slow_s=TOO_SLOW_S,
            channel_weights=CH_WEIGHT, mistake_weights=MIST_WEIGHT,
            flag_at_probability=0.5, advice=ADVICE,
        ), f, indent=2)
    print("saved curl_front_v4.onnx and curl_front_v4_info.json")
