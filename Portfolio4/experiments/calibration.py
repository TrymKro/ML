"""C task: expected calibration error and reliability diagrams on the
Fashion-MNIST test set, for a trained AdamW / C-AdamW pair."""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import MLP, load_fashion_mnist

BINS = 15


def test_logits(checkpoint: str, device):
    """Load a trained model and run it on the clean test set once."""
    # the loader helper returns train and test; only the test half is needed
    _, test_loader = load_fashion_mnist(512)
    model = MLP().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            logits.append(model(x.to(device)).cpu())
            labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def calibration_stats(logits, labels) -> dict:
    """Per-bin accuracy/confidence, plus ECE, NLL and accuracy."""
    probs = torch.softmax(logits, dim=1)
    conf, pred = probs.max(1)
    correct = pred.eq(labels)
    edges = np.linspace(0.0, 1.0, BINS + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        # each bin is (lo, hi] in confidence; empty bins contribute nothing
        in_bin = (conf > lo) & (conf <= hi)
        n = int(in_bin.sum())
        acc = float(correct[in_bin].float().mean()) if n else 0.0
        avg_conf = float(conf[in_bin].float().mean()) if n else 0.0
        # ECE is the sample-weighted sum of per-bin |accuracy - confidence|
        ece += n / len(labels) * abs(acc - avg_conf)
        bins.append({"lo": round(float(lo), 3), "hi": round(float(hi), 3),
                     "n": n, "acc": acc, "conf": avg_conf})
    nll = float(torch.nn.functional.cross_entropy(logits, labels))
    return {
        "ece": ece,
        "nll": nll,
        "acc": float(correct.float().mean()),
        "bins": bins,
    }


def main():
    """Evaluate both checkpoints on the test set, then save stats and the
    reliability diagrams."""
    # AI-generated - Google gemini - start (same as in /Portfolio4/experiments/calibration_cifar.py)
    ap = argparse.ArgumentParser(description="C task: ECE and reliability diagrams (Fashion-MNIST)")
    ap.add_argument("--adamw", required=True, help="checkpoint of the AdamW run")
    ap.add_argument("--c-adamw", required=True, help="checkpoint of the C-AdamW run")
    ap.add_argument("--out-dir", default=os.path.join("outputs", "c2_uncertainty"))
    args = ap.parse_args()
    # AI-generated - Google gemini - end

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    results = {}
    for name, ckpt in [("adamw", args.adamw), ("c-adamw", args.c_adamw)]:
        logits, labels = test_logits(ckpt, device)
        results[name] = calibration_stats(logits, labels)
        print(name, {k: round(v, 4) for k, v in results[name].items() if k != "bins"})

    # one reliability diagram per optimizer
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (name, color) in zip(axes, [("adamw", "tab:blue"), ("c-adamw", "tab:orange")]):
        r = results[name]
        centers = [(b["lo"] + b["hi"]) / 2 for b in r["bins"]]
        # gap > 0 means the bin is overconfident (confidence above accuracy)
        gap = [b["conf"] - b["acc"] if b["n"] else 0.0 for b in r["bins"]]
        # bar height = bin accuracy, red stacked on top = the confidence gap
        ax.bar(centers, [b["acc"] for b in r["bins"]], width=[b["hi"] - b["lo"] for b in r["bins"]],
               edgecolor=color, color=color, alpha=0.35, label="accuracy")
        ax.bar(centers, gap, bottom=[b["acc"] for b in r["bins"]],
               width=[b["hi"] - b["lo"] for b in r["bins"]], edgecolor="tab:red",
               color="tab:red", alpha=0.45, label="gap")
        # the dashed diagonal is perfect calibration
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set(xlabel="confidence", title=f"{name} (ECE {r['ece']:.4f})")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set(ylabel="accuracy")
    axes[0].set(xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    fig_path = os.path.join(args.out_dir, "fig_c2_reliability_fmnist.png")
    fig.savefig(fig_path, dpi=150)
    print("figure:", fig_path)

    # the JSON keeps the full per-bin table for the report
    with open(os.path.join(args.out_dir, "calibration.json"), "w") as f:
        json.dump({"bins": BINS, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
