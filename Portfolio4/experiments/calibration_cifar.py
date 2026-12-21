"""C task, Dataset 2: calibration of the CIFAR-10 pair on the clean test
set and on CIFAR-10-C (all 15 corruptions at a fixed severity).

Needs the two trained checkpoints from the run matrix and the CIFAR-10-C
release (a folder of per-corruption .npy files plus labels.npy).
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calibration import BINS, calibration_stats

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
SEVERITY = 5  # report which severity is used; do not mix them silently


class BasicBlock(nn.Module):
    """Standard two-conv residual block with a projection shortcut when the
    input shape changes (stride or channel mismatch)."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        # two 3x3 convs, each followed by batch norm; ReLU only after the first
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        # identity shortcut when shapes match, 1x1 projection otherwise
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # residual add, then a final ReLU as in the standard block
        return torch.relu(out + self.shortcut(x))


class SmallResNet(nn.Module):
    """Same CIFAR-style ResNet-18 as the notebook that trained the runs."""

    def __init__(self, num_classes=10):
        super().__init__()
        # 3x3 stem, no max-pool: 32x32 images are already small
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # four stages of two blocks each; stages 2-4 halve the resolution
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        # global average pool leaves one value per channel, then the linear head
        return self.fc(torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1))


def logits_for(model, images, labels, device, batch_size=512):
    """Run the model over a normalized uint8 image stack once."""
    tfm = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    logits, ys = [], []
    for i in range(0, len(images), batch_size):
        # uint8 HWC stack -> float CHW in [0, 1] -> normalized, same as the
        # test transform used at training time
        x = torch.from_numpy(images[i:i + batch_size]).float().div_(255).permute(0, 3, 1, 2)
        x = tfm(x)
        logits.append(model(x.to(device)).cpu())
        ys.append(torch.from_numpy(labels[i:i + batch_size]))
    return torch.cat(logits), torch.cat(ys)


def load_c_corruption(corruption_dir, severity):
    """CIFAR-10-C: each .npy is (50000, 32, 32, 3), five stacked severities."""
    images = []
    for name in sorted(os.listdir(corruption_dir)):
        if name == "labels.npy" or not name.endswith(".npy"):
            continue
        arr = np.load(os.path.join(corruption_dir, name))
        # the file stacks all five severities; slice out the one we evaluate
        images.append((name[:-4], arr[(severity - 1) * 10000: severity * 10000]))
    labels = np.load(os.path.join(corruption_dir, "labels.npy"))[(severity - 1) * 10000: severity * 10000]
    return images, labels


def reliability_axis(ax, r, title):
    """Draw one reliability diagram: accuracy bars, confidence gap in red,
    and the perfect-calibration diagonal."""
    # AI-supported - GitHub Copilot
    edges = [b["lo"] for b in r["bins"]] + [r["bins"][-1]["hi"]]
    centers = [(b["lo"] + b["hi"]) / 2 for b in r["bins"]]
    # gap > 0 means the bin is overconfident (confidence above accuracy)
    gaps = [b["conf"] - b["acc"] if b["n"] else 0.0 for b in r["bins"]]
    ax.bar(centers, [b["acc"] for b in r["bins"]], width=1 / BINS,
           color="tab:blue", alpha=0.35, edgecolor="tab:blue")
    ax.bar(centers, gaps, bottom=[b["acc"] for b in r["bins"]], width=1 / BINS,
           color="tab:red", alpha=0.45, edgecolor="tab:red")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", title=title)


def main():
    """Evaluate both checkpoints on the clean test set and CIFAR-10-C, then
    save the numbers and the reliability diagrams."""
    # AI-generated - Google gemini - start
    ap = argparse.ArgumentParser(description="C task: CIFAR-10 calibration, clean + CIFAR-10-C")
    ap.add_argument("--adamw", required=True)
    ap.add_argument("--c-adamw", required=True)
    ap.add_argument("--corruption-dir", default=None,
                    help="folder with the CIFAR-10-C .npy files (skipped if missing)")
    ap.add_argument("--out-dir", default=os.path.join("outputs", "c3_uncertainty_cifar"))
    args = ap.parse_args()
    # AI-generated - Google gemini - end

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    tfm_test = transforms.Compose([transforms.ToTensor(),
                                   transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    test = datasets.CIFAR10("data", train=False, download=True, transform=tfm_test)
    test_loader = DataLoader(test, batch_size=512)

    results = {}
    models = {}
    # clean half: one eval pass over the CIFAR-10 test set per checkpoint
    for name, ckpt in [("adamw", args.adamw), ("c-adamw", args.c_adamw)]:
        model = SmallResNet().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        models[name] = model
        logits, ys = [], []
        with torch.no_grad():
            for x, y in test_loader:
                logits.append(model(x.to(device)).cpu())
                ys.append(y)
        results[name] = {"clean": calibration_stats(torch.cat(logits), torch.cat(ys))}

    # corrupted half: all 15 corruption types at the fixed severity
    if args.corruption_dir and os.path.isdir(args.corruption_dir):
        corruptions, labels = load_c_corruption(args.corruption_dir, SEVERITY)
        ys = torch.from_numpy(labels).long()
        for name, model in models.items():
            results[name]["c10c"] = {}
            for cname, images in corruptions:
                with torch.no_grad():
                    logits, _ = logits_for(model, images, labels, device)
                results[name]["c10c"][cname] = calibration_stats(logits, ys)
            # average over the 15 corruptions for the headline number
            per = results[name]["c10c"].values()
            results[name]["c10c_mean"] = {
                "ece": sum(p["ece"] for p in per) / len(per),
                "nll": sum(p["nll"] for p in per) / len(per),
                "acc": sum(p["acc"] for p in per) / len(per),
            }
    else:
        print("no CIFAR-10-C folder, clean-test half only")

    for name in results:
        c = results[name]["clean"]
        print(f"{name:8s} clean: acc {c['acc']:.4f} ECE {c['ece']:.4f} NLL {c['nll']:.4f}")
        if "c10c_mean" in results[name]:
            m = results[name]["c10c_mean"]
            print(f"{name:8s} C10C:  acc {m['acc']:.4f} ECE {m['ece']:.4f} NLL {m['nll']:.4f}")

    # reliability diagrams for the clean test set; the corrupted half lives
    # in the JSON only
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, name in zip(axes, ["adamw", "c-adamw"]):
        reliability_axis(ax, results[name]["clean"], f"{name} clean (ECE {results[name]['clean']['ece']:.4f})")
    axes[0].set_ylabel("accuracy")
    fig.tight_layout()
    fig_path = os.path.join(args.out_dir, "fig_c3_reliability_cifar.png")
    fig.savefig(fig_path, dpi=150)
    print("figure:", fig_path)

    with open(os.path.join(args.out_dir, "calibration_cifar.json"), "w") as f:
        json.dump({"severity": SEVERITY, "bins": BINS, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
