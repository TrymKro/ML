"""E task: train the book's Fashion-MNIST MLP with AdamW or a cautious variant.

Writes per-step and per-epoch CSV logs plus a summary.json per run, in the
same format the CIFAR-10 notebook uses, so figures and tables can be built
from either pipeline the same way.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

# make the repo root importable so coptim/ and the experiments helpers resolve
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import (
    MLP,
    active_fraction,
    build_optimizer,
    load_fashion_mnist,
    set_seed,
    steps_to_target,
)

# target batch losses (500-step rolling mean) for the steps-to-target metric
TARGET_LOSSES = [0.40, 0.35, 0.30, 0.25, 0.20]


def evaluate(model, loader, device) -> float:
    """Top-1 accuracy of the model on a loader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total


def main():
    """Train one run from the CLI config and log it to --out-dir."""
    # AI-generated - Google gemini - start (stame as Portfolio4/experiments/calibration_cifar.py)
    ap = argparse.ArgumentParser(description="E task: AdamW vs C-AdamW on Fashion-MNIST (MLP, chapter 10)")
    ap.add_argument("--optimizer", required=True,
                    choices=["adamw", "c-adamw", "c-adamw-maskonly", "c-adamw-alg2"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=os.path.join("outputs", "e1_fashion_mnist"))
    args = ap.parse_args()
    # AI-generated - Google gemini - end

    # seed everything BEFORE data/model/optimizer exist, so the data order,
    # init and first steps are all reproducible
    set_seed(args.seed)
    device = torch.device(args.device)
    train_loader, test_loader = load_fashion_mnist(args.batch_size)
    model = MLP().to(device)
    # identical hyperparameters for both optimizers: the cautious mask is
    # the only intended difference
    opt = build_optimizer(args.optimizer, model.parameters(), args.lr, args.weight_decay, args.eps)
    loss_fn = nn.CrossEntropyLoss()

    # runs land in out_dir/<optimizer>/seed<N> so nothing overwrites anything
    run_dir = os.path.join(args.out_dir, args.optimizer, f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    step = 0
    all_losses = []
    t_start = time.perf_counter()
    # Method advised by AI - Google gemini
    with open(os.path.join(run_dir, "steps.csv"), "w", newline="") as fs, open(
        os.path.join(run_dir, "epochs.csv"), "w", newline=""
    ) as fe:
        # one row per optimizer step and one per epoch; the plots and the
        # summary read these back afterwards
        ws = csv.writer(fs)
        ws.writerow(["step", "epoch", "train_loss", "active_fraction"])
        we = csv.writer(fe)
        we.writerow(["epoch", "train_loss", "test_acc", "active_fraction", "lr", "epoch_time_s"])
        for epoch in range(args.epochs):
            model.train()
            losses, fracs = [], []  # per-epoch means for the epoch log
            t_epoch = time.perf_counter()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                step += 1
                losses.append(loss.item())
                # the full history feeds the steps-to-target metric later
                all_losses.append(loss.item())
                # logged after opt.step(), so the momentum buffer has already
                # absorbed this batch's gradient
                fracs.append(active_fraction(opt))
                ws.writerow([step, epoch, f"{losses[-1]:.6f}", f"{fracs[-1]:.4f}"])
            test_acc = evaluate(model, test_loader, device)
            epoch_time = time.perf_counter() - t_epoch
            we.writerow(
                [
                    epoch + 1,
                    f"{np.mean(losses):.6f}",
                    f"{test_acc:.4f}",
                    f"{np.mean(fracs):.4f}",
                    opt.param_groups[0]["lr"],
                    f"{epoch_time:.1f}",
                ]
            )
            print(
                f"epoch {epoch + 1:2d}  loss {np.mean(losses):.4f}  "
                f"test_acc {test_acc:.4f}  active {np.mean(fracs):.3f}  ({epoch_time:.0f}s)",
                flush=True,
            )

    # reread the epoch log so the summary matches what was written to disk
    epochs_rows = np.atleast_1d(
        np.genfromtxt(os.path.join(run_dir, "epochs.csv"), delimiter=",", names=True)
    )
    summary = {
        "config": vars(args),
        "final_test_acc": float(epochs_rows["test_acc"][-1]),
        "best_test_acc": float(epochs_rows["test_acc"].max()),
        "final_train_loss": float(np.mean(losses)),
        "mean_active_fraction": float(np.mean(fracs)),
        "steps_to_target": {str(t): s for t, s in steps_to_target(all_losses, TARGET_LOSSES).items()},
        "total_time_s": round(time.perf_counter() - t_start, 1),
        "device": str(device),
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    # the uncertainty task needs the trained weights afterwards
    torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint.pt"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
