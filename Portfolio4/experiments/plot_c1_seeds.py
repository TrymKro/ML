"""CIFAR-10 five-seed figure: mean across seeds, shaded +-1 standard deviation."""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join("outputs", "c1_cifar10")
SEEDS = [42, 43, 44, 45, 46]
LABELS = {"adamw": "AdamW", "c-adamw": "C-AdamW"}
COLORS = {"adamw": "tab:blue", "c-adamw": "tab:orange"}


def load_seed(opt, seed):
    """Read the per-seed steps/epochs logs for one optimizer."""
    rd = os.path.join(OUT_DIR, opt, f"seed{seed}")
    steps = np.genfromtxt(os.path.join(rd, "steps.csv"), delimiter=",", names=True)
    epochs = np.genfromtxt(os.path.join(rd, "epochs.csv"), delimiter=",", names=True)
    return steps, epochs


def rolling(x, window):
    """Rolling mean over `window` steps; a shorter array passes through unchanged."""
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def main():
    """Plot five-seed mean with +-1 sd bands for loss, accuracy and mask statistic."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for opt in LABELS:
        color = COLORS[opt]
        # stack the per-seed curves, then take mean/sd across seeds
        smooths, fracs, accs = [], [], []
        for seed in SEEDS:
            steps, epochs = load_seed(opt, seed)
            smooths.append(rolling(steps["train_loss"], 500))
            fracs.append(rolling(steps["active_fraction"], 500))
            accs.append(np.atleast_1d(epochs["test_acc"]))
        # mean and sd across the five seeds at every step / epoch
        loss_mean, loss_sd = np.mean(smooths, 0), np.std(smooths, 0)
        frac_mean, frac_sd = np.mean(fracs, 0), np.std(fracs, 0)
        acc_mean, acc_sd = np.mean(accs, 0), np.std(accs, 0)
        steps_axis = np.arange(len(loss_mean)) + 499  # first valid rolling index

        # line = seed mean, shaded band = +-1 sd
        axes[0].plot(steps_axis, loss_mean, color=color, label=LABELS[opt])
        axes[0].fill_between(steps_axis, loss_mean - loss_sd, loss_mean + loss_sd,
                             color=color, alpha=0.2)
        # accuracy is logged per epoch (1..20), not per step
        axes[1].plot(np.arange(1, 21), acc_mean, color=color, label=LABELS[opt])
        axes[1].fill_between(np.arange(1, 21), acc_mean - acc_sd, acc_mean + acc_sd,
                             color=color, alpha=0.2)
        axes[2].plot(steps_axis, frac_mean, color=color, label=LABELS[opt])
        axes[2].fill_between(steps_axis, frac_mean - frac_sd, frac_mean + frac_sd,
                             color=color, alpha=0.2)

    axes[0].set(xlabel="step", ylabel="training loss",
                title="Training loss (500-step rolling mean)")
    axes[0].legend()
    axes[1].set(xlabel="epoch", ylabel="test accuracy", title="Test accuracy per epoch")
    axes[2].set(xlabel="step", ylabel="active fraction",
                title="Momentum-gradient agreement")
    axes[2].set_ylim(0, 1)
    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig_c1_cifar10.png")
    fig.savefig(fig_path, dpi=150)
    print("figure:", fig_path)


if __name__ == "__main__":
    main()
