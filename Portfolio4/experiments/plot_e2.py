"""Week-2 gap diagnostics figure.

Top row: batch 32, lr 1e-3 — AdamW vs C-AdamW (rescaled mask) vs the
mask-only variant (alpha = 1) vs the paper's Alg-2 rescale.
Bottom row: batch-size sweep at lr 1e-3 — AdamW vs C-AdamW at batch 32/128/512.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

E1_DIR = os.path.join("outputs", "e1_fashion_mnist")
E2_DIR = os.path.join("outputs", "e2_diagnostics")

LABELS = {
    "adamw": "AdamW",
    "c-adamw": "C-AdamW",
    "c-adamw-maskonly": "C-AdamW (mask only)",
    "c-adamw-alg2": "C-AdamW (Alg-2 rescale)",
}
COLORS = {
    "adamw": "tab:blue",
    "c-adamw": "tab:orange",
    "c-adamw-maskonly": "tab:green",
    "c-adamw-alg2": "tab:red",
}


def load_run(run_dir):
    """Read one run's steps.csv and summary.json."""
    steps = np.genfromtxt(os.path.join(run_dir, "steps.csv"), delimiter=",", names=True)
    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    return steps, summary


def rolling(x, window):
    """Rolling mean over `window` steps; a shorter array passes through unchanged."""
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def main():
    """Draw the two-row diagnostics figure and print the summary table."""
    # batch-32 runs: e1 headline pair + the two diagnostic variants
    b32 = {}
    for opt in ["adamw", "c-adamw"]:
        b32[opt], _ = load_run(os.path.join(E1_DIR, opt, "seed42"))
    for opt in ["c-adamw-maskonly", "c-adamw-alg2"]:
        b32[opt], _ = load_run(os.path.join(E2_DIR, opt, "seed42"))

    # batch sweep at lr 1e-3
    sweep = {}
    for batch, src in [(32, E1_DIR), (128, os.path.join(E2_DIR, "batch128")),
                       (512, os.path.join(E2_DIR, "batch512"))]:
        for opt in ["adamw", "c-adamw"]:
            sweep[(opt, batch)], _ = load_run(os.path.join(src, opt, "seed42"))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))

    for opt, steps in b32.items():
        smooth = rolling(steps["train_loss"], 500)
        axes[0, 0].plot(steps["step"][: len(smooth)], smooth,
                        color=COLORS[opt], label=LABELS[opt], lw=1.5)
        frac = rolling(steps["active_fraction"], 500)
        axes[0, 1].plot(steps["step"][: len(frac)], frac,
                        color=COLORS[opt], label=LABELS[opt], lw=1.5)

    axes[0, 0].set(xlabel="step", ylabel="training loss",
                   title="Batch 32, lr 1e-3: rescale rules")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(xlabel="step", ylabel="active fraction", ylim=(0, 1),
                   title="Active fraction, batch 32")

    # bottom row: colour encodes the batch size, solid vs dashed the optimizer
    sweep_colors = {32: "tab:blue", 128: "tab:green", 512: "tab:red"}
    for (opt, batch), steps in sweep.items():
        style = "-" if opt == "adamw" else "--"
        smooth = rolling(steps["train_loss"], 500)
        axes[1, 0].plot(steps["step"][: len(smooth)], smooth, style,
                        color=sweep_colors[batch],
                        label=f"{LABELS[opt]} b={batch}", lw=1.3)
        frac = rolling(steps["active_fraction"], 500)
        axes[1, 1].plot(steps["step"][: len(frac)], frac, style,
                        color=sweep_colors[batch],
                        label=f"{LABELS[opt]} b={batch}", lw=1.3)

    axes[1, 0].set(xlabel="step", ylabel="training loss",
                   title="Batch-size sweep, lr 1e-3 (dashed = C-AdamW)")
    axes[1, 0].legend(fontsize=7, ncol=2)
    axes[1, 1].set(xlabel="step", ylabel="active fraction", ylim=(0, 1),
                   title="Active fraction across batch sizes")
    axes[1, 1].legend(fontsize=7, ncol=2)

    fig.tight_layout()
    out = os.path.join(E2_DIR, "fig_e2_diagnostics.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")

    # console summary over every diagnostic run that exists on disk
    # AI-generated - GLM 5.3 - start
    print(f"\n{'run':34s} {'final acc':>10s} {'best acc':>9s} {'active frac':>12s}")
    for opt in ["adamw", "c-adamw", "c-adamw-maskonly", "c-adamw-alg2"]:
        for src in [E1_DIR, E2_DIR]:
            run_dir = os.path.join(src, opt, "seed42")
            if not os.path.isdir(run_dir):
                continue
            _, s = load_run(run_dir)
            print(f"{LABELS[opt] + ' (b' + str(s['config']['batch_size']) + ')':34s} "
                  f"{s['final_test_acc']:10.4f} {s['best_test_acc']:9.4f} "
                  f"{s['mean_active_fraction']:12.3f}")
    for batch in [128, 512]:
        for opt in ["adamw", "c-adamw"]:
            _, s = load_run(os.path.join(E2_DIR, f"batch{batch}", opt, "seed42"))
            print(f"{LABELS[opt] + f' (b{batch})':34s} "
                  f"{s['final_test_acc']:10.4f} {s['best_test_acc']:9.4f} "
                  f"{s['mean_active_fraction']:12.3f}")
    # AI-generated - GLM 5.3 - end


if __name__ == "__main__":
    main()
