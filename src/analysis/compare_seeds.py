"""Summarise and plot several runs from their saved metrics. No model is loaded.

Runs must share every setting except the seed. A run is accepted only if its FINAL
validation accuracy reaches the threshold; a high point earlier in training does not count.
"""
import argparse
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from src.utils.runs import ROOT, RUNS_DIR, read_json, resolve_run, write_json

THRESHOLD = 0.99


def summarise_run(run_dir):
    info, metrics = read_json(run_dir / "run.json"), read_json(run_dir / "metrics.json")
    if info["status"] != "complete":
        raise ValueError(f"{run_dir.name} is not complete (status: {info['status']})")
    h, s = metrics["history"], metrics["summary"]
    reached = s["first_step_val_acc_99"]
    after = [] if reached is None else [a for t, a in zip(h["step"], h["val_acc"]) if t >= reached]
    return {
        "run": run_dir.name, "seed": info["seed"], "commit": info["git"]["commit"],
        "uncommitted_changes": info["git"]["uncommitted_changes"],
        "train_seconds": info["train_seconds"],
        "final_train_acc": s["final_train_acc"], "final_val_acc": s["final_val_acc"],
        "final_train_loss": s["final_train_loss"], "final_val_loss": s["final_val_loss"],
        "step_train_acc_99": s["first_step_train_acc_99"], "step_val_acc_99": reached,
        "min_val_acc_after_reaching_99": min(after) if after else None,
        "logged_steps_below_99_after_reaching": sum(a < THRESHOLD for a in after),
        "logged_steps_after_reaching": len(after),
        "accepted": s["final_val_acc"] >= THRESHOLD,
    }


def spread(values):
    if any(v is None for v in values):
        return None
    return {"mean": statistics.mean(values), "min": min(values), "max": max(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None}


def compare(runs, out_dir, runs_dir=RUNS_DIR):
    dirs = [resolve_run(r, runs_dir) for r in runs]
    configs = [yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) for d in dirs]
    seeds = [c.pop("seed") for c in configs]
    if any(c != configs[0] for c in configs) or len(set(seeds)) != len(seeds):
        raise ValueError("Runs must have different seeds and otherwise identical settings")

    rows = [summarise_run(d) for d in dirs]
    keys = ("final_train_acc", "final_val_acc", "final_val_loss", "step_train_acc_99",
            "step_val_acc_99")
    write_json(out_dir / "seeds.json", {
        "threshold": THRESHOLD, "shared_config": configs[0], "runs": rows,
        "n_accepted": sum(r["accepted"] for r in rows),
        "across_seeds": {k: spread([r[k] for r in rows]) for k in keys}})

    fig, axes = plt.subplots(2, len(dirs), figsize=(3.6 * len(dirs) + 1, 6.5), squeeze=False,
                             sharex=True, sharey="row", layout="constrained")
    for column, (d, row) in enumerate(zip(dirs, rows)):
        h = read_json(d / "metrics.json")["history"]
        steps = [s + 1 for s in h["step"]]  # shifted by one so step 0 fits on a log axis
        for ax, key in zip(axes[:, column], ("acc", "loss")):
            ax.plot(steps, h[f"train_{key}"], label="train", linewidth=1)
            ax.plot(steps, h[f"val_{key}"], label="validation", linewidth=1)
        axes[0, column].set_title(f"Seed {row['seed']}: final val {row['final_val_acc']:.2%}",
                                  fontsize=10)
        axes[1, column].set_xlabel("Optimiser updates + 1")
    axes[0, 0].set(ylabel="Accuracy", xscale="log")
    axes[1, 0].set(ylabel="Loss", yscale="log")
    axes[0, 0].legend()
    fig.savefig(out_dir / "seeds.png", dpi=150)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=str(ROOT / "results" / "seeds"))
    args = parser.parse_args()
    for r in compare(args.runs, Path(args.out)):
        print(f"seed {r['seed']}: final val {r['final_val_acc']:.4f}, train 99% at "
              f"{r['step_train_acc_99']}, val 99% at {r['step_val_acc_99']}, lowest after "
              f"{r['min_val_acc_after_reaching_99']}, accepted {r['accepted']}")
