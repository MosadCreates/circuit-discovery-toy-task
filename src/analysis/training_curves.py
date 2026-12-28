"""Plot loss and accuracy from a run's saved metrics.json. No model is loaded."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.runs import read_json, resolve_run


def main(run):
    run_dir = resolve_run(run)
    metrics = read_json(run_dir / "metrics.json")
    h, summary = metrics["history"], metrics["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ("loss", "acc")):
        ax.plot(h["step"], h[f"train_{key}"], label="train")
        ax.plot(h["step"], h[f"val_{key}"], label="validation")
        ax.set(xlabel="Optimiser updates", ylabel={"loss": "Loss", "acc": "Accuracy"}[key])
        ax.legend()
    axes[0].set_yscale("log")
    if summary["first_step_val_acc_99"] is not None:
        axes[1].axvline(summary["first_step_val_acc_99"], color="gray", linestyle=":")
    fig.suptitle(f"{run_dir.name}: final validation accuracy {summary['final_val_acc']:.1%}")
    fig.tight_layout()
    path = run_dir / "analysis" / "training_curves.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    main(parser.parse_args().run)
