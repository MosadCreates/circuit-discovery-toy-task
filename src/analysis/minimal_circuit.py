"""Accuracy as components are added to a circuit, with everything else ablated.

Components are ranked on training inputs and evaluated on held-out validation inputs.
Every head count is evaluated, so "2 heads + 15 neurons" means exactly that.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt

from src.circuit.ablation import MODES, circuit_accuracy, reference_means
from src.patching.patcher import ActivationPatcher, sample_pairs
from src.utils.context import context_from_args


def neuron_counts(d_mlp):
    """0-20 in steps of 5, then about 1.4x apart, always including all neurons."""
    counts, n = [0, 5, 10, 15, 20], 20
    while n < d_mlp:
        n = max(n + 1, round(n * 1.4))
        counts.append(n)
    return sorted({min(c, d_mlp) for c in counts})


def main(ctx):
    s = ctx.settings
    (train_x, train_y), (val_x, val_y) = ctx.split()
    patcher = ActivationPatcher(ctx.model, ctx.p,
                                *sample_pairs(train_x, train_y, s["n_rank_pairs"], s["seed"]),
                                strategy=s["corruption"], seed=s["seed"])
    # The denominator is shared, so ranking by mean patched metric is ranking by recovery.
    heads = patcher.each_head().mean(1).argsort(descending=True).tolist()
    neurons = patcher.each_neuron().mean(1).argsort(descending=True).tolist()
    means = reference_means(ctx.model, train_x)

    all_heads, all_neurons = range(ctx.cfg["n_heads"]), range(ctx.cfg["d_mlp"])
    full = circuit_accuracy(ctx.model, val_x, val_y, all_heads, all_neurons)
    constant = (val_y.bincount().max() / len(val_y)).item()
    rows = [{"mode": mode, "n_heads": h, "n_neurons": n,
             "val_acc": circuit_accuracy(ctx.model, val_x, val_y, heads[:h], neurons[:n],
                                         mode, means)}
            for mode in MODES for h in range(len(heads) + 1) for n in neuron_counts(len(neurons))]
    print(f"  Full model {full:.1%}; best constant answer {constant:.1%}")
    for r in rows:
        if r["n_heads"] == min(2, len(heads)) and r["n_neurons"] == 15:
            print(f"  {r['n_heads']} heads + 15 neurons, {r['mode']} ablation: {r['val_acc']:.1%}")
    ctx.save_json("minimal_circuit", {
        "settings": s, "ranked_on": "train", "evaluated_on": "validation",
        "n_eval": len(val_y), "full_val_acc": full, "best_constant_val_acc": constant,
        "head_order": heads, "neuron_order": neurons, "results": rows})

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, mode in zip(axes, MODES):
        for h in range(len(heads) + 1):
            points = [r for r in rows if r["mode"] == mode and r["n_heads"] == h]
            ax.plot([r["n_neurons"] for r in points], [100 * r["val_acc"] for r in points],
                    "o-", markersize=3, label=f"{h} heads kept")
        ax.axhline(100 * full, color="black", linestyle="--", label="full model")
        ax.set_xscale("symlog", linthresh=20)
        ax.set(xlabel="Neurons kept", title=f"{mode} ablation of everything else")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].legend()
    ctx.save_figure(fig, "minimal_circuit")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
