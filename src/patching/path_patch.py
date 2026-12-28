"""Split each head's effect into its direct path to the logits and its path via the MLP.

direct:   the head's clean output reaches the logits, while the MLP output stays corrupted
via MLP:  the MLP sees the head's clean output, while the head's own output stays corrupted
total:    both at once, identical to head patching

The MLP (and LayerNorm, if the model has it) is nonlinear, so direct + via MLP need not equal total.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.patching.patcher import EQ, Z, patcher_from_context
from src.utils.context import context_from_args

MLP_OUT = "blocks.0.hook_mlp_out"


def set_mlp_output(value):
    def hook(activation, hook):
        activation[:, EQ] = value
        return activation
    return MLP_OUT, hook


def head_paths(patcher, head):
    """Metric per pair for the (direct, via MLP, total) paths of one head."""
    restore = patcher.restore(Z, [head])
    recorded = {}

    def record(activation, hook):
        recorded["mlp"] = activation[:, EQ].clone()

    total = patcher.run([restore, (MLP_OUT, record)])
    direct = patcher.run([restore, set_mlp_output(patcher.corrupted_cache[MLP_OUT][:, EQ])])
    via_mlp = patcher.run([set_mlp_output(recorded["mlp"])])
    return torch.stack([direct, via_mlp, total])


def main(ctx):
    patcher = patcher_from_context(ctx)
    heads = [patcher.recovery(head_paths(patcher, h), n_boot=ctx.settings["n_boot"])
             for h in range(ctx.cfg["n_heads"])]
    names = ("direct", "via_mlp", "total")
    for h, rec in enumerate(heads):
        print(f"  Head {h}: " + ", ".join(f"{n} {v:.1%}" for n, v in zip(names, rec.value)))
    ctx.save_json("path_patch", {"settings": ctx.settings, "paths": names,
                                 "heads": [rec.as_dict() for rec in heads]})

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(heads))
    for i, name in enumerate(names):
        value, low, high = (np.array([100 * getattr(r, k)[i] for r in heads])
                            for k in ("value", "low", "high"))
        ax.bar(x + 0.27 * (i - 1), value, 0.27, label=name.replace("_", " "), capsize=3,
               yerr=np.clip([value - low, high - value], 0, None))
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xticks(x, [f"H{h}" for h in x])
    ax.set(ylabel="Recovery (%)", title="Head effect by path, 95% intervals")
    ax.legend()
    ctx.save_figure(fig, "path_patch")


if __name__ == "__main__":
    main(context_from_args("configs/patching/default.yaml", __doc__))
