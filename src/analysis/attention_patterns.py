"""Attention from '=' over all p^2 inputs: averages, and how much it depends on the input."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import torch

from src.patching.patcher import EQ
from src.utils.context import context_from_args

PATTERN = "blocks.0.attn.hook_pattern"


@torch.no_grad()
def attention_from_eq(model, inputs):
    """[inputs, heads, position attended to]"""
    _, cache = model.run_with_cache(inputs, names_filter=PATTERN)
    return cache[PATTERN][:, :, EQ]


def main(ctx):
    p, heads = ctx.p, ctx.cfg["n_heads"]
    attn = attention_from_eq(ctx.model, ctx.all_pairs()[0]).cpu()
    stats = {"mean": attn.mean(0), "std": attn.std(0),
             "min": attn.amin(0), "max": attn.amax(0)}
    for h in range(heads):
        print(f"  Head {h}: " + ", ".join(
            f"{name} {stats['mean'][h, i]:.2f} (range {stats['min'][h, i]:.2f}"
            f"-{stats['max'][h, i]:.2f})" for i, name in enumerate("ab=")))
    ctx.save_json("attention", {"attended_position": ["a", "b", "="],
                                **{k: v.tolist() for k, v in stats.items()}})
    fig, axes = plt.subplots(1, heads, figsize=(4 * heads, 3.6), squeeze=False,
                             layout="constrained")
    for h, ax in enumerate(axes[0]):
        image = ax.imshow(attn[:, h, 0].reshape(p, p), vmin=0, vmax=1, cmap="viridis")
        ax.set(title=f"Head {h}: weight on a", xlabel="b", ylabel="a")
    fig.colorbar(image, ax=axes[0].tolist())
    ctx.save_figure(fig, "attention")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
