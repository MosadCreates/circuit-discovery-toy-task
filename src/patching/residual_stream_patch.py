"""Restore the clean residual stream at each stage and position.

This is a check on the code, not evidence about the model. When only a is corrupted, the 0% and
100% cells follow from the one-layer architecture and hold for an untrained model as well.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import torch

from src.patching.patcher import patcher_from_context
from src.utils.context import context_from_args

STAGES = ("hook_resid_pre", "hook_resid_mid", "hook_resid_post")


def main(ctx):
    patcher = patcher_from_context(ctx)
    patched = torch.stack([patcher.run([patcher.restore(f"blocks.0.{s}", position=pos)])
                           for s in STAGES for pos in range(3)])
    rec = patcher.recovery(patched, n_boot=ctx.settings["n_boot"])
    grid = 100 * rec.value.reshape(3, 3)
    ctx.save_json("residual_stream_patch", {"settings": ctx.settings, "stages": STAGES,
                                            "recovery_by_stage_then_position": rec.as_dict()})
    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(grid, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(3), ["a", "b", "="])
    ax.set_yticks(range(3), STAGES)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{grid[i, j]:.0f}%", ha="center", va="center",
                    color="black" if grid[i, j] > 60 else "white")
    ax.set_title("Residual stream patching (sanity check)")
    fig.colorbar(image, label="Recovery (%)")
    ctx.save_figure(fig, "residual_stream_patch")


if __name__ == "__main__":
    main(context_from_args("configs/patching/default.yaml", __doc__))
