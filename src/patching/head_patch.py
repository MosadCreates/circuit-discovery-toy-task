"""Restore each attention head's clean output into a corrupted run."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.patching.patcher import patcher_from_context
from src.patching.plots import bar_with_interval
from src.utils.context import context_from_args


def main(ctx):
    patcher = patcher_from_context(ctx)
    rec = patcher.recovery(patcher.each_head(), n_boot=ctx.settings["n_boot"])
    for h, (v, lo, hi) in enumerate(zip(rec.value, rec.low, rec.high)):
        print(f"  Head {h}: {v:.1%}  [{lo:.1%}, {hi:.1%}]")
    ctx.save_json("head_patch", {"settings": ctx.settings, "head_recovery": rec.as_dict()})
    ctx.save_figure(bar_with_interval(rec, [f"H{h}" for h in range(len(rec.value))],
                                      "Recovery from patching one head"), "head_patch")


if __name__ == "__main__":
    main(context_from_args("configs/patching/default.yaml", __doc__))
