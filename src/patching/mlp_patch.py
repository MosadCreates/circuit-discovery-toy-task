"""Restore each MLP neuron's clean activation, and the whole MLP output."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt

from src.patching.patcher import patcher_from_context
from src.utils.context import context_from_args


def main(ctx, top_k=20):
    patcher = patcher_from_context(ctx)
    n_boot = ctx.settings["n_boot"]
    whole = patcher.recovery(patcher.run([patcher.restore("blocks.0.hook_mlp_out")]),
                             n_boot=n_boot)
    neurons = patcher.recovery(patcher.each_neuron(), n_boot=n_boot)
    top = neurons.value.argsort(descending=True)[:top_k]
    print(f"  Whole MLP: {whole.value[0]:.1%}  [{whole.low[0]:.1%}, {whole.high[0]:.1%}]")
    print(f"  Largest single neuron: {neurons.value.max():.1%}")
    ctx.save_json("mlp_patch", {"settings": ctx.settings, "whole_mlp_recovery": whole.as_dict(),
                                "neuron_recovery": neurons.as_dict()})

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    left.hist(100 * neurons.value.numpy(), bins=50, color="steelblue")
    left.set(xlabel="Recovery (%)", ylabel="Number of neurons", title="All neurons")
    value, low, high = (100 * t[top] for t in (neurons.value, neurons.low, neurons.high))
    right.barh([f"N{i}" for i in top.tolist()], value,
               xerr=[(value - low).clamp(min=0), (high - value).clamp(min=0)], color="steelblue")
    right.invert_yaxis()
    right.set(xlabel="Recovery (%)", title=f"Top {len(top)} neurons, 95% intervals")
    ctx.save_figure(fig, "neuron_patch")


if __name__ == "__main__":
    main(context_from_args("configs/patching/default.yaml", __doc__))
