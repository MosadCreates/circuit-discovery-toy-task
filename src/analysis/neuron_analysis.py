"""Does each MLP neuron vary with a+b, or with a-b? Compared with untrained models."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.analysis.fourier import fourier_basis, fourier_transform_2d, sum_and_difference_energy
from src.patching.patcher import EQ, NEURONS
from src.utils.context import context_from_args


@torch.no_grad()
def neuron_grids(model, inputs, p):
    """Activation of every neuron at '=' for every (a, b). Shape [neurons, p, p]."""
    _, cache = model.run_with_cache(inputs, names_filter=NEURONS)
    return cache[NEURONS][:, EQ].reshape(p, p, -1).permute(2, 0, 1)


def summarise(grids):
    plus, minus = (e.sum(1) for e in sum_and_difference_energy(grids))
    active = grids.flatten(1).std(1) > 1e-6
    return {"n_active_neurons": int(active.sum()),
            "mean_sum_share": plus[active].mean().item(),
            "mean_difference_share": minus[active].mean().item(),
            "sum_share_by_neuron": plus.tolist(),
            "difference_share_by_neuron": minus.tolist()}


def main(ctx, n_show=8):
    inputs, _ = ctx.all_pairs()
    grids = neuron_grids(ctx.model, inputs, ctx.p)
    trained = summarise(grids)
    untrained = [summarise(neuron_grids(m, inputs, ctx.p)) for m in ctx.untrained_models()]
    for key in ("mean_sum_share", "mean_difference_share"):
        print(f"  {key}: {trained[key]:.1%} "
              f"(untrained {np.mean([u[key] for u in untrained]):.1%})")
    keep = ("n_active_neurons", "mean_sum_share", "mean_difference_share")
    ctx.save_json("neuron_fourier", {"trained": trained,
                                     "untrained": [{k: u[k] for k in keep} for u in untrained]})

    basis, _ = fourier_basis(ctx.p, grids.device)
    top = np.argsort(trained["sum_share_by_neuron"])[::-1][:n_show]
    fig, axes = plt.subplots(2, n_show // 2, figsize=(2.6 * n_show // 2 + 2, 7))
    for ax, n in zip(axes.flat, top):
        spectrum = fourier_transform_2d(grids[n] - grids[n].mean(), basis).abs().cpu()
        ax.imshow(spectrum, cmap="viridis")
        ax.set(title=f"N{n}: a+b share {trained['sum_share_by_neuron'][n]:.0%}",
               xlabel="b component", ylabel="a component")
    fig.suptitle("2D Fourier components (mean removed), neurons with most a+b energy")
    ctx.save_figure(fig, "neuron_fourier")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
