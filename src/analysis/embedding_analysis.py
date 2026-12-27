"""Fourier concentration of the embedding and unembedding, against untrained models."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import numpy as np

from src.analysis.fourier import top_frequency_share
from src.utils.context import context_from_args


def token_weights(model, p):
    """Both matrices as [d_model, p], indexed by number token (the '=' token is left out)."""
    return {"embedding": model.embed.W_E.detach()[:p].T,
            "unembedding": model.unembed.W_U.detach()[:, :p]}


def main(ctx):
    trained = {k: top_frequency_share(w) for k, w in token_weights(ctx.model, ctx.p).items()}
    baselines = [token_weights(m, ctx.p) for m in ctx.untrained_models()]
    result = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, (name, spectrum) in zip(axes, trained.items()):
        untrained = [top_frequency_share(b[name]) for b in baselines]
        result[name] = {"trained": spectrum, "untrained": untrained}
        for k, share in spectrum["top_k_share"].items():
            base = np.mean([u["top_k_share"][k] for u in untrained])
            print(f"  {name}: top-{k} of {spectrum['n_frequencies']} frequencies = "
                  f"{share:.1%} (untrained {base:.1%})")
        k = np.arange(1, spectrum["n_frequencies"] + 1)
        ax.bar(k, spectrum["energy_share_by_frequency"], color="steelblue", label="trained")
        ax.plot(k, np.mean([u["energy_share_by_frequency"] for u in untrained], axis=0),
                color="black", linewidth=1, label="untrained (mean of 5)")
        ax.set(xlabel="Frequency k", ylabel="Share of energy", title=name.capitalize())
        ax.legend()
    ctx.save_json("weight_spectra", result)
    ctx.save_figure(fig, "weight_spectra")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
