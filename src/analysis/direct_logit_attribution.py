"""Split the logit difference exactly into per-component contributions, over all inputs.

Without LayerNorm the logits are a plain sum over components. With it, the final LayerNorm
divides by a scale that depends on the input; holding that scale at its actual value makes the
rest linear. Either way contributions add up exactly (checked below). This does not show what
would happen if a component were removed; patching and ablation do that.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import torch

from src.patching.patcher import EQ, Z, logit_diff
from src.utils.context import context_from_args


@torch.no_grad()
def attribution(model, inputs, labels, p):
    """Return (names, contributions [components, inputs], actual logit difference)."""
    logits, cache = model.run_with_cache(inputs)
    attn = model.blocks[0].attn
    has_norm = model.cfg.normalization_type is not None
    head_out = torch.einsum("nhd,hdm->hnm", cache[Z][:, EQ], attn.W_O)
    parts = {"'=' embedding": cache["blocks.0.hook_resid_pre"][:, EQ],
             **{f"Head {h}": out for h, out in enumerate(head_out)},
             "MLP": cache["blocks.0.hook_mlp_out"][:, EQ]}

    U = model.unembed.W_U[:, :p]
    direction = (U * p - U.sum(1, keepdim=True)) / (p - 1)  # correct minus mean incorrect
    direction = direction[:, labels].T

    def project(x):
        if has_norm:
            scale = cache["ln_final.hook_scale"][:, EQ]
            x = (x - x.mean(-1, keepdim=True)) / scale * model.ln_final.w
        return (x * direction).sum(-1)

    b_U = model.unembed.b_U[:p]
    bias = project(attn.b_O.expand_as(direction)) + ((b_U * p - b_U.sum()) / (p - 1))[labels]
    if has_norm:
        bias = bias + (model.ln_final.b * direction).sum(-1)
    contributions = torch.stack([*(project(x) for x in parts.values()), bias])
    return [*parts, "Biases"], contributions, logit_diff(logits[:, -1], labels, p)


def main(ctx):
    names, parts, actual = attribution(ctx.model, *ctx.all_pairs(), ctx.p)
    error = (parts.sum(0) - actual).abs().max().item()
    if error > 1e-2 * actual.abs().max().item():
        raise RuntimeError(f"Contributions do not add up to the logit difference (off by {error})")
    mean = parts.mean(1).tolist()
    for name, value in zip(names, mean):
        print(f"  {name}: {value:+.3f}")
    ctx.save_json("direct_logit_attribution", {
        "components": names, "mean_contribution": mean,
        "mean_logit_diff": actual.mean().item(), "max_abs_sum_error": error})
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, mean, color="steelblue")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(ylabel="Mean contribution to logit difference", title="Direct logit attribution")
    ctx.save_figure(fig, "direct_logit_attribution")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
