"""Fourier view of each head's weights.

OV: which input frequency becomes which output frequency (W_E W_V W_O W_U).
QK: '=' is always the query here, so the attention score is one value per number token
    (query from '=', key from the token). Position and LayerNorm effects are left out.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import torch

from src.analysis.fourier import fourier_basis, fourier_transform_2d, frequency_energy
from src.utils.context import context_from_args


@torch.no_grad()
def head_maps(model, p):
    """Return OV [heads, input token, output token] and QK [heads, key token]."""
    attn = model.blocks[0].attn
    W_E, W_U = model.embed.W_E, model.unembed.W_U[:, :p]
    ov = torch.einsum("tm,hmd,hdn,nu->htu", W_E[:p], attn.W_V, attn.W_O, W_U)
    query = torch.einsum("m,hmd->hd", W_E[p] + model.pos_embed.W_pos[2], attn.W_Q)
    qk = torch.einsum("hd,hmd,tm->ht", query, attn.W_K, W_E[:p])
    return ov, qk


def main(ctx):
    ov, qk = head_maps(ctx.model, ctx.p)
    basis, _ = fourier_basis(ctx.p, ov.device)
    heads = []
    fig, axes = plt.subplots(2, len(ov), figsize=(4 * len(ov), 7), squeeze=False)
    for h in range(len(ov)):
        ov_energy, qk_energy = frequency_energy(ov[h].T)[1:], frequency_energy(qk[h])[1:]
        heads.append({"ov_input_energy_share": (ov_energy / ov_energy.sum()).tolist(),
                      "qk_key_energy_share": (qk_energy / qk_energy.sum()).tolist()})
        axes[0, h].imshow(fourier_transform_2d(ov[h], basis).abs().cpu(), cmap="viridis")
        axes[0, h].set(title=f"Head {h} OV", xlabel="Output component", ylabel="Input component")
        axes[1, h].bar(range(1, len(qk_energy) + 1), heads[h]["qk_key_energy_share"])
        axes[1, h].set(title=f"Head {h} QK", xlabel="Key frequency k", ylabel="Share of energy")
    ctx.save_json("head_weights", {"frequencies": list(range(1, len(qk_energy) + 1)),
                                   "heads": heads})
    ctx.save_figure(fig, "head_weights")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
