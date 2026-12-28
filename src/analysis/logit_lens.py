"""Accuracy and logit difference if the model stopped at each stage, over all inputs."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import torch

from src.patching.patcher import EQ, logit_diff
from src.utils.context import context_from_args
from src.utils.model import final_norm

STAGES = ("hook_resid_pre", "hook_resid_mid", "hook_resid_post")


@torch.no_grad()
def lens_logits(model, inputs):
    _, cache = model.run_with_cache(inputs)
    return {s: model.unembed(final_norm(model, cache[f"blocks.0.{s}"][:, EQ:EQ + 1]))[:, 0]
            for s in STAGES}


def main(ctx):
    inputs, labels = ctx.all_pairs()
    result = {s: {"accuracy": (z.argmax(-1) == labels).float().mean().item(),
                  "mean_logit_diff": logit_diff(z, labels, ctx.p).mean().item()}
              for s, z in lens_logits(ctx.model, inputs).items()}
    for stage, r in result.items():
        print(f"  {stage}: accuracy {r['accuracy']:.1%}, logit diff {r['mean_logit_diff']:.2f}")
    ctx.save_json("logit_lens", {"inputs": "all pairs (train and validation)", "stages": result})
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(STAGES, [100 * result[s]["accuracy"] for s in STAGES], "o-", color="steelblue")
    ax.set(ylabel="Accuracy on all inputs (%)", title="Logit lens")
    ctx.save_figure(fig, "logit_lens")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
