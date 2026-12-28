"""Does the model depend on its strongest embedding frequencies? (Test 2 in the plan.)

Key frequencies come from the weights alone. They are removed from the embedding of a and b, and
the rest of the model runs normally. Controls: the same number of random other frequencies, and
shrinking the whole embedding to the same energy without removing any frequency in particular.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.analysis.fourier import fourier_basis, frequency_energy
from src.utils.context import context_from_args


def key_frequencies(weights, energy_share):
    """Smallest set of frequencies holding `energy_share` of non-constant energy in [d, p]."""
    energy = frequency_energy(weights)[1:]
    order = energy.argsort(descending=True)
    share = energy[order].cumsum(0) / energy.sum()
    n = int((share < energy_share).sum()) + 1
    return (order[:n] + 1).tolist(), share[n - 1].item()


def part(x, freqs):
    """The part of x [p, ...] made of these frequencies along its first dimension."""
    basis, row_freq = fourier_basis(x.shape[0], x.device, torch.float64)
    rows = basis[torch.isin(row_freq, torch.tensor(freqs, device=x.device, dtype=torch.long))]
    return (rows.T @ (rows @ x.double().flatten(1))).reshape(x.shape).to(x.dtype)


@torch.no_grad()
def logits_with_embedding(model, inputs, number_embedding):
    """Run the model with the p number tokens' embeddings replaced. '=' keeps its own."""
    table = torch.cat([number_embedding, model.embed.W_E[len(number_embedding):]])
    return model.run_with_hooks(
        inputs, fwd_hooks=[("hook_embed", lambda act, hook: table[inputs])])[:, -1]


def sum_part(logits, inputs, freqs, p):
    """The part of all-pairs logits that depends only on a+b, at these frequencies."""
    s = (inputs[:, 0] + inputs[:, 1]) % p
    by_sum = torch.zeros(p, logits.shape[1], dtype=torch.float64, device=logits.device)
    by_sum.index_add_(0, s, logits.double())
    return part(by_sum / p, freqs)[s].to(logits.dtype)  # each sum occurs for exactly p pairs


def main(ctx):
    s, p = ctx.settings, ctx.p
    x, y = ctx.split()[1]
    W = ctx.model.embed.W_E.detach()[:p]
    constant = part(W, [0])
    key, key_share = key_frequencies(W.T, s["key_energy"])
    others = [k for k in range(1, (p + 1) // 2) if k not in key]

    def accuracy(embedding):
        return (logits_with_embedding(ctx.model, x, embedding).argmax(-1) == y).float().mean().item()

    rng = np.random.default_rng(s["seed"])
    can_draw = len(others) >= len(key)  # false only for tiny p
    random_sets = [sorted(rng.choice(others, len(key), replace=False).tolist())
                   for _ in range(s["n_random"])] if can_draw else []
    full = accuracy(W)
    embedding = {
        "full_val_acc": full,
        "remove_key": accuracy(W - part(W, key)),
        "remove_random": [accuracy(W - part(W, r)) for r in random_sets],
        "shrink_to_same_energy": accuracy(constant + (W - constant) * (1 - key_share) ** 0.5),
        "keep_only_key": accuracy(constant + part(W, key)),
        "keep_only_random": [accuracy(constant + part(W, r)) for r in random_sets],
        "remove_one": {str(k): accuracy(W - part(W, [k])) for k in key},
    }

    # The same frequencies, as functions of a+b, in the output. Needs every pair to project.
    pairs, labels = ctx.all_pairs()
    with torch.no_grad():
        logits = ctx.model(pairs)[:, -1]
    val = torch.zeros(p * p, dtype=torch.bool, device=x.device)
    val[x[:, 0] * p + x[:, 1]] = True

    def logit_accuracy(z):
        return (z[val].argmax(-1) == labels[val]).float().mean().item()

    mean = logits.mean(0, keepdim=True)
    output = {
        "remove_key": logit_accuracy(logits - sum_part(logits, pairs, key, p)),
        "remove_random": [logit_accuracy(logits - sum_part(logits, pairs, r, p))
                          for r in random_sets],
        "keep_only_key": logit_accuracy(mean + sum_part(logits, pairs, key, p)),
    }
    variance = (logits - mean).double().square().sum()
    output["variance_share_of_key"] = (
        sum_part(logits, pairs, key, p).double().square().sum() / variance).item()
    unembed_key, _ = key_frequencies(ctx.model.unembed.W_U.detach()[:, :p], s["key_energy"])

    print(f"  {len(key)} key frequencies {sorted(key)} hold {key_share:.1%} of embedding energy")
    print(f"  embedding: full {full:.1%}, key removed {embedding['remove_key']:.1%}, "
          f"shrunk {embedding['shrink_to_same_energy']:.1%}, "
          f"only key {embedding['keep_only_key']:.1%}")
    if random_sets:
        r = embedding["remove_random"]
        print(f"  random removed: mean {np.mean(r):.1%}, lowest {min(r):.1%}")
    ctx.save_json("frequency_ablation", {
        "settings": s, "evaluated_on": "validation", "n_eval": len(y),
        "chance": 1 / p, "n_frequencies": (p - 1) // 2, "key_frequencies": key,
        "key_energy_share": key_share, "unembedding_key_frequencies": unembed_key,
        "random_sets": random_sets, "embedding": embedding, "logits": output})

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = {"Full model": full, "Key removed": embedding["remove_key"],
            "Shrunk to\nsame energy": embedding["shrink_to_same_energy"],
            "Only key kept": embedding["keep_only_key"]}
    ax.bar(list(bars), [100 * v for v in bars.values()], color="steelblue")
    for name, key_ in (("Random\nremoved", "remove_random"), ("Only random\nkept", "keep_only_random")):
        if random_sets:
            v = 100 * np.array(embedding[key_])
            ax.bar(name, v.mean(), color="lightgray")
            ax.plot([name] * len(v), v, "k.", markersize=3, alpha=0.4)
    ax.set(ylabel="Validation accuracy (%)",
           title=f"Editing {len(key)} of {(p - 1) // 2} embedding frequencies")
    ctx.save_figure(fig, "frequency_ablation")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
