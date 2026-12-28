"""Measure a circuit by removing every head and neuron outside it.

Kept in every circuit: embeddings, biases, LayerNorm (if any) and the unembedding. "Size" counts only
heads and neurons. All ablation happens at '=', the only position that reaches the output.

zero: replace an output with 0.
mean: replace it with its average over a reference set of inputs, which removes information
      about a and b while staying closer to values the model normally sees.
"""
import torch

from src.patching.patcher import EQ, NEURONS, Z

MODES = ("zero", "mean")


@torch.no_grad()
def reference_means(model, inputs):
    """Average head and neuron outputs at '='. Use training inputs, not evaluation inputs."""
    _, cache = model.run_with_cache(inputs, names_filter=[Z, NEURONS])
    return {name: cache[name][:, EQ].mean(0) for name in (Z, NEURONS)}


def _ablate(name, keep, size, mode, means):
    keep = list(keep)
    if len(set(keep)) != len(keep) or any(not 0 <= i < size for i in keep):
        raise ValueError(f"Invalid component indices for {name}: {keep}")
    outside = [i for i in range(size) if i not in set(keep)]

    def hook(activation, hook):
        activation[:, EQ, outside] = 0.0 if mode == "zero" else means[name][outside]
        return activation
    return name, hook


@torch.no_grad()
def circuit_logits(model, inputs, heads, neurons, mode="zero", means=None):
    """Final logits when only `heads` and `neurons` are left working."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "mean" and means is None:
        raise ValueError("mean ablation needs reference_means(...)")
    hooks = [_ablate(Z, heads, model.cfg.n_heads, mode, means),
             _ablate(NEURONS, neurons, model.cfg.d_mlp, mode, means)]
    return model.run_with_hooks(inputs, fwd_hooks=hooks)[:, -1]


def circuit_accuracy(model, inputs, labels, heads, neurons, mode="zero", means=None):
    logits = circuit_logits(model, inputs, heads, neurons, mode, means)
    return (logits.argmax(-1) == labels).float().mean().item()
