"""Batched activation patching on many (clean, corrupted) input pairs at once.

Metric: logit(correct) - mean logit(incorrect answers), at the '=' position.

Recovery = (mean patched - mean corrupted) / (mean clean - mean corrupted).
This is a ratio of means. Averaging per-pair ratios instead explodes whenever one
pair has a small denominator.

Only the '=' position is patched. With one layer, no other position's attention or MLP
output can reach the prediction.
"""
from dataclasses import dataclass

import torch

EQ = 2  # position of '=' in [a, b, =]
Z = "blocks.0.attn.hook_z"
NEURONS = "blocks.0.mlp.hook_post"
STRATEGIES = ("a", "b", "both")


def logit_diff(logits, labels, p):
    """Correct logit minus the mean of the p-1 incorrect answer logits. Shape [batch]."""
    answers = logits[:, :p]
    correct = answers.gather(1, labels[:, None])[:, 0]
    return correct - (answers.sum(1) - correct) / (p - 1)


def make_pairs(clean, p, strategy, generator):
    """Corrupt a, b, or both. The correct answer always changes, or recovery means nothing."""
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown corruption {strategy!r}; use one of {STRATEGIES}. 'symmetric' was removed "
            "because it keeps the answer, 'zero_ablation' because it changed nothing (for "
            "ablation use src/circuit/ablation.py).")
    n = len(clean)
    shift = torch.randint(1, p, (n,), generator=generator).to(clean.device)
    corrupted = clean.clone()
    if strategy == "both":
        new_b = torch.randint(0, p, (n,), generator=generator).to(clean.device)
        corrupted[:, 0] = (clean[:, 0] + clean[:, 1] + shift - new_b) % p
        corrupted[:, 1] = new_b
    else:
        column = 0 if strategy == "a" else 1
        corrupted[:, column] = (clean[:, column] + shift) % p
    return corrupted


@dataclass
class Recovery:
    """Point estimate and bootstrap interval for each component."""
    value: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor

    def as_dict(self):
        return {k: getattr(self, k).tolist() for k in ("value", "low", "high")}


def recovery(patched, clean, corrupted, n_boot=1000, seed=0, level=0.95):
    """Ratio of means with a percentile bootstrap over input pairs.

    patched: [components, pairs]; clean, corrupted: [pairs].
    The interval covers which inputs were sampled. It says nothing about training seeds.
    """
    patched, clean, corrupted = (t.double().cpu() for t in (patched, clean, corrupted))
    n = len(clean)
    gen = torch.Generator().manual_seed(seed)
    draws = torch.randint(0, n, (n_boot, n), generator=gen)
    weights = torch.zeros(n_boot, n, dtype=torch.double).scatter_add_(
        1, draws, torch.ones_like(draws, dtype=torch.double)) / n

    tail = (1 - level) / 2
    gap = clean - corrupted
    boot_gap = weights @ gap
    if gap.mean() <= 0 or boot_gap.quantile(tail) <= 0:
        raise ValueError(
            f"Mean clean-corrupted gap is {gap.mean():.4g} and not clearly positive, so recovery "
            "is undefined. The model may not solve the task, or the corruption does nothing.")
    change = patched - corrupted
    boot = (change @ weights.T) / boot_gap
    return Recovery(change.mean(1) / gap.mean(), boot.quantile(tail, dim=1),
                    boot.quantile(1 - tail, dim=1))


class ActivationPatcher:
    """Holds a batch of pairs and measures what restoring clean activations does."""

    def __init__(self, model, p, clean, labels, strategy="a", seed=0):
        self.model, self.p, self.clean, self.labels = model, p, clean, labels
        generator = torch.Generator().manual_seed(seed)
        self.corrupted = make_pairs(clean, p, strategy, generator)
        self.clean_diff, self.clean_cache = self._cache(self.clean)
        self.corrupted_diff, self.corrupted_cache = self._cache(self.corrupted)

    @torch.no_grad()
    def _cache(self, tokens):
        logits, cache = self.model.run_with_cache(tokens)
        return logit_diff(logits[:, -1], self.labels, self.p), cache

    @torch.no_grad()
    def run(self, hooks):
        """Run the corrupted inputs with hooks; return the metric per pair."""
        logits = self.model.run_with_hooks(self.corrupted, fwd_hooks=hooks)
        return logit_diff(logits[:, -1], self.labels, self.p)

    def restore(self, name, index=slice(None), position=EQ):
        """Hook copying clean values into one activation (optionally some heads/neurons)."""
        def hook(activation, hook):
            activation[:, position, index] = self.clean_cache[name][:, position, index]
            return activation
        return name, hook

    def patch(self, heads=(), neurons=()):
        """Patch a set of heads and neurons together."""
        hooks = []
        if len(heads):
            hooks.append(self.restore(Z, list(heads)))
        if len(neurons):
            hooks.append(self.restore(NEURONS, list(neurons)))
        return self.run(hooks)

    def each_head(self):
        return torch.stack([self.patch(heads=[h]) for h in range(self.model.cfg.n_heads)])

    def each_neuron(self):
        return torch.stack([self.patch(neurons=[n]) for n in range(self.model.cfg.d_mlp)])

    def recovery(self, patched, **kwargs):
        patched = patched if patched.ndim == 2 else patched[None]
        return recovery(patched, self.clean_diff, self.corrupted_diff, **kwargs)


def sample_pairs(inputs, labels, n, seed):
    """Choose up to n distinct inputs, reproducibly."""
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(seed))[:n]
    return inputs[order.to(inputs.device)], labels[order.to(labels.device)]


def patcher_from_context(ctx):
    """Patcher on inputs drawn from all p^2 pairs, using the patching YAML's settings."""
    s = ctx.settings
    clean, labels = sample_pairs(*ctx.all_pairs(), s["n_pairs"], s["seed"])
    return ActivationPatcher(ctx.model, ctx.p, clean, labels, s["corruption"], s["seed"])
