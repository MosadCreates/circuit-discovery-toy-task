"""Is there a small circuit? (Test 3 in audit/phase3_plan.md.)

Components are ranked, and the circuit size chosen, on training inputs only. The chosen circuit
is then scored on validation inputs, next to random circuits of the same size.
"""
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.circuit.ablation import MODES, circuit_logits, reference_means
from src.patching.patcher import EQ, NEURONS, ActivationPatcher, logit_diff, sample_pairs
from src.utils.context import context_from_args

OLD_CLAIM = (2, 15)  # heads, neurons


def neuron_counts(d_mlp, step):
    return sorted({*range(0, d_mlp, step), d_mlp})


def component_parameters(model):
    """Weights and biases belonging to one head and to one neuron."""
    a, m = model.blocks[0].attn, model.blocks[0].mlp
    head = sum(w[0].numel() for w in (a.W_Q, a.W_K, a.W_V, a.W_O, a.b_Q, a.b_K, a.b_V))
    return head, m.W_in[:, 0].numel() + m.W_out[0].numel() + 1


@torch.no_grad()
def live_neurons(model, inputs, threshold=0.01):
    """Neurons whose output varies by more than 1% of the most variable neuron's output."""
    _, cache = model.run_with_cache(inputs, names_filter=NEURONS)
    effect = cache[NEURONS][:, EQ].std(0) * model.blocks[0].mlp.W_out.norm(dim=1)
    return (effect > threshold * effect.max()).nonzero()[:, 0].tolist()


class Scorer:
    """Accuracy and mean logit difference of any circuit on one fixed set of inputs."""

    def __init__(self, model, inputs, labels, p, means):
        self.model, self.inputs, self.labels, self.p, self.means = model, inputs, labels, p, means
        self.heads, self.neurons = range(model.cfg.n_heads), range(model.cfg.d_mlp)

    def __call__(self, heads, neurons, mode):
        z = circuit_logits(self.model, self.inputs, heads, neurons, mode, self.means)
        return ((z.argmax(-1) == self.labels).float().mean().item(),
                logit_diff(z, self.labels, self.p).mean().item())

    def report(self, heads, neurons, mode):
        """Faithfulness and completeness as defined in the plan."""
        rest = ([h for h in self.heads if h not in set(heads)],
                [n for n in self.neurons if n not in set(neurons)])
        empty = self((), (), mode)[1]
        gap = self(self.heads, self.neurons, mode)[1] - empty
        acc, diff = self(heads, neurons, mode)
        rest_acc, rest_diff = self(*rest, mode)
        # If the circuit holds every head, "rest" has none, its output is constant
        # and completeness is always near 1.
        # Removing only the circuit's neurons stays informative.
        kept_acc, kept_diff = self(self.heads, rest[1], mode)
        return {"val_acc": acc, "faithfulness": (diff - empty) / gap,
                "rest_val_acc": rest_acc, "completeness": 1 - (rest_diff - empty) / gap,
                "neurons_removed_val_acc": kept_acc,
                "neuron_completeness": 1 - (kept_diff - empty) / gap}


def rankings(ctx, inputs, labels, means):
    """Heads and neurons, most important first, under both rankings."""
    s, model = ctx.settings, ctx.model
    patcher = ActivationPatcher(model, ctx.p,
                                *sample_pairs(inputs, labels, s["n_rank_pairs"], s["seed"]),
                                strategy=s["corruption"], seed=s["seed"])
    # The recovery denominator is shared, so ranking by the mean metric is ranking by recovery.
    patching = (patcher.each_head().mean(1), patcher.each_neuron().mean(1))

    score = Scorer(model, inputs, labels, ctx.p, means)
    without = lambda items, i: [j for j in items if j != i]
    ablation = (torch.tensor([-score(without(score.heads, h), score.neurons, "mean")[1]
                              for h in score.heads]),
                torch.tensor([-score(score.heads, without(score.neurons, n), "mean")[1]
                              for n in score.neurons]))
    return {name: tuple(v.argsort(descending=True).tolist() for v in pair)
            for name, pair in (("patching", patching), ("ablation", ablation))}


def summary(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "min": float(min(values)), "max": float(max(values))}


def against_random(score, heads, neurons, live, mode, n_random, rng):
    """Score one circuit and random circuits with the same numbers of heads and neurons.

    "random" draws from all neurons. "random_live" draws from live neurons only, which is much
    harder to beat when most neurons are dead.
    """
    real = score.report(heads, neurons, mode)
    result = dict(real)
    for name, pool in (("random", score.neurons), ("random_live", live)):
        size = min(len(neurons), len(pool))
        draws = [score.report(rng.choice(len(score.heads), len(heads), replace=False).tolist(),
                              rng.choice(pool, size, replace=False).tolist(), mode)
                 for _ in range(n_random)]
        result.update({
            name: {k: summary([d[k] for d in draws]) for k in real},
            f"{name}_val_acc": [d["val_acc"] for d in draws],
            f"n_{name}_beaten_on_accuracy": sum(d["val_acc"] < real["val_acc"] for d in draws)})
    return result


def main(ctx):
    s = ctx.settings
    (train_x, train_y), (val_x, val_y) = ctx.split()
    means = reference_means(ctx.model, train_x)
    on_train = Scorer(ctx.model, train_x, train_y, ctx.p, means)
    on_val = Scorer(ctx.model, val_x, val_y, ctx.p, means)
    live = live_neurons(ctx.model, train_x)
    print(f"  {len(live)} of {ctx.cfg['d_mlp']} neurons are live")
    orders = rankings(ctx, train_x, train_y, means)
    head_size, neuron_size = component_parameters(ctx.model)
    total = head_size * ctx.cfg["n_heads"] + neuron_size * ctx.cfg["d_mlp"]
    share = lambda h, n: (h * head_size + n * neuron_size) / total
    rng = np.random.default_rng(s["seed"])

    curves, circuits, old_claim = [], [], []
    for ranking, (heads, neurons) in orders.items():
        for mode in MODES:
            grid = [(h, n) for h in range(len(heads) + 1)
                    for n in neuron_counts(len(neurons), s["neuron_step"])]
            train_acc = {g: on_train(heads[:g[0]], neurons[:g[1]], mode)[0] for g in grid}
            curves += [{"ranking": ranking, "mode": mode, "n_heads": h, "n_neurons": n,
                        "train_acc": a, "val_acc": on_val(heads[:h], neurons[:n], mode)[0]}
                       for (h, n), a in train_acc.items()]
            reached = [g for g in grid if train_acc[g] >= s["target_accuracy"]]
            for target, found, rows in (
                    (min(reached, key=lambda g: share(*g)) if reached else None, True, circuits),
                    ((min(OLD_CLAIM[0], len(heads)), min(OLD_CLAIM[1], len(neurons))), False,
                     old_claim)):
                row = {"ranking": ranking, "mode": mode}
                if target is None:
                    rows.append({**row, "n_heads": None})
                    continue
                h, n = target
                result = against_random(on_val, heads[:h], neurons[:n], live, mode, s["n_random"],
                                        rng)
                rows.append({**row, "n_heads": h, "n_neurons": n, "parameter_share": share(h, n),
                             "heads": heads[:h], "neurons": neurons[:n], **result})
                print(f"  {'chosen' if found else 'old claim'} [{ranking}, {mode}]: {h} heads + "
                      f"{n} neurons ({share(h, n):.1%} of parameters): val {result['val_acc']:.1%}, "
                      f"random {result['random']['val_acc']['mean']:.1%}, random live "
                      f"{result['random_live']['val_acc']['mean']:.1%}, faithfulness "
                      f"{result['faithfulness']:.2f}, completeness {result['completeness']:.2f}")

    head_subsets = [{"mode": mode, "heads": list(h), "val_acc": on_val(h, on_val.neurons, mode)[0]}
                    for mode in MODES for size in range(len(on_val.heads) + 1)
                    for h in combinations(on_val.heads, size)]
    full = on_val(on_val.heads, on_val.neurons, "zero")[0]
    constant = (val_y.bincount().max() / len(val_y)).item()
    ctx.save_json("minimal_circuit", {
        "settings": s, "ranked_and_sized_on": "train", "evaluated_on": "validation",
        "n_eval": len(val_y), "full_val_acc": full, "best_constant_val_acc": constant,
        "live_neurons": live,
        "parameters": {"head": head_size, "neuron": neuron_size, "total": total},
        "orders": {k: {"heads": h, "neurons": n} for k, (h, n) in orders.items()},
        "chosen": circuits, "old_claim": old_claim,
        "head_subsets_with_all_neurons": head_subsets, "curves": curves})

    fig, axes = plt.subplots(len(orders), len(MODES), figsize=(12, 8), sharex=True, sharey=True)
    for i, ranking in enumerate(orders):
        for ax, mode in zip(axes[i], MODES):
            for h in range(ctx.cfg["n_heads"] + 1):
                pts = [r for r in curves if (r["ranking"], r["mode"], r["n_heads"])
                       == (ranking, mode, h)]
                ax.plot([r["n_neurons"] for r in pts], [100 * r["val_acc"] for r in pts],
                        label=f"{h} heads kept")
            ax.axhline(100 * full, color="black", linestyle="--", linewidth=0.8)
            ax.set_title(f"ranked by {ranking}, rest {mode}-ablated", fontsize=10)
        axes[i][0].set_ylabel("Validation accuracy (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Neurons kept")
    axes[0][0].legend()
    ctx.save_figure(fig, "minimal_circuit")


if __name__ == "__main__":
    main(context_from_args("configs/analysis/default.yaml", __doc__))
