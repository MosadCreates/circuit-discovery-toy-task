"""Combine the per-seed analyses into one verdict per claim, using the rules in the plan.

Reads only saved JSON (run `src/run_analysis.py` on each run first); no model is loaded.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.analysis.compare_seeds import THRESHOLD, spread
from src.utils.runs import ROOT, RUNS_DIR, read_json, resolve_run, write_json

TOP5_BAR = 0.80            # old claim, README.md:20
SMALL = 0.25               # largest share of parameters that still counts as small
RANDOM_BEATEN = 95         # out of 100
CIRCUIT_KEYS = ("n_heads", "n_neurons", "parameter_share", "val_acc", "faithfulness",
                "completeness", "rest_val_acc", "neuron_completeness",
                "neurons_removed_val_acc", "n_random_beaten_on_accuracy",
                "n_random_live_beaten_on_accuracy")


def fourier_row(spectra, name):
    trained = spectra[name]["trained"]["top_k_share"]["5"]
    untrained = [u["top_k_share"]["5"] for u in spectra[name]["untrained"]]
    return {"trained_top5": trained, "untrained_top5_mean": float(np.mean(untrained)),
            "untrained_top5_max": max(untrained),
            "supported": trained > TOP5_BAR and trained > max(untrained)}


def ablation_row(f):
    e, z = f["embedding"], f["logits"]
    full = e["full_val_acc"]
    random = e["remove_random"]
    return {
        "key_frequencies": sorted(f["key_frequencies"]), "n_key": len(f["key_frequencies"]),
        "key_energy_share": f["key_energy_share"],
        "unembedding_key_frequencies": sorted(f["unembedding_key_frequencies"]),
        "full_val_acc": full, "key_removed": e["remove_key"],
        "random_removed_mean": float(np.mean(random)), "random_removed_min": min(random),
        "shrunk": e["shrink_to_same_energy"], "only_key_kept": e["keep_only_key"],
        "only_random_kept_mean": float(np.mean(e["keep_only_random"])),
        "least_harmful_single_removal": max(e["remove_one"].values()),
        "most_harmful_single_removal": min(e["remove_one"].values()),
        "logits_key_removed": z["remove_key"], "logits_only_key_kept": z["keep_only_key"],
        "logits_random_removed_min": min(z["remove_random"]),
        "logits_key_variance_share": z["variance_share_of_key"],
        "supported": e["remove_key"] < min(random) and e["remove_key"] < e["shrink_to_same_energy"],
    }


def circuit_row(r):
    row = {k: r.get(k) for k in CIRCUIT_KEYS}
    if r["n_heads"] is not None:
        row.update({f"{name}_{k}_{s}": r[name][k][s] for name in ("random", "random_live")
                    for s in ("mean", "max")
                    for k in ("val_acc", "faithfulness", "completeness", "neuron_completeness")})
    row["supported"] = (r["n_heads"] is not None and r["parameter_share"] <= SMALL
                        and r["val_acc"] >= THRESHOLD
                        and r["n_random_beaten_on_accuracy"] >= RANDOM_BEATEN
                        and r["n_random_live_beaten_on_accuracy"] >= RANDOM_BEATEN)
    return row


def collect(rows):
    """Per-seed rows plus the spread of every numeric entry, and the all-seeds verdict."""
    numeric = [k for k, v in next((r for r in rows if None not in r.values()), rows[0]).items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return {"supported_in_every_seed": all(r["supported"] for r in rows),
            "n_supported": sum(r["supported"] for r in rows),
            "across_seeds": {k: spread([r.get(k) for r in rows]) for k in numeric}, "per_seed": rows}


def summarise(runs, runs_dir=RUNS_DIR):
    dirs = [resolve_run(r, runs_dir) for r in runs]
    configs = [yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) for d in dirs]
    seeds = [c.pop("seed") for c in configs]
    if any(c != configs[0] for c in configs) or len(set(seeds)) != len(seeds):
        raise ValueError("Runs must have different seeds and otherwise identical settings")
    data = {n: [read_json(d / "analysis" / f"{n}.json") for d in dirs]
            for n in ("weight_spectra", "frequency_ablation", "minimal_circuit", "neuron_fourier")}
    if any(d["settings"] != data["minimal_circuit"][0]["settings"]
           for n in ("frequency_ablation", "minimal_circuit") for d in data[n]):
        raise ValueError("Runs were analysed with different settings; rerun src/run_analysis.py")

    def best_heads(d, size, mode):
        return max(r["val_acc"] for r in d["head_subsets_with_all_neurons"]
                   if len(r["heads"]) == size and r["mode"] == mode)

    def circuits(kind):
        first = data["minimal_circuit"][0][kind]
        return {f"{c['ranking']}/{c['mode']}": collect(
            [circuit_row(d[kind][i]) for d in data["minimal_circuit"]])
            for i, c in enumerate(first)}

    return {
        "runs": [d.name for d in dirs], "seeds": seeds,
        "rules": {"plan": "audit/phase3_plan.md", "top5_share_above": TOP5_BAR,
                  "circuit_parameter_share_at_most": SMALL, "circuit_val_acc_at_least": THRESHOLD,
                  "random_circuits_beaten_at_least": RANDOM_BEATEN},
        "fourier": {n: collect([fourier_row(d, n) for d in data["weight_spectra"]])
                    for n in ("embedding", "unembedding")},
        "neurons": {k: {"trained": spread([d["trained"][k] for d in data["neuron_fourier"]]),
                        "untrained": spread([u[k] for d in data["neuron_fourier"]
                                             for u in d["untrained"]])}
                    for k in ("mean_sum_share", "mean_difference_share")},
        "live_neurons": spread([len(d["live_neurons"]) for d in data["minimal_circuit"]]),
        "best_accuracy_by_heads_kept_with_all_neurons": {
            mode: {str(n): spread([best_heads(d, n, mode) for d in data["minimal_circuit"]])
                   for n in range(configs[0]["n_heads"] + 1)} for mode in ("zero", "mean")},
        "frequency_ablation": collect([ablation_row(d) for d in data["frequency_ablation"]]),
        "chosen_circuit": circuits("chosen"),
        "old_claim_2_heads_15_neurons": circuits("old_claim"),
    }


def plot(result, path):
    seeds = result["seeds"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")

    def dots(ax, position, values, colour, label=None):
        values = 100 * np.array(values)
        offsets = np.linspace(-0.12, 0.12, len(values))
        ax.plot(position + offsets, values, "o", color=colour, markersize=6, label=label)
        ax.plot([position - 0.25, position + 0.25], [values.mean()] * 2, color=colour)

    for i, name in enumerate(("embedding", "unembedding")):
        rows = result["fourier"][name]["per_seed"]
        dots(axes[0], i, [r["trained_top5"] for r in rows], "C0", "trained" if i == 0 else None)
        dots(axes[0], i, [r["untrained_top5_mean"] for r in rows], "gray",
             "untrained" if i == 0 else None)
    axes[0].axhline(100 * TOP5_BAR, color="black", linestyle=":", linewidth=1, label="80% bar")
    axes[0].set(title="1. Top-5 of 56 frequencies", ylabel="Share of weight energy (%)")
    axes[0].set_xticks([0, 1], ["Embedding", "Unembedding"])

    rows = result["frequency_ablation"]["per_seed"]
    bars = (("full_val_acc", "Full"), ("key_removed", "Key\nremoved"),
            ("random_removed_mean", "Random\nremoved"), ("shrunk", "Shrunk\nequally"),
            ("only_key_kept", "Only key\nkept"), ("only_random_kept_mean", "Only random\nkept"))
    for i, (key, _) in enumerate(bars):
        dots(axes[1], i, [r[key] for r in rows], "C0" if "random" not in key else "gray")
    axes[1].set(title="2. Editing embedding frequencies", ylabel="Validation accuracy (%)")
    axes[1].set_xticks(range(len(bars)), [b[1] for b in bars])

    labels = []
    for i, (name, c) in enumerate(result["old_claim_2_heads_15_neurons"].items()):
        rows = c["per_seed"]
        dots(axes[2], i, [r["val_acc"] for r in rows], "C0", "2 heads + 15 neurons" if i == 0 else None)
        dots(axes[2], i, [r["random_live_val_acc_mean"] for r in rows], "gray",
             "random live neurons" if i == 0 else None)
        labels.append("ranked by\n" + name.replace("/", ",\n") + " ablation")
    axes[2].set(title="3. The old claimed circuit", ylabel="Validation accuracy (%)")
    axes[2].set_xticks(range(len(labels)), labels)
    for ax in axes:
        ax.set_ylim(-3, 105)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="center right")
    axes[2].legend(loc="upper right")
    fig.suptitle(f"{len(seeds)} training seeds; each dot is one seed, each line the mean")
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=str(ROOT / "results" / "claims"))
    args = parser.parse_args()
    summary = summarise(args.runs)
    out = Path(args.out)
    write_json(out / "claims.json", summary)
    plot(summary, out / "claims.png")
    flat = {**{f"fourier {k}": v for k, v in summary["fourier"].items()},
            "frequency ablation": summary["frequency_ablation"],
            **{f"chosen circuit {k}": v for k, v in summary["chosen_circuit"].items()},
            **{f"old claim {k}": v for k, v in summary["old_claim_2_heads_15_neurons"].items()}}
    for mode, by_size in summary["best_accuracy_by_heads_kept_with_all_neurons"].items():
        print(f"best {mode}-ablated accuracy by heads kept:",
              {n: f"{s['mean']:.1%} ({s['min']:.1%} to {s['max']:.1%})" for n, s in by_size.items()})
    for name, c in flat.items():
        print(f"\n{name}: supported in {c['n_supported']}/{len(summary['seeds'])} seeds")
        for key, s in c["across_seeds"].items():
            print(f"  {key}: " + ("not available in every seed" if s is None else
                  f"mean {s['mean']:.4g}, sd {s['sd']:.2g}, range {s['min']:.4g} to {s['max']:.4g}"))
