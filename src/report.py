"""Rebuild every table, figure and document from saved results. No model is needed.

    python src/report.py           write results/, docs/ and README.md
    python src/report.py --check   fail if README.md or docs/ differ from the saved results

The text lives in templates/. [[name]] is replaced by a value or table computed here, so no
result is ever typed by hand. Edit the templates, not README.md or docs/*.md.
"""
import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis import claims
from src.analysis.compare_seeds import compare, spread
from src.utils.config import load_yaml
from src.utils.runs import ROOT, RUNS_DIR, read_json, write_json

SEEDS = range(5)
MAIN = [f"p113-noln-seed{i}" for i in SEEDS]       # the models every result is about
LAYERNORM = [f"p113-seed{i}" for i in SEEDS]       # first attempt, unstable
ORIGINAL = "p113-original-seed42"                  # the originally published settings
TEMPLATES, DOCS = ROOT / "templates", ROOT / "docs"
REPO = "https://github.com/MosadCreates/circuit-discovery-toy-task"


# --- formatting ------------------------------------------------------------------------------

def pct(x, digits=1):
    """Never rounds a value that is not exactly 0 or 1 up to 100% or down to 0%."""
    text = f"{100 * x:.{digits}f}"
    if float(text) == 100 and x < 1 - 1e-6:
        return f">{100 - 10 ** -digits:.{digits}f}%"
    if float(text) == 0 and x > 0:
        return f"<{10 ** -digits:.{digits}f}%"
    return "100%" if float(text) == 100 else f"{text}%"


def pm(s, digits=1):
    return f"{pct(s['mean'], digits)} ± {100 * s['sd']:.{digits}f}%"


def rng(s, digits=1):
    low, high = pct(s["min"], digits), pct(s["max"], digits)
    return low if low == high else f"{low} to {high}"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def verdict(result):
    n = len(result["per_seed"])
    word = "Supported" if result["supported_in_every_seed"] else "Not supported"
    return f"**{word}** ({result['n_supported']} of {n} seeds)"


# --- figures and result files ----------------------------------------------------------------

def plot_circuit_curves(circuits, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, layout="constrained")
    for ax, mode in zip(axes, ("zero", "mean")):
        for heads in range(max(r["n_heads"] for r in circuits[0]["curves"]) + 1):
            runs = [[(r["n_neurons"], 100 * r["val_acc"]) for r in c["curves"]
                     if (r["ranking"], r["mode"], r["n_heads"]) == ("patching", mode, heads)]
                    for c in circuits]
            x, y = np.array(runs[0])[:, 0], np.array(runs)[:, :, 1]
            ax.plot(x, y.mean(0), color=f"C{heads}", label=f"{heads} head{'s' * (heads != 1)} kept")
            ax.fill_between(x, y.min(0), y.max(0), color=f"C{heads}", alpha=0.15)
        ax.set(title=f"Everything else {mode}-ablated", xlabel="Neurons kept")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center")
    fig.suptitle(f"Mean over {len(circuits)} seeds; shading spans the lowest to highest seed")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_spectra(spectra, seeds, path):
    fig, axes = plt.subplots(len(spectra), 1, figsize=(10, 1.7 * len(spectra)), sharex=True,
                             sharey=True, layout="constrained")
    for ax, data, seed in zip(axes, spectra, seeds):
        trained = np.array(data["embedding"]["trained"]["energy_share_by_frequency"])
        untrained = np.mean([u["energy_share_by_frequency"]
                             for u in data["embedding"]["untrained"]], axis=0)
        k = np.arange(1, len(trained) + 1)
        ax.bar(k, 100 * trained, label="trained")
        ax.plot(k, 100 * untrained, color="black", linewidth=1, label="untrained (mean of 5)")
        ax.set_ylabel(f"Seed {seed}")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Frequency k")
    fig.suptitle("Share of embedding energy at each frequency (%)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_results():
    """Per-seed summaries, claim verdicts and all figures, from the saved run folders."""
    figures = DOCS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for runs, name in ((MAIN, "seeds-noln"), (LAYERNORM, "seeds")):
        compare(runs, ROOT / "results" / name)
        (figures / f"{name}.png").write_bytes((ROOT / "results" / name / "seeds.png").read_bytes())
    summary = claims.summarise(MAIN)
    write_json(ROOT / "results" / "claims" / "claims.json", summary)
    claims.plot(summary, ROOT / "results" / "claims" / "claims.png")
    (figures / "claims.png").write_bytes((ROOT / "results/claims/claims.png").read_bytes())
    plot_circuit_curves([analysis(r, "minimal_circuit") for r in MAIN],
                        figures / "circuit_curves.png")
    plot_spectra([analysis(r, "weight_spectra") for r in MAIN], SEEDS, figures / "spectra.png")


def analysis(run, name):
    return read_json(RUNS_DIR / run / "analysis" / f"{name}.json")


# --- values for the templates ----------------------------------------------------------------

def audit_numbers():
    """Phase 0 outputs: re-running the p=13 debug config, and untrained p=13 models."""
    rerun = (ROOT / "audit/rerun_p13_cpu.txt").read_text(encoding="utf-8")
    checks = (ROOT / "audit/checks.txt").read_text(encoding="utf-8")

    def find(pattern, text):
        return re.search(pattern, text).group(1)

    untrained = re.search(r"^13 \['top1=.*?'top5=([\d.]+)', 'top10=([\d.]+)'\]", checks, re.M)
    return {
        "p13_embedding_top5": find(r"Top-5 Fourier frequencies explain ([\d.]+%)", rerun),
        "p13_embedding_top10": find(r"Top-10 Fourier frequencies explain ([\d.]+%)", rerun),
        "p13_unembedding_top10": find(r"Top-10 frequencies explain ([\d.]+%) of unemb", rerun),
        "p13_head0_a": find(r"Head 0: attends to a=([\d.]+)", rerun),
        "p13_untrained_top5": pct(float(untrained[1])),
        "p13_untrained_top10": pct(float(untrained[2])),
    }


def old_claims():
    data = read_json(ROOT / "audit/old_claims.json")
    commit = data["commit"]
    out = {"old_commit": f"[`{commit}`]({REPO}/tree/{commit})"}
    for key, c in data.items():
        if isinstance(c, dict):
            out[f"old_{key}"] = c["value"]
            url = f"{REPO}/blob/{commit}/{c['file']}?plain=1#L{c['line']}"
            out[f"src_{key}"] = f"[{Path(c['file']).name}:{c['line']}]({url})"
    return out


def training_values(main, layernorm):
    def below(rows):
        return [r["logged_steps_below_99_after_reaching"] / r["logged_steps_after_reaching"]
                for r in rows]

    def rows(result):
        return [[r["seed"], pct(r["final_val_acc"], 2), f"{r['step_train_acc_99']:,}",
                 f"{r['step_val_acc_99']:,}", pct(b, 2), pct(r["min_val_acc_after_reaching_99"]),
                 "yes" if r["accepted"] else "**no**"]
                for r, b in zip(result["runs"], below(result["runs"]))]

    header = ["Seed", "Final validation accuracy", "Train reaches 99% at step",
              "Validation reaches 99% at step", "Later checks below 99%", "Lowest later accuracy",
              "Accepted"]
    seconds = [r["train_seconds"] for r in main["runs"]]
    return {
        "training_table": table(header, rows(main)),
        "layernorm_table": table(header, rows(layernorm)),
        "main_accepted": f"{main['n_accepted']} of {len(main['runs'])}",
        "ln_accepted": f"{layernorm['n_accepted']} of {len(layernorm['runs'])}",
        "ln_lowest_final": pct(min(r["final_val_acc"] for r in layernorm["runs"])),
        "main_final_val": rng(main["across_seeds"]["final_val_acc"]),
        "main_grok_mean": f"{main['across_seeds']['step_val_acc_99']['mean']:,.0f}",
        "main_grok_min": f"{main['across_seeds']['step_val_acc_99']['min']:,}",
        "main_grok_max": f"{main['across_seeds']['step_val_acc_99']['max']:,}",
        "main_memorise_max": f"{main['across_seeds']['step_train_acc_99']['max']:,}",
        "main_below": rng(spread(below(main["runs"])), 2),
        "ln_below": rng(spread(below(layernorm["runs"]))),
        "main_lowest": pct(min(r["min_val_acc_after_reaching_99"] for r in main["runs"])),
        "ln_lowest": pct(min(r["min_val_acc_after_reaching_99"] for r in layernorm["runs"])),
        "train_minutes": f"{np.mean(seconds) / 60:.0f}",
    }


def stability_table():
    data = read_json(ROOT / "audit/phase2_stability/summary.json")
    rows = []
    for name, r in data["variants_seed0_15k_steps"].items():
        reached = r["step_val_acc_99"]
        rows.append([name, f"{reached:,}" if reached else "never",
                     pct(r["fraction_below_99"]) if reached else "n/a",
                     pct(r["worst_val_acc"]) if reached else "n/a", pct(r["final_val_acc"])])
    return table(["Change (seed 0, 15,000 steps)", "Validation reaches 99% at step",
                  "Later checks below 99%", "Lowest later accuracy", "Final accuracy"], rows)


def fourier_values(c):
    e, u, f = c["fourier"]["embedding"], c["fourier"]["unembedding"], c["frequency_ablation"]
    a = f["across_seeds"]
    edits = [("None (full model)", "full_val_acc"), ("**Remove the key frequencies**", "key_removed"),
             ("Remove as many random other frequencies", "random_removed_mean"),
             ("Shrink everything to the same total energy", "shrunk"),
             ("**Keep only the key frequencies**", "only_key_kept"),
             ("Keep only as many random other frequencies", "only_random_kept_mean")]
    return {
        "verdict_fourier": verdict(e), "verdict_causal": verdict(f),
        "fourier_table": table(
            ["Matrix", "Trained: top 5", "Range over seeds", "Untrained: top 5", "Verdict"],
            [[name, pm(m["across_seeds"]["trained_top5"]), rng(m["across_seeds"]["trained_top5"]),
              pct(m["across_seeds"]["untrained_top5_mean"]["mean"]), verdict(m)]
             for name, m in (("Embedding", e), ("Unembedding", u))]),
        "embedding_top5": pm(e["across_seeds"]["trained_top5"]),
        "embedding_top5_untrained": pct(e["across_seeds"]["untrained_top5_mean"]["mean"]),
        "ablation_table": table(["Edit to the embedding", "Validation accuracy", "Range over seeds"],
                                [[n, pm(a[k]), rng(a[k])] for n, k in edits]),
        "key_table": table(
            ["Seed", "Key frequencies", "Share of embedding energy", "Accuracy without them"],
            [[s, ", ".join(map(str, r["key_frequencies"])), pct(r["key_energy_share"]),
              pct(r["key_removed"])] for s, r in zip(c["seeds"], f["per_seed"])]),
        "n_key_range": f"{a['n_key']['min']} to {a['n_key']['max']}",
        "key_removed": pct(a["key_removed"]["mean"]), "only_key": pct(a["only_key_kept"]["mean"]),
        "random_removed": pct(a["random_removed_mean"]["mean"]), "shrunk": pct(a["shrunk"]["mean"]),
        "logits_key_removed": pct(a["logits_key_removed"]["mean"]),
        "logits_only_key": pct(a["logits_only_key_kept"]["mean"]),
        "logits_key_share": pct(a["logits_key_variance_share"]["mean"]),
    }


def circuit_values(c):
    chosen, old = c["chosen_circuit"], c["old_claim_2_heads_15_neurons"]
    main = {k: v["across_seeds"] for k, v in chosen.items()}
    label = lambda k: k.replace("/", " ranking, ") + " ablation"
    every = lambda key, group: [r[key] for g in group.values() for r in g["per_seed"]]
    primary = [r for k in ("patching/zero", "patching/mean") for r in chosen[k]["per_seed"]]
    heads = c["best_accuracy_by_heads_kept_with_all_neurons"]
    num = lambda s: f"{s['mean']:.0f} ({s['min']} to {s['max']})"
    return {
        "verdict_circuit": verdict({
            "supported_in_every_seed": any(v["supported_in_every_seed"] for v in chosen.values()),
            "n_supported": max(v["n_supported"] for v in chosen.values()),
            "per_seed": c["seeds"]}),
        "circuit_table": table(
            ["Ranking and ablation", "Heads", "Neurons", "Parameters", "Validation accuracy",
             "Faithfulness", "Neuron completeness"],
            [[label(k), num(a["n_heads"]) if a["n_heads"]["sd"] else a["n_heads"]["min"],
              num(a["n_neurons"]), pm(a["parameter_share"]), pm(a["val_acc"]),
              f"{a['faithfulness']['mean']:.2f} ± {a['faithfulness']['sd']:.2f}",
              f"{a['neuron_completeness']['mean']:.2f} ± {a['neuron_completeness']['sd']:.2f}"]
             for k, a in main.items()]),
        "random_table": table(
            ["Ranking and ablation", "Chosen circuit", "Random circuits", "Random live circuits",
             "Random live circuits beaten (lowest seed)"],
            [[label(k), pct(a["val_acc"]["mean"]), pct(a["random_val_acc_mean"]["mean"]),
              pct(a["random_live_val_acc_mean"]["mean"]),
              f"{a['n_random_live_beaten_on_accuracy']['min']} of 100"] for k, a in main.items()]),
        "old_circuit_table": table(
            ["Ranking and ablation", "2 heads + 15 neurons", "Range over seeds",
             "Random live circuits, same size"],
            [[label(k), pm(v["across_seeds"]["val_acc"]), rng(v["across_seeds"]["val_acc"]),
              pct(v["across_seeds"]["random_live_val_acc_mean"]["mean"])] for k, v in old.items()]),
        "heads_table": table(
            ["Heads kept (all neurons on)", "Best accuracy, zero ablation",
             "Best accuracy, mean ablation"],
            [[n, f"{pct(heads['zero'][n]['mean'])} ({rng(heads['zero'][n])})",
              f"{pct(heads['mean'][n]['mean'])} ({rng(heads['mean'][n])})"]
             for n in heads["zero"]]),
        "old_circuit_range": rng(spread(every("val_acc", old))),
        "circuit_neurons": "{} to {}".format(*(f([r["n_neurons"] for r in primary])
                                               for f in (min, max))),
        "circuit_params": rng(spread([r["parameter_share"] for r in primary]), 0),
        "circuit_missed_bar": str(sum(r["val_acc"] < claims.THRESHOLD for r in primary)),
        "circuit_total": str(len(primary)),
        "circuit_val": pct(np.mean([r["val_acc"] for r in primary])),
        "circuit_faithfulness": f"{np.mean([r['faithfulness'] for r in primary]):.2f}",
        "three_heads": " and ".join(pct(heads[m]["3"]["mean"]) for m in ("zero", "mean")),
        "small_limit": pct(claims.SMALL, 0), "random_bar": str(claims.RANDOM_BEATEN),
        "live_neurons": f"{c['live_neurons']['min']} to {c['live_neurons']['max']}",
        "old_claim_params": pct(old["patching/zero"]["per_seed"][0]["parameter_share"]),
    }


def other_values(c):
    """Supporting measurements that carry no verdict."""
    dla = [analysis(r, "direct_logit_attribution") for r in MAIN]
    mlp = [d["mean_contribution"][d["components"].index("MLP")] / d["mean_logit_diff"] for d in dla]
    lens = [analysis(r, "logit_lens")["stages"] for r in MAIN]
    heads = [analysis(r, "head_patch")["head_recovery"]["value"] for r in MAIN]
    attn = [analysis(r, "attention") for r in MAIN]
    direct = [max(abs(h["value"][0]) for h in analysis(r, "path_patch")["heads"]) for r in MAIN]
    n = c["neurons"]
    return {
        "other_table": table(["Measurement", "Mean ± SD over seeds", "Range"], [
            [name, pm(s), rng(s)] for name, s in (
                ("Share of the correct answer's margin written directly by the MLP", spread(mlp)),
                ("Accuracy if the model stopped before the MLP",
                 spread([x["hook_resid_mid"]["accuracy"] for x in lens])),
                ("Strongest head: recovery when patched", spread([max(h) for h in heads])),
                ("Weakest head: recovery when patched", spread([min(h) for h in heads])),
                ("Largest head effect that bypasses the MLP", spread(direct)),
                ("Average share of a non-constant neuron's variation that depends on a+b",
                 n["mean_sum_share"]["trained"]),
                ("The same in untrained models", n["mean_sum_share"]["untrained"]))]),
        "attention_range": "{} to {}".format(
            *(pct(f(row[0] for a in attn for row in a[k]), 0)
              for f, k in ((min, "min"), (max, "max")))),
        "sum_share": pct(n["mean_sum_share"]["trained"]["mean"]),
        "sum_share_untrained": pct(n["mean_sum_share"]["untrained"]["mean"]),
    }


def original_values():
    """What the originally published p=113 settings really give."""
    metrics = read_json(RUNS_DIR / ORIGINAL / "metrics.json")
    h, circuit = metrics["history"], analysis(ORIGINAL, "minimal_circuit")
    acc = dict(zip(h["step"], h["val_acc"]))
    old = [r["val_acc"] for r in circuit["old_claim"]]
    return {
        "orig_step_1000": pct(acc[1000]), "orig_final": pct(acc[50000]),
        "orig_reached": f"{metrics['summary']['first_step_val_acc_99']:,}",
        "orig_circuit": rng(spread(old)),
        "orig_constant": pct(circuit["best_constant_val_acc"]),
        "orig_no_heads": pct(max(r["val_acc"] for r in circuit["curves"] if r["n_heads"] == 0)),
    }


def values():
    main = read_json(ROOT / "results/seeds-noln/seeds.json")
    layernorm = read_json(ROOT / "results/seeds/seeds.json")
    c = read_json(ROOT / "results/claims/claims.json")
    cfg = main["shared_config"]
    circuit = analysis(MAIN[0], "minimal_circuit")
    s, p = circuit["settings"], cfg["p"]
    return {
        "p": p, "eq_token": p, "vocab": p + 1, "n_pairs": f"{p * p:,}",
        "n_val": f"{circuit['n_eval']:,}", "n_train": f"{p * p - circuit['n_eval']:,}",
        "train_share": pct(1 - cfg["val_split"], 0), "val_share": pct(cfg["val_split"], 0),
        "n_steps": f"{cfg['n_steps']:,}", "n_heads": cfg["n_heads"], "d_model": cfg["d_model"],
        "d_head": cfg["d_model"] // cfg["n_heads"], "d_mlp": cfg["d_mlp"], "lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"], "log_every": cfg["log_every"],
        "n_seeds": len(c["seeds"]), "n_freq": (p - 1) // 2, "chance": pct(1 / p),
        "accept_bar": pct(claims.THRESHOLD, 0), "top5_bar": pct(claims.TOP5_BAR, 0),
        "key_energy": pct(s["key_energy"], 0), "n_random": s["n_random"],
        "head_params": f"{circuit['parameters']['head']:,}",
        "neuron_params": f"{circuit['parameters']['neuron']:,}",
        "original_val_share": pct(load_yaml(ROOT / "configs/training/original.yaml")["val_split"], 0),
        "repo": REPO, "stability_table": stability_table(),
        **audit_numbers(), **old_claims(), **training_values(main, layernorm),
        **fourier_values(c), **circuit_values(c), **other_values(c), **original_values(),
    }


def render():
    """{output path: text} for every template."""
    known, out = {k: str(v) for k, v in values().items()}, {}
    for template in sorted(TEMPLATES.glob("*.md")):
        def fill(match):
            if match[1] not in known:
                raise KeyError(f"{template.name} uses unknown value [[{match[1]}]]")
            return known[match[1]]
        text = re.sub(r"\[\[(\w+)\]\]", fill, template.read_text(encoding="utf-8"))
        note = f"<!-- Generated by src/report.py from templates/{template.name}. Edit that. -->\n"
        out[ROOT / "README.md" if template.name == "README.md" else DOCS / template.name] = note + text
    return out


def main(check=False):
    if not check:
        build_results()
    stale = []
    for path, text in render().items():
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"Wrote {path.relative_to(ROOT)}")
    if stale:
        raise SystemExit(f"Out of date: {', '.join(stale)}. Run: python src/report.py")
    if check:
        print("README and docs match the saved results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
