"""Summarise the stability tests and the five main seeds from saved histories.

Run from the repo root: python audit/phase2_stability/summarise.py
Diagnostic history rows are (step, train loss, val acc, gradient norm, weight norm).
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
VARIANTS = ["LayerNorm (main config)", "beta2=0.98", "grad clip 1.0", "float64 loss", "lr 3e-4", "no LayerNorm"]


def summarise(rows):
    """rows: list of (step, val_acc)."""
    first = next((i for i, r in enumerate(rows) if r[1] >= 0.99), None)
    out = {"last_step": rows[-1][0], "final_val_acc": rows[-1][1], "step_val_acc_99": None}
    if first is None:
        return out
    after = rows[first:]
    bad = [r for r in after if r[1] < 0.99]
    out.update(
        step_val_acc_99=rows[first][0],
        checks_after=len(after),
        checks_below_99=len(bad),
        fraction_below_99=len(bad) / len(after),
        episodes=sum(a[1] >= 0.99 > b[1] for a, b in zip(after, after[1:])),
        worst_val_acc=min(r[1] for r in after),
        last_step_below_99=bad[-1][0] if bad else None,
        steps_below_99=[r[0] for r in bad] if len(bad) <= 20 else None,
    )
    return out


def diag(name):
    return [(r[0], r[2]) for r in json.loads((HERE / name).read_text())]


result = {"variants_seed0_15k_steps": {}, "no_layernorm_50k_steps": {}, "main_runs_layernorm_50k_steps": {}}
for i, name in enumerate(VARIANTS):
    result["variants_seed0_15k_steps"][name] = summarise(diag(f"diag_{i}.json"))
for i, seed in enumerate((10, 11)):
    result["no_layernorm_50k_steps"][f"seed {seed}"] = summarise(diag(f"diag50k_{i}.json"))
for seed in range(5):
    h = json.loads(Path(f"results/runs/p113-seed{seed}/metrics.json").read_text())["history"]
    if isinstance(h, dict):
        h = [dict(zip(h, v)) for v in zip(*h.values())]
    result["main_runs_layernorm_50k_steps"][f"seed {seed}"] = summarise([(r["step"], r["val_acc"]) for r in h])
(HERE / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
for group, runs in result.items():
    print(group)
    for name, r in runs.items():
        print("  ", name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
