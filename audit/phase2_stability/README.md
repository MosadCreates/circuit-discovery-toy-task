# Phase 2 stability tests

Exploratory runs made to find out why the main p=113 runs keep collapsing after they generalise.
They are not the project's results; those are in `results/runs/`.

- `variants_15k.py`: seed 0, one change at a time. Writes `diag_0..5.json`.
- `no_layernorm_50k.py`: LayerNorm removed, spare seeds 10 and 11. Writes `diag50k_0..1.json`.
- `summarise.py`: builds `summary.json` from those files and the five main runs.

Run each from the repo root. The first two take the output folder as an argument:

    python audit/phase2_stability/variants_15k.py audit/phase2_stability
    python audit/phase2_stability/no_layernorm_50k.py audit/phase2_stability
    python audit/phase2_stability/summarise.py
