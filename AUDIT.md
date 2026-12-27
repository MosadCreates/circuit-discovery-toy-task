# Phase 0 audit

Audited commit: `6a6c258` (main). No source, config, doc or figure was changed.
The code was run in a scratch copy. Scripts and raw outputs are in [`audit/`](audit/).

## Summary

1. **The published numbers do not describe a p=113 model.** Re-running
   `fast-debug.yaml` (p=13, 2 heads) on CPU reproduces the README's Fourier and
   attention numbers to every published digit.
2. **The main Fourier result is not evidence of learning.** A randomly initialised
   p=13 model scores almost the same.
3. **The headline circuit result (66.8%) has no source and contradicts its own
   figure.** Some rows of the same table are mathematically impossible.
4. **The 2D Fourier analysis of neurons uses a transposed matrix** (new finding), so
   the evidence for the "trigonometric MLP" claim is invalid.
5. **The figures' model did not grok.** It peaks at 70% validation accuracy (35 of 50
   examples) with 100% train accuracy.

This does not show that a p=113 model lacks the Fourier algorithm. It shows that this
repo contains no evidence either way.

## Proof of where the numbers came from

`fast-debug.yaml`, seed 42, best-validation checkpoint
([CPU](audit/rerun_p13_cpu.txt), [random init](audit/checks.txt)):

| Quantity | Published as p=113 | p=13 re-run, CPU | p=13, **untrained** |
|---|---|---|---|
| Embedding top-1 / 3 / 5 / 10 | 33.9 / 66.4 / 83.4 / 98.7% | 33.88 / 66.39 / 83.42 / 98.74% | 33.9 / 66.6 / 83.5 / 98.9% |
| Unembedding top-10 | 85.4% | 85.39% | 83.0% |
| Head 0 attention to a / b / = | 0.46 / 0.45 / 0.09 | 0.463 / 0.447 / 0.091 | not measured |
| Head 1 attention to a / b / = | 0.43 / 0.48 / 0.09 | 0.432 / 0.475 / 0.093 | not measured |
| Full-model accuracy | 70.0% | 70.0% | not measured |
| Top neurons (figure) | 93: .477, 119: .463, 11: .432 | 93: .4771, 119: .4629, 11: .4323 | not measured |

The same config on GPU gives slightly different values
([output](audit/rerun_p13_cuda.txt)), so seed 42 alone does not make results identical
across devices.

**Proven:** the figures and the numbers above come from the p=13 debug run.
**Not proven:** where the training table and the ablation table came from. Neither
matches the p=13 run, and git history contains no metrics file or checkpoint.

## The 13 reported problems

| # | Verdict | Evidence |
|---|---|---|
| 1 | **Confirmed** | Figures show H0/H1 only, 13 components, 32 dimensions; the neuron figure is titled "p=13". One exception: `dataset_distribution.png` really is p=113, but it contains no model result. |
| 2 | **Confirmed** | `README.md:34,56` vs `results/circuit_accuracy_vs_components.png` (maximum about 22%). Re-run: 2 heads + 15 neurons gives 6-8%, and + 30 neurons gives 10-16% ([output](audit/ablation_p13.txt)). |
| 3 | **Confirmed** | `src/training/train.py:105-108`. Also, old `step_*.pt` files survive a new run, and `grokking_dynamics.py:82-85` would mix them into one curve. |
| 4 | **Partly** | Most scripts do take the *architecture* from the checkpoint (`attention_patterns.py:70-86`); only `p` comes from YAML. `grokking_dynamics.py:166-177` takes everything from YAML. A p=13 checkpoint with the p=113 YAML crashes, but **a p=113 checkpoint with the p=47 YAML runs and prints wrong numbers with exit code 0**. |
| 5 | **Confirmed** | `history` is returned and dropped (`train.py:206-212`). The loop ends before `step == n_steps` (`train.py:128-131,181`). The final weights are still saved, as `final.pt`. |
| 6 | **Confirmed** | `minimal_circuit.py:269-274`. In the committed 2-head figure "all heads" happens to equal "2 heads". With 4 heads it would not. |
| 7 | **Confirmed, but no numerical effect here** | `minimal_circuit.py:121` vs `:131`. With one layer, only position 2 reaches the output, so both choices give identical logits (max difference 0.0). `docs/minimal_circuit.md:11` still describes it wrongly. |
| 8 | **Confirmed** | `patcher.py:40-47`, averaged in `head_patch.py:68-72`. The denominator can also be negative. |
| 9 | **Confirmed** | `patcher.py:77-84`. "symmetric" keeps the answer, yet still prints plausible values (62% / 26%). "zero_ablation" has denominator 0, so every sample is skipped and it reports 0% for everything. |
| 10 | **Confirmed** | `patcher.py:75,79`. Changing only the global seed moves Head 0's recovery between 40% and 125%, and Head 1's between 3% and 119% (n=50). |
| 11 | **Confirmed** | `embedding_analysis.py:57-62`. See the untrained column above. For p=113, untrained top-10 is 39.5%, so a baseline is always needed. |
| 12 | **Confirmed** | Heads 0 and 1: `README.md:32`, `writeup.md:212,247`. Heads 0 and 2: `README.md:55`, `circuit_analysis.md:64`, `discussion.md:10`. |
| 13 | **Confirmed** | `README.md:9`; `reproduce.md:17,28,92`; `ci.yml:34`. The latest CI run failed only at "Build docs". The missing plugin reproduces that failure, and installing it fixes the build. |

## Additional problems found

### Invalidate a claim

- **A1. Transposed 2D Fourier transform.** `neuron_analysis.py:73` computes
  `basis.T @ grid @ basis`, but basis vectors are stored as rows, so it should be
  `basis @ grid @ basis.T`. A perfect cos(w(a+b)) neuron should score 1.000 on the
  diagonal; the repo's code gives 0.027.
- **A2. The diagonal metric is wrong even with A1 fixed.** With the correct transform,
  sin(w(a+b)) scores 0.000, cos(w(a-b)) scores 1.000, and a constant neuron scores
  1.000. The metric depends on phase, cannot tell a+b from a-b, and rewards constants.
- **A3. Impossible table rows.** With no heads, the output cannot depend on a or b
  (measured logit spread 0.0), so accuracy is capped at 1.2% for p=113 and 12% for
  p=13. The docs report 38.7% (`README.md:54`) and about 10% at p=113
  (`writeup.md:263`).
- **A4. Two ablation tables contradict each other.** Full model: 70.0%
  (`README.md:53`) vs 100% (`writeup.md:260`).
- **A5. Head patching claims contradict the figures.** The README says heads 0 and 1
  both recover more than 20%. Its figure shows -65.0% and 552.8%. The "path patching"
  figure shows 80.7% and 46.1% for what is effectively the same measurement.
- **A6. "Attention is position-based and constant" is contradicted.**
  `writeup.md:186` and `appendix.md:41` say so, but `Figure_attention_variation.png`
  shows Head 0's weight on a ranging from about 0.30 to 0.84.

### Weaken a method

- **B1. "Path patching" is not path patching.** `path_patch.py:65-84` patches a head's
  whole output, including its direct effect on the logits. This equals head patching.
- **B2. The 100% residual-stream results are guaranteed.** Only a is corrupted, and only
  position 2 reaches the output. They would be 100% for an untrained model too.
- **B3. Selection on the test data.** The checkpoint is chosen by validation accuracy
  and reported on the same data. Neuron ranking draws from all pairs.
- **B4. The split is rebuilt from the wrong seed.** `minimal_circuit.py:222-225` uses the
  analysis YAML's seed and a hard-coded 0.3. For other training seeds this puts
  training examples in the "validation" set. This must be fixed before the 5-seed runs.
- **B5. Logit attribution** (`direct_logit_attribution.py:87-94`) ignores LayerNorm and
  does not compare with incorrect logits. The "about 60%" (`circuit_analysis.md:67`)
  has no source.
- **B6. Weight analysis.** `weight_analysis.py:114` uses `W_U` for the QK map, while
  line 64 uses `W_E`. Several plots label component indices as "frequency k".

### Break reproduction

- **C1. The full pipeline cannot finish.** `grokking_dynamics.py:76` passes an argument
  TransformerLens 3.4.0 rejects, so it stops at stage 2. This would also explain why
  Figure 1 is missing. `fourier.py` rejects the `--config` it is given at stage 4.
- **C2. `make visualize` stops at its first command**, for the same `--config` reason.
- **C3. Installing the requirements can disable the GPU.** `transformer-lens==3.4.0`
  requires `torchvision<0.23`. On this machine pip therefore replaced the CUDA build of
  torch with CPU-only 2.7.1. TransformerLens did run with torch 2.11.0+cu128.
- **C4. `pyproject.toml:25`** names `transformerlens`, which is not on PyPI. The
  package is `transformer-lens`.
- **C5. `--resume` is accepted and ignored** (`config.py:51`).
- **C6. Split sizes are wrong in the docs:** 8,938 / 3,831 (`appendix.md:73`) vs the
  actual 8,939 / 3,830.
- **C7. The 11 existing tests pass**, but cover only config loading and the dataset.
- **C8. `src/circuit/` is empty**, although the README says it holds the circuit code.

### Public exposure

- **D1. The old claims are live** at
  <https://mosadcreates.github.io/circuit-discovery-toy-task/>, from the `gh-pages`
  branch. Fixing `main` does not update that site.
- **D2. The README never mentions Nanda et al. 2023.** Some docs pages do.

## Hardware and runtime

NVIDIA RTX 5060 Laptop GPU, 8 GB. Peak use in the timing test was 0.44 GB.
Timings are from [`audit/timing.txt`](audit/timing.txt), at p=113 with 4 heads.
An earlier run of the same test was up to about 2x faster on some lines, so treat
these as rough.

| Job | Current code | Data kept on GPU / batched |
|---|---|---|
| One seed, 50k steps, 30% train, validation every 10 steps | about 166 min | about 20 min |
| Five seeds, one after another | about 14 h | about 1.7 h |
| Rank all components, 50 samples | about 2.6 min | not measured |
| Rank all components, all 12,769 pairs | not practical | about 8 s of forward passes |

Most training time is the `DataLoader` collecting examples one by one in Python.
The README's "about 8 min on RTX 5060" does not match the current code. How many steps
p=113 needs to generalise is unknown until Phase 2.

## Not checked

- No p=113 model was trained, so nothing here says whether the original claims would hold.
- The notebook was not run on Colab, and the Docker image was not built.
- The exact 552.8% was not reproduced, because its random corruption was unseeded.

## Reproduce this audit

From the repo root, with TransformerLens 3.4.0 installed:

```bash
python src/training/train.py --config configs/training/fast-debug.yaml --wandb_project none --device cpu
python src/analysis/embedding_analysis.py --config audit/analysis_p13.yaml
python audit/ablation_p13.py
python audit/checks.py    # needs a GPU
python audit/timing.py    # needs a GPU
```

The first command overwrites `results/checkpoints/` (problem 3).
