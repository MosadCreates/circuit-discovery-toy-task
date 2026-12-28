# Circuit discovery on a toy task

[![CI]([[repo]]/actions/workflows/ci.yml/badge.svg)]([[repo]]/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MosadCreates/circuit-discovery-toy-task/blob/main/notebooks/colab_demo.ipynb)

A one-layer transformer learns to compute (a + b) mod [[p]]. This repo asks how it does it, and
tests each answer against controls on [[n_seeds]] independently trained models.

> **Correction.** Earlier versions of this README were wrong. Their headline result, a circuit of
> 2 heads and 15 neurons, does not hold up. [What was wrong and what changed](#correction).

## Question and short answers

| Question | Answer | Main evidence |
|---|---|---|
| Are the weights built from a few frequencies? | [[verdict_fourier]] | The top 5 of [[n_freq]] frequencies hold [[embedding_top5]] of the embedding's energy, against [[embedding_top5_untrained]] in untrained models |
| Does the model depend on those frequencies? | [[verdict_causal]] | Removing them takes accuracy from 100% to [[key_removed]] (chance is [[chance]]); keeping only them leaves [[only_key]] |
| Does a small circuit do the work? | [[verdict_circuit]] | Reaching [[accept_bar]] takes all [[n_heads]] heads and [[circuit_neurons]] neurons, [[circuit_params]] of the head and neuron parameters |

The first two results replicate [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217),
*Progress Measures for Grokking via Mechanistic Interpretability*. See
[what is replication and what was added](#replication-and-additions).

![Fourier concentration, frequency ablation and the old claimed circuit](docs/figures/claims.png)

## Correction

The earlier README and docs, up to commit [[old_commit]], mixed results from different models and
included numbers with no source.

| Earlier claim | What a check shows |
|---|---|
| 2 heads + 15 neurons reach [[old_circuit_acc]] ([[src_circuit_acc]]) | **[[old_circuit_range]]** on the current models, and [[orig_circuit]] with the originally published settings |
| Top 5 frequencies explain [[old_embedding_top5]] of the p=[[p]] embedding ([[src_embedding_top5]]) | The number came from a p=13 debug model. An **untrained** p=13 model scores [[p13_untrained_top5]], so it was not evidence of learning |
| Validation accuracy is [[old_val_acc_step_1000]] at step 1,000 and [[old_val_acc_step_50000]] at step 50,000 ([[src_val_acc_step_1000]]) | The same settings give [[orig_step_1000]] and [[orig_final]] |
| With no heads, accuracy is still [[old_no_heads_acc]] ([[src_no_heads_acc]]) | Impossible. Without heads the answer cannot depend on a or b, so [[orig_constant]] is the ceiling |
| [[old_neurons_diagonal]] of neurons show the a+b pattern ([[src_neurons_diagonal]]) | The transform was applied the wrong way round and the score rewarded constant neurons, so the number meant nothing |

**Why it happened.** It is proven that the published Fourier numbers, attention numbers and model
figures came from a p=13 debug run and were labelled p=[[p]]: re-running that debug config
reproduces them. Where the training and circuit tables came from is **not known**. They match no run
I could reproduce, and the repo's history holds no data for them.

**What changed.** Every model was retrained, every analysis was rewritten and tested, and the pass
rules were fixed in [a written plan](audit/phase3_plan.md) before the tests ran. Every result below
is filled in from saved files by one command. Details are in [the full correction](docs/correction.md)
and [the audit](AUDIT.md).

## Method

- **Task.** The input is `a b =` and the model predicts (a + b) mod [[p]] at `=`. There are
  [[n_pairs]] pairs: [[train_share]] for training, [[val_share]] for validation.
- **Model.** One layer, [[n_heads]] heads, [[d_mlp]] ReLU neurons, width [[d_model]], no LayerNorm.
- **Training.** Full-batch AdamW, learning rate [[lr]], weight decay [[weight_decay]], [[n_steps]]
  steps. A model is accepted only if its **final** validation accuracy is at least [[accept_bar]].
- **Fourier test.** Measure how much weight energy sits in the top 5 frequencies, counting a
  frequency's sine and cosine together. Compare with untrained models.
- **Causal test.** Remove the frequencies holding [[key_energy]] of the embedding's energy and measure
  accuracy. Compare with removing random other frequencies, and with shrinking the embedding by the
  same amount.
- **Circuit test.** Rank heads and neurons on training pairs, choose the smallest circuit there, and
  score it on validation pairs with everything outside it switched off. Compare with [[n_random]]
  random circuits of the same size.

More detail is in [methods](docs/methods.md).

## Results

All accuracies are on validation pairs. ± is the standard deviation over [[n_seeds]] seeds.

### Training

[[main_accepted]] models were accepted. They fit the training pairs by step [[main_memorise_max]] and
generalised much later, at step [[main_grok_mean]] on average.

![Training curves for the five models](docs/figures/seeds-noln.png)

A first attempt with LayerNorm is kept in the repo. Only [[ln_accepted]] of those models were
accepted, and all of them kept collapsing after they had generalised. Removing LayerNorm cut later
checks below [[accept_bar]] from [[ln_below]] to [[main_below]].

### The model runs on a few frequencies

[[ablation_table]]

Each model uses [[n_key_range]] key frequencies, and different seeds choose different ones. Removing
random frequencies is an easy control to beat, because they hold almost no energy. Shrinking is the
stronger control: it shows that lost signal size explains part of the drop, but not all of it.

### The circuit is not small

[[circuit_table]]

- **All heads are needed.** Even with every neuron on, the best 3 heads average only [[three_heads]]
  under zero and mean ablation.
- **The circuit is large.** The plan allowed at most [[small_limit]] of the parameters. No seed came
  close.
- **The ranking still finds neurons that matter.** The chosen circuits beat random circuits of the same
  size, even ones drawn only from active neurons.

![Accuracy as neurons are added, by number of heads kept](docs/figures/circuit_curves.png)

All tables are on the [results page](docs/results.md).

## Limitations

- One task, one modulus and one small architecture. Nothing here shows the same holds elsewhere.
- Components are ranked one at a time. A search over combinations might find a smaller circuit, though
  not one with fewer heads: every subset of heads was tried.
- The results show *which* frequencies matter, not exactly *how* the neurons combine them.
- The plan changed three times, all listed under "Deviations" in [the plan](audit/phase3_plan.md). The
  size limit was loosened before any test ran. A stricter control and two extra measurements were added
  after seeing results, and none of those made a claim easier to pass.
- Why LayerNorm destabilises training here is unknown. Without it, each run still has brief dips.
- The untrained baseline uses the same 5 random models for every seed.

## Replication and additions

**Replication.** Nanda et al. (2023) reverse-engineered this task in a very similar one-layer
transformer. They showed that it works through a few key frequencies and confirmed this with ablations
in Fourier space. The model, the training settings, grokking and the first two results above all follow
their work.

**Added here.** None of this is claimed as a new discovery:

- A held-out test of a small-circuit claim, with random circuits as controls, on [[n_seeds]] seeds. The
  answer is negative.
- A control that shrinks the embedding, to separate losing key frequencies from losing signal size.
- A comparison of training stability with and without LayerNorm.

## Reproduce

Python 3.10 to 3.12. Use `requirements-cpu.txt` instead if you have no NVIDIA GPU.

```bash
git clone [[repo]]
cd circuit-discovery-toy-task
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Rebuild every table and figure from the saved results.** This is quick and needs no GPU:

```bash
python src/report.py
```

**Train and analyse a new model.** Training took about [[train_minutes]] minutes per seed on an RTX 5060
laptop GPU. Checkpoints are too large for git, so the analysis needs a model you have trained:

```bash
python src/training/train.py --run_name my-seed0 --seed 0
python src/run_analysis.py --run my-seed0
```

To repeat the full study, see [reproduce](docs/reproduce.md). To run the tests, use `pytest`.

## Repository

| Path | Contents |
|---|---|
| `src/report.py` | Builds all tables, figures and documents from saved results |
| `src/training`, `src/analysis`, `src/patching`, `src/circuit` | Training and experiments |
| `results/runs/` | One folder per run: config, code version, metrics and analysis |
| `results/claims/claims.json` | Every number behind the short answers |
| `templates/` | The text of this README and the docs. Edit these, not the generated files |
| `audit/` | The audit of the first version, the test plan and the stability tests |

## Citation

Please cite the original work this replicates:

```bibtex
@inproceedings{nanda2023progress,
  title     = {Progress Measures for Grokking via Mechanistic Interpretability},
  author    = {Nanda, Neel and Chan, Lawrence and Lieberum, Tom and Smith, Jess and Steinhardt, Jacob},
  booktitle = {International Conference on Learning Representations},
  year      = {2023},
  url       = {https://arxiv.org/abs/2301.05217}
}
```

For this repo:

```bibtex
@misc{circuit-discovery-toy-task,
  title        = {Circuit Discovery on a Toy Task},
  author       = {Mohamed Mosad Ghonaim},
  year         = {2026},
  howpublished = {\url{[[repo]]}}
}
```

Released under the [MIT License](LICENSE).
