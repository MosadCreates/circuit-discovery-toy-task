# Results

All accuracies are on validation pairs unless stated. ± is the standard deviation over [[n_seeds]]
seeds. Every number on this page is filled in from saved result files.

## Training

[[training_table]]

![Training curves for the five models](figures/seeds-noln.png)

Every model fits its training pairs early and generalises thousands of steps later, which is known as
grokking. "Later checks" are those after validation accuracy first reached [[accept_bar]].

### Stability with and without LayerNorm

The first attempt used LayerNorm and was otherwise identical:

[[layernorm_table]]

![Training curves with LayerNorm](figures/seeds.png)

Accuracy kept falling to chance and recovering, so the final result depended partly on when training
stopped. One change at a time was then tried on seed 0:

[[stability_table]]

Clipping had little time to be tested, because that run reached [[accept_bar]] so late. Removing
LayerNorm greatly reduced the collapses but did not end them: each of the five runs above still has
brief dips. The cause of the collapses, and of the remaining dips, is not known.

## 1. The weights are built from a few frequencies

[[verdict_fourier]]

[[fourier_table]]

![Embedding energy by frequency for each seed](figures/spectra.png)

## 2. The model depends on those frequencies

[[verdict_causal]]

[[ablation_table]]

The key frequencies differ from seed to seed:

[[key_table]]

The same holds at the output. In the logits, the key frequencies of a+b make up [[logits_key_share]] of
the variation. Removing them leaves [[logits_key_removed]] accuracy, and keeping only them gives
[[logits_only_key]].

Removing random frequencies is an easy control to beat, because those frequencies hold almost no energy.
The shrinking control is stronger. It shows that part of the damage comes from a weaker signal, but not
all of it.

## 3. The circuit is not small

[[verdict_circuit]]

The smallest circuit found in each seed that reached [[accept_bar]] on training pairs:

[[circuit_table]]

With the main ranking (patching), [[circuit_missed_bar]] of [[circuit_total]] chosen circuits then
missed [[accept_bar]] on validation pairs. All of them failed the size limit of [[small_limit]].

### Compared with random circuits of the same size

[[random_table]]

Only [[live_neurons]] of the [[d_mlp]] neurons are live, depending on the seed. Circuits drawn from all
neurons are therefore mostly dead neurons, and the live column is the fairer comparison.

### All four heads are needed

The best subset of heads of each size, with every neuron left on. Every subset was tried:

[[heads_table]]

![Accuracy as neurons are added, by number of heads kept](figures/circuit_curves.png)

### The old claim: 2 heads + 15 neurons

[[old_circuit_table]]

The published figure was [[old_circuit_acc]].

## Supporting measurements

These had no pass rule and are descriptive only.

[[other_table]]

- The heads move information and the MLP turns it into an answer.
- A head's attention to a ranges from [[attention_range]] depending on the input, so attention is not
  a fixed router, as the earlier docs said.
- Trained neurons depend on a+b far more than untrained ones, but most of their variation is still something
  else. These results do not show exactly how the neurons combine a and b.
