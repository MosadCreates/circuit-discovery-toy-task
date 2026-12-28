# Methods

## Task and data

The input is three tokens, `a b =`, and the model predicts (a + b) mod [[p]] at the `=` position.
There are [[n_pairs]] pairs. Each seed draws its own split of [[n_train]] training pairs and [[n_val]]
validation pairs.

## Model and training

| Setting | Value |
|---|---|
| Layers | 1 |
| Attention heads | [[n_heads]], each of width [[d_head]] |
| Residual stream width | [[d_model]] |
| MLP neurons | [[d_mlp]], ReLU |
| LayerNorm | none |
| Attention | bidirectional |
| Optimiser | AdamW on the full training set at every step |
| Learning rate, weight decay | [[lr]], [[weight_decay]] |
| Steps | [[n_steps]], with accuracy checked every [[log_every]] |
| Seeds | [[n_seeds]], fixed before training |

A model is accepted only if its final validation accuracy is at least [[accept_bar]]. The final
checkpoint is always the one analysed, so nothing is picked by its validation score.

**Why no LayerNorm?** The first attempt used it, and training kept collapsing. Several single changes
were tried on one seed, and removing LayerNorm was then confirmed on two spare seeds before the
main seeds were retrained. This also matches the model of Nanda et al. (2023). See
[results](results.md#stability-with-and-without-layernorm).

## Rules fixed in advance

The tests and pass rules were [written down and committed]([[repo]]/blob/main/audit/phase3_plan.md)
before they were run on these models. Later changes are listed there under "Deviations". A claim counts
as supported only if it passes in every seed.

### Test 1: Fourier concentration

A number n can be described by waves cos(2πkn/[[p]]) and sin(2πkn/[[p]]) for frequencies k from 1 to
[[n_freq]]. A frequency's energy is its sine and cosine parts together, and the top 5 are chosen once
for the whole matrix.

**Passes if** the top 5 hold more than [[top5_bar]] of the non-constant energy and more than in every
untrained model.

### Test 2: Causal dependence

The *key frequencies* are the smallest set holding at least [[key_energy]] of the embedding's
non-constant energy. They are chosen from weights alone. They are removed from the embedding of a and b,
and the rest of the model runs as normal. There are two controls:

- Remove the same number of other frequencies, chosen at random, [[n_random]] times.
- Shrink all non-constant parts of the embedding equally, to the same total energy.

**Passes if** removing the key frequencies hurts more than every random draw and more than shrinking.

### Test 3: Small circuit

- **Ablation.** Every head and neuron outside the circuit is set to zero, or to its average over
  training pairs.
- **Ranking, on training pairs.** Components are ordered by patching (how much of the right answer comes
  back when that one component is restored) or by ablation (how much is lost when it alone is averaged
  out).
- **Size, on training pairs.** The circuit with the fewest parameters that reaches [[accept_bar]]. One
  head has [[head_params]] parameters and one neuron [[neuron_params]].
- **Scoring, on validation pairs.** The chosen circuit is compared with [[n_random]] random circuits of
  the same size, and with [[n_random]] more drawn only from *live* neurons: those whose output varies by
  more than 1% of the most variable neuron's.

| Measure | Meaning |
|---|---|
| Faithfulness | Share of the full model's margin for the right answer that the circuit keeps. 1 is a full match |
| Neuron completeness | Share of that margin lost when only the circuit's neurons are removed. 1 means nothing useful is left outside |

The margin is the correct answer's logit minus the average of the others, measured from a model with
everything ablated.

**Passes if** the circuit has at most [[small_limit]] of head and neuron parameters, reaches
[[accept_bar]] on validation pairs, and beats at least [[random_bar]] of [[n_random]] random circuits in
both sets.

## References

- Nanda, Chan, Lieberum, Smith and Steinhardt (2023),
  [Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)
- Power et al. (2022),
  [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177)
- Wang et al. (2022), [Interpretability in the Wild](https://arxiv.org/abs/2211.00593), for
  faithfulness and completeness
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), the library used here
