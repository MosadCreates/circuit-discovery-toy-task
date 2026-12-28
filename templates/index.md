# Circuit discovery on a toy task

A one-layer transformer learns to compute (a + b) mod [[p]]. This project asks how it does it, and
tests each answer against controls on [[n_seeds]] independently trained models.

!!! warning "Correction"
    Earlier versions of this site were wrong. Their headline result, a circuit of 2 heads and
    15 neurons, does not hold up. See [what was wrong and what changed](correction.md).

| Question | Answer | Main evidence |
|---|---|---|
| Are the weights built from a few frequencies? | [[verdict_fourier]] | The top 5 of [[n_freq]] frequencies hold [[embedding_top5]] of the embedding's energy, against [[embedding_top5_untrained]] in untrained models |
| Does the model depend on those frequencies? | [[verdict_causal]] | Removing them takes accuracy from 100% to [[key_removed]] (chance is [[chance]]) |
| Does a small circuit do the work? | [[verdict_circuit]] | Reaching [[accept_bar]] takes all [[n_heads]] heads and [[circuit_neurons]] neurons |

![Fourier concentration, frequency ablation and the old claimed circuit](figures/claims.png)

The first two results replicate [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217),
*Progress Measures for Grokking via Mechanistic Interpretability*. The circuit test, its controls and
the LayerNorm comparison were added here. None of it is claimed as a new discovery.

- [Methods](methods.md): the model, the tests and the pass rules
- [Results](results.md): every table and figure
- [Correction](correction.md): what the first version got wrong
- [Reproduce](reproduce.md): commands
