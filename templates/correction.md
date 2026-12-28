# Correction

The README and docs published up to commit [[old_commit]] reported results that were inconsistent, partly
impossible, and in part taken from a different model. This page lists what was wrong, what is known about
why, and what changed. The evidence is in the
[audit]([[repo]]/blob/main/AUDIT.md).

## What was wrong

### Results labelled p=[[p]] came from a p=13 debug model

Re-running the small debug config reproduces the published numbers:

| Quantity | Published as p=[[p]] | p=13 debug model, re-run | p=13, untrained |
|---|---|---|---|
| Embedding, top 5 | [[old_embedding_top5]] | [[p13_embedding_top5]] | [[p13_untrained_top5]] |
| Embedding, top 10 | [[old_embedding_top10]] | [[p13_embedding_top10]] | [[p13_untrained_top10]] |
| Unembedding, top 10 | [[old_unembedding_top10]] | [[p13_unembedding_top10]] | not in this comparison |
| Head 0 attention to a | [[old_head0_attention_to_a]] | [[p13_head0_a]] | not measured |

The untrained column shows a second problem. With p=13 there are so few frequencies that a random model
scores the same, so the numbers were not evidence of learning.

### The training table does not match its own settings

| | Published | Same settings, re-run |
|---|---|---|
| Validation accuracy at step 1,000 | [[old_val_acc_step_1000]] | [[orig_step_1000]] |
| Validation accuracy at step 50,000 | [[old_val_acc_step_50000]] | [[orig_final]] |

The re-run uses the published p=[[p]] settings and seed with the repaired code. Those settings kept only
[[original_val_share]] of pairs for validation, which makes the task much easier.

### The circuit table was wrong

- **The headline.** 2 heads and 15 neurons were said to reach [[old_circuit_acc]]
  ([[src_circuit_acc]]). They reach [[old_circuit_range]] on the current models, and [[orig_circuit]] on
  a model trained with the published settings.
- **An impossible row.** Accuracy with no heads was given as [[old_no_heads_acc]] ([[src_no_heads_acc]]).
  Without heads the output is the same for every input, so [[orig_constant]] is the most any such model
  could score there. The re-run gives at most [[orig_no_heads]].
- **A contradiction.** The full model scored [[old_full_acc_readme]] in one table
  ([[src_full_acc_readme]]) and [[old_full_acc_writeup]] in another ([[src_full_acc_writeup]]).

### Several methods were broken

- The 2D Fourier transform of neurons was applied the wrong way round. Its score also rewarded constant
  neurons and could not tell a+b from a-b.
- Heads outside a "circuit" were left on while neurons were being added.
- Recovery was averaged as a ratio per input, which explodes when a denominator is small.
- "Path patching" measured the same thing as head patching.
- One corruption method kept the right answer, and another changed nothing.
- The checkpoint was chosen by its validation score and then reported on the same data.

## Why it happened

**Proven:** the published Fourier numbers, attention numbers and model figures came from the p=13 debug
config.

**Likely, not proven:** all runs saved to one shared checkpoint folder, so a debug run could silently
replace the main model, and the analysis read p from a separate file.

**Not known:** where the training and circuit tables came from. They match no run that could be
reproduced, and the repo's history holds no metrics or checkpoints for them.

## What changed

| Before | Now |
|---|---|
| One shared checkpoint folder | One folder per run, never overwritten, with settings and code version |
| p read from a separate file | p and shape read from the model, with an error on any mismatch |
| One model that had not generalised | [[n_seeds]] models, each at [[main_final_val]] final validation accuracy |
| No baselines | Untrained models, random frequencies, shrinking and random circuits |
| Ranking and scoring on the same data | Ranked on training pairs, scored on validation pairs |
| Pass rules chosen afterwards | Rules committed before the tests, with later changes listed |
| Numbers typed into documents | Numbers filled in from saved files, and checked by a test |

## What survives

The broad idea that the model computes with a few Fourier frequencies holds, now with real evidence. The
claim that only two heads matter and the claim of a small circuit do not. The current numbers are on the
[results page](results.md).
