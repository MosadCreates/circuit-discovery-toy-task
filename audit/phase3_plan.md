# Phase 3 test plan

Written and committed before any of these tests were run on the p=113 models without LayerNorm
(`p113-noln-seed0` to `p113-noln-seed4`). Any later change to a rule goes under "Deviations".

"Train" and "validation" are each model's own 30% / 70% split. Untrained models have the same shape
with fresh random weights (5 per run). Results are reported per seed, then as mean, SD, min and max
over the 5 seeds.

## Test 1. Are the weights concentrated on a few frequencies?

- There are 56 nonzero frequencies. A frequency's energy is its sin and cos parts together. The top K
  are chosen once for the whole matrix, not separately for each row.
- Measure: share of non-constant energy in the top 5, for the embedding and the unembedding.
- Old claim: top 5 hold more than 80% of the embedding (`README.md:20`).
- **Supported if**, in every seed, the top-5 share is above 80% and above all 5 untrained models.

## Test 2. Does the model depend on those frequencies?

- **Key frequencies**: the smallest set holding at least 90% of the embedding's non-constant energy.
  They are chosen from weights only, so no evaluation data is used.
- **Ablation**: remove those frequencies from the embedding of a and b, then run the rest of the model
  normally. Measure the drop in validation accuracy.
- **Random control**: remove the same number of frequencies, drawn from the non-key ones, 100 times.
- **Size control**: key frequencies hold most of the energy, so removing them also shrinks the
  embedding. Shrink all non-constant parts equally to the same total energy and measure that drop.
- **Supported if**, in every seed, the key drop is larger than all 100 random drops and larger than
  the size-control drop.
- Also reported, without a pass rule: keeping only the key frequencies; removing each key frequency
  alone; and removing or keeping the same frequencies of a+b in the final logits.

## Test 3. Is there a small circuit?

- **Components**: 4 heads and 512 neurons. Embeddings, biases and unembedding always stay on.
- **Ablation**: everything outside the circuit, heads included, is set to zero ("zero") or to its
  average over training inputs ("mean"). Both are reported.
- **Ranking, on train only**: (primary) recovery when that one component is patched from a clean into
  a corrupted run, with both a and b corrupted so neither input is favoured; (secondary) loss of logit
  difference when that one component is mean-ablated in the full model. The second is there in case a
  large circuit is only the fault of the first ranking.
- **Choosing the size, on train only**: try 0-4 heads with 0, 8, 16, ..., 512 neurons. Pick the
  circuit with the fewest parameters that reaches 99% train accuracy. A head has far more parameters
  than a neuron, so counting parameters avoids treating them as equal.
- **Evaluation, on validation only**, for the chosen circuit and for 100 random circuits with the same
  numbers of heads and neurons:
  - *Accuracy* of the circuit alone.
  - *Faithfulness* = (circuit - empty) / (full - empty), using the mean logit difference. "Empty" has
    every head and neuron ablated the same way. 1 means the full model's margin is matched; values
    above 1 are possible.
  - *Completeness* = 1 - (rest - empty) / (full - empty), where "rest" is the full model with the
    circuit removed. 1 means nothing useful is left outside. This is a simpler check than testing
    every subset, as in Wang et al. (2022).
  - *Size* in heads, neurons and share of head and neuron parameters.
- **Old claim**: exactly 2 heads + 15 neurons gives 66.8% accuracy (`README.md:34`). Tested directly.
- **"A small circuit exists" is supported if**, in every seed, for the primary ranking and for that
  ablation type, the chosen circuit has at most 10% of the parameters, reaches 99% validation accuracy
  and beats at least 95 of the 100 random circuits on accuracy.

The 10% limit is a judgement call. Sizes are reported whatever the verdict.

## Deviations

1. **Before any test was run:** the "small circuit" limit is 25% of head and neuron parameters, not
   10%. One head is 16,480 parameters and one neuron 257, out of 197,504. Two heads alone are 16.7%,
   so a 10% limit would have rejected every two-head circuit, including the old claim's (18.6%),
   whatever its accuracy. 25% allows, for example, 2 heads and 64 neurons.
2. **After seeing seed 0 only:** added a second, stricter set of 100 random circuits drawn from live
   neurons only (output varying by more than 1% of the most variable neuron's, on training inputs).
   Most neurons turned out to be dead, so the planned random circuits are mostly dead neurons and are
   too easy to beat. The circuit must now beat at least 95 of 100 in both sets. This can only make the
   claim harder to support. The planned control is still reported.
3. **After seeing all five seeds:** two extra measurements, neither with a pass rule and neither
   changing a verdict. (a) Every chosen circuit kept all 4 heads, so "rest" had no heads, its
   output was constant and completeness was near 1 whatever the neurons did. *Neuron completeness* removes only the circuit's neurons and
   leaves the heads on. (b) Accuracy of every subset of heads with all neurons kept, to check that
   needing 4 heads is not just an artefact of the head ranking.
