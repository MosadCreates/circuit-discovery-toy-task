import pytest
import torch

from src.analysis.direct_logit_attribution import attribution
from src.analysis.minimal_circuit import (Scorer, component_parameters, live_neurons,
                                          rankings)
from src.circuit.ablation import MODES, circuit_accuracy, circuit_logits, reference_means
from src.run_analysis import run_all
from src.utils.runs import read_json


def everything(model):
    return range(model.cfg.n_heads), range(model.cfg.d_mlp)


@pytest.fixture
def means(ctx):
    return reference_means(ctx.model, ctx.split()[0][0])


@pytest.mark.parametrize("mode", MODES)
def test_full_circuit_equals_full_model(ctx, means, mode, tiny_run):
    x, y = ctx.split()[1]
    logits = circuit_logits(ctx.model, x, *everything(ctx.model), mode, means)
    assert torch.equal(logits, ctx.model(x)[:, -1])
    acc = circuit_accuracy(ctx.model, x, y, *everything(ctx.model), mode, means)
    trained = read_json(tiny_run / "metrics.json")["summary"]["final_val_acc"]
    assert acc == pytest.approx(trained, abs=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_without_heads_the_answer_cannot_depend_on_the_input(ctx, means, mode):
    """The old docs reported 38.7% here, which is impossible."""
    x, _ = ctx.all_pairs()
    logits = circuit_logits(ctx.model, x, [], range(ctx.cfg["d_mlp"]), mode, means)
    assert torch.allclose(logits, logits[:1].expand_as(logits), atol=1e-5)


def test_heads_outside_the_circuit_are_really_off(ctx):
    """The old code left every head on while adding neurons."""
    x, _ = ctx.all_pairs()
    neurons = range(15)
    kept = circuit_logits(ctx.model, x, [0], neurons)
    assert not torch.allclose(kept, circuit_logits(ctx.model, x, [0, 1], neurons), atol=1e-2)
    ctx.model.blocks[0].attn.W_O.data[1] = 0  # remove head 1 from the weights instead
    ctx.model.blocks[0].mlp.W_out.data[15:] = 0
    assert torch.allclose(kept, ctx.model(x)[:, -1], atol=1e-4)


def test_bad_requests_fail(ctx):
    x, _ = ctx.all_pairs()
    for heads, neurons, mode in (([5], [], "zero"), ([0, 0], [], "zero"), ([0], [], "mean"),
                                 ([0], [], "other")):
        with pytest.raises(ValueError):
            circuit_logits(ctx.model, x, heads, neurons, mode)


def test_logit_attribution_adds_up(ctx):
    _, parts, actual = attribution(ctx.model, *ctx.all_pairs(), ctx.p)
    assert torch.allclose(parts.sum(0), actual, atol=1e-3)


def test_every_analysis_runs(tiny_run, runs_dir):
    run_all("tiny", device="cpu", runs_dir=runs_dir)
    written = {f.name for f in (tiny_run / "analysis").iterdir()}
    assert {"weight_spectra.json", "neuron_fourier.json", "attention.json", "logit_lens.json",
            "direct_logit_attribution.json", "head_weights.json", "minimal_circuit.json",
            "head_patch.json", "mlp_patch.json", "path_patch.json",
            "residual_stream_patch.json", "frequency_ablation.json", "training_curves.png"} <= written
    result = read_json(tiny_run / "analysis" / "minimal_circuit.json")
    complete = [r["val_acc"] for r in result["curves"] if r["n_heads"] == 2
                and r["n_neurons"] == 64]
    assert complete == [result["full_val_acc"]] * 4  # two rankings, two ablation types


def test_faithfulness_and_completeness_at_both_extremes(ctx, means):
    score = Scorer(ctx.model, *ctx.split()[1], ctx.p, means)
    for mode in MODES:
        full, empty = score.report(*everything(ctx.model), mode), score.report([], [], mode)
        assert (full["faithfulness"], full["completeness"]) == pytest.approx((1, 1), abs=1e-6)
        assert (empty["faithfulness"], empty["completeness"]) == pytest.approx((0, 0), abs=1e-6)


def test_neuron_completeness_keeps_the_heads_on(ctx, means):
    half = list(range(32))
    got = Scorer(ctx.model, *ctx.split()[1], ctx.p, means).report([0, 1], half, "zero")
    x, y = ctx.split()[1]
    assert got["neurons_removed_val_acc"] == circuit_accuracy(ctx.model, x, y, [0, 1], range(32, 64))
    # Without heads the output is constant, so completeness is near 1 whatever the neurons do.
    assert abs(got["completeness"] - 1) < 0.1
    assert abs(got["completeness"] - got["neuron_completeness"]) > 0.1


def test_rankings_use_only_the_inputs_they_are_given(ctx):
    """Dead components must rank last, and nothing from validation may be read."""
    ctx.settings = {"seed": 0, "n_rank_pairs": 4096, "corruption": "both"}
    ctx.model.blocks[0].mlp.W_out.data[5] = 0
    ctx.model.blocks[0].attn.W_O.data[1] = 0
    ctx.split = None  # calling it would fail
    x, y = ctx.all_pairs()
    for name, (heads, neurons) in rankings(ctx, x[:60], y[:60],
                                           reference_means(ctx.model, x[:60])).items():
        assert sorted(heads) == [0, 1] and sorted(neurons) == list(range(64))
        assert neurons[0] != 5, name


def test_live_neurons_leaves_out_dead_ones(ctx):
    x, _ = ctx.all_pairs()
    before = live_neurons(ctx.model, x)
    ctx.model.blocks[0].mlp.W_out.data[before[0]] = 0        # writes nothing
    ctx.model.blocks[0].mlp.b_in.data[before[1]] = -1e6      # never fires
    assert live_neurons(ctx.model, x) == before[2:]


def test_parameter_counts_cover_every_head_and_neuron(ctx):
    head, neuron = component_parameters(ctx.model)
    block = ctx.model.blocks[0]
    shared = block.attn.b_O.numel() + block.mlp.b_out.numel()  # always kept, so not counted
    counted = sum(w.numel() for m in (block.attn, block.mlp) for w in m.parameters()) - shared
    assert 2 * head + 64 * neuron == counted
