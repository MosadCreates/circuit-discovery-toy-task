import pytest

from src.analysis.claims import ablation_row, circuit_row, collect, fourier_row


def spectra(trained, untrained):
    wrap = lambda v: {"top_k_share": {"5": v}}
    return {"embedding": {"trained": wrap(trained), "untrained": [wrap(u) for u in untrained]}}


@pytest.mark.parametrize("trained,untrained,ok", [
    (0.95, [0.1, 0.2], True), (0.79, [0.1, 0.2], False), (0.95, [0.1, 0.96], False)])
def test_fourier_rule(trained, untrained, ok):
    assert fourier_row(spectra(trained, untrained), "embedding")["supported"] is ok


@pytest.mark.parametrize("key,random,shrunk,ok", [
    (0.01, [0.9, 1.0], 0.9, True), (0.01, [0.9, 0.01], 0.9, False), (0.5, [0.9, 1.0], 0.4, False)])
def test_ablation_rule_needs_to_beat_both_controls(key, random, shrunk, ok):
    row = ablation_row({
        "key_frequencies": [3], "key_energy_share": 0.9, "unembedding_key_frequencies": [3],
        "embedding": {"full_val_acc": 1.0, "remove_key": key, "remove_random": random,
                      "shrink_to_same_energy": shrunk, "keep_only_key": 1.0,
                      "keep_only_random": [0.0], "remove_one": {"3": key}},
        "logits": {"remove_key": 0, "keep_only_key": 1, "remove_random": [1],
                   "variance_share_of_key": 0.9}})
    assert row["supported"] is ok


GOOD = {"n_heads": 2, "n_neurons": 15, "parameter_share": 0.2, "val_acc": 0.995,
        "n_random_beaten_on_accuracy": 95, "n_random_live_beaten_on_accuracy": 95,
        **{name: {k: {"mean": 0, "max": 0} for k in (
            "val_acc", "faithfulness", "completeness", "neuron_completeness")}
           for name in ("random", "random_live")}}


@pytest.mark.parametrize("change,ok", [
    ({}, True), ({"parameter_share": 0.26}, False), ({"val_acc": 0.98}, False),
    ({"n_random_beaten_on_accuracy": 94}, False),
    ({"n_random_live_beaten_on_accuracy": 94}, False), ({"n_heads": None}, False)])
def test_circuit_rule(change, ok):
    assert circuit_row({**GOOD, **change})["supported"] is ok


def test_one_failing_seed_fails_the_claim():
    result = collect([{"x": 1.0, "supported": True}, {"x": 3.0, "supported": False}])
    assert not result["supported_in_every_seed"] and result["n_supported"] == 1
    assert result["across_seeds"]["x"]["mean"] == 2 and "supported" not in result["across_seeds"]
