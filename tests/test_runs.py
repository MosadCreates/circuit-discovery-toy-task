import pytest
import torch
import yaml

from src.data.modular_addition import split_tensors
from src.training.train import train
from src.utils.config import parse_args_and_config
from src.utils.context import load_context
from src.utils.model import ConfigMismatchError, build_model, load_checkpoint
from src.utils.runs import RunExistsError, create_run, read_json
from tests.conftest import TINY


def test_run_folder_is_complete(tiny_run, tiny_cfg):
    info, metrics = read_json(tiny_run / "run.json"), read_json(tiny_run / "metrics.json")
    assert info["status"] == "complete" and info["seed"] == TINY["seed"]
    assert info["git"]["commit"]
    assert yaml.safe_load((tiny_run / "config.yaml").read_text()) == tiny_cfg
    assert metrics["history"]["step"] == [0, 50, 100, 150, 200, 250, 300]
    saved = {f.name for f in (tiny_run / "checkpoints").iterdir()}
    assert saved == {"step_000000.pt", "step_000100.pt", "step_000300.pt", "final.pt"}


def test_existing_run_is_never_overwritten(tiny_run, runs_dir):
    before = (tiny_run / "metrics.json").read_bytes()
    with pytest.raises(RunExistsError):
        train(TINY, "tiny", runs_dir, verbose=False)
    assert (tiny_run / "metrics.json").read_bytes() == before


@pytest.mark.parametrize("name", ["", "../escape", "a/b", ".hidden"])
def test_bad_run_names_are_rejected(name, tmp_path):
    with pytest.raises(ValueError):
        create_run(name, TINY, tmp_path)


def test_failed_run_is_marked(tmp_path):
    with pytest.raises(FloatingPointError):
        train({**TINY, "lr": 1e30, "log_every": 1}, "bad", tmp_path, verbose=False)
    assert read_json(tmp_path / "bad" / "run.json")["status"].startswith("failed")


def test_same_seed_gives_same_history(tmp_path):
    cfg = {**TINY, "n_steps": 40, "log_every": 10}
    a, b = (read_json(train(cfg, n, tmp_path, verbose=False) / "metrics.json") for n in "ab")
    assert a == b


def test_metrics_match_the_checkpoint_of_the_same_step(tiny_run):
    history = read_json(tiny_run / "metrics.json")["history"]
    loaded = load_checkpoint(tiny_run / "checkpoints" / "step_000100.pt")
    for (x, y), key in zip(split_tensors(loaded.cfg), ("train_acc", "val_acc")):
        acc = (loaded.model(x)[:, -1].argmax(-1) == y).float().mean().item()
        assert acc == pytest.approx(history[key][history["step"].index(100)], abs=1e-6)


# --- config mismatch -------------------------------------------------------------------------

@pytest.mark.parametrize("key,value", [("p", 113), ("n_heads", 4), ("d_mlp", 512)])
def test_config_that_disagrees_with_checkpoint_fails(tiny_run, runs_dir, key, value):
    with pytest.raises(ConfigMismatchError, match=key):
        load_context("tiny", settings={key: value}, device="cpu", runs_dir=runs_dir)


def test_matching_config_is_accepted(tiny_run, runs_dir):
    ctx = load_context("tiny", settings={"p": 13}, device="cpu", runs_dir=runs_dir)
    assert ctx.p == 13


def test_checkpoint_config_that_disagrees_with_its_weights_fails(tiny_run, tmp_path):
    saved = torch.load(tiny_run / "checkpoints" / "final.pt", weights_only=True)
    saved["cfg"]["p"] = 11
    torch.save(saved, tmp_path / "x.pt")
    with pytest.raises(ConfigMismatchError, match="weights"):
        load_checkpoint(tmp_path / "x.pt")


def test_layer_norm_option_controls_the_model():
    names = lambda cfg: {n for n, _ in build_model(cfg).named_parameters()}
    without = names({**TINY, "layer_norm": False})
    assert not any("ln" in n for n in without)
    assert names({**TINY, "layer_norm": True}) - without == {
        f"{m}.{q}" for m in ("blocks.0.ln1", "blocks.0.ln2", "ln_final") for q in "wb"}
    assert names(TINY) == names({**TINY, "layer_norm": True})  # runs saved before the option


def test_layer_norm_setting_that_disagrees_with_the_weights_fails(tiny_run, tmp_path):
    saved = torch.load(tiny_run / "checkpoints" / "final.pt", weights_only=True)
    saved["cfg"]["layer_norm"] = not saved["cfg"]["layer_norm"]
    torch.save(saved, tmp_path / "x.pt")
    with pytest.raises(ConfigMismatchError, match="layer_norm"):
        load_checkpoint(tmp_path / "x.pt")


def test_edited_run_config_fails(tmp_path):
    run = train({**TINY, "n_steps": 1}, "r", tmp_path, verbose=False)
    (run / "config.yaml").write_text(yaml.safe_dump({**TINY, "n_steps": 1, "seed": 8}))
    with pytest.raises(ConfigMismatchError):
        load_context("r", device="cpu", runs_dir=tmp_path)


def test_analysis_uses_the_training_split(ctx):
    """The old code rebuilt the split from the analysis config's seed."""
    (train_x, _), (val_x, _) = ctx.split()
    expected = split_tensors(TINY)
    assert torch.equal(train_x, expected[0][0]) and torch.equal(val_x, expected[1][0])
    pairs = [set(map(tuple, x[:, :2].tolist())) for x in (train_x, val_x)]
    assert not pairs[0] & pairs[1] and len(pairs[0] | pairs[1]) == 13 * 13


def test_training_cli_requires_run_name_and_applies_overrides():
    with pytest.raises(SystemExit):
        parse_args_and_config([])
    cfg, name = parse_args_and_config(["--run_name", "x", "--seed", "5", "--device", "cpu"])
    assert name == "x" and cfg["seed"] == 5 and cfg["p"] == 113
