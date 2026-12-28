import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib

matplotlib.use("Agg")
import pytest

from src.training.train import train
from src.utils.context import load_context

TINY = dict(p=13, n_layers=1, n_heads=2, d_model=32, d_mlp=64, lr=1e-3, weight_decay=0.5,
            n_steps=300, seed=7, val_split=0.3, device="cpu", log_every=50, save_steps=[0, 100])


@pytest.fixture(scope="session", params=[True, False], ids=["layernorm", "no_layernorm"])
def tiny_cfg(request):
    """Every test that uses a trained model runs once with LayerNorm and once without."""
    return {**TINY, "layer_norm": request.param}


@pytest.fixture(scope="session")
def runs_dir(tiny_cfg, tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(scope="session")
def tiny_run(tiny_cfg, runs_dir):
    """A small model trained well enough to have a real clean-corrupted gap."""
    return train(tiny_cfg, "tiny", runs_dir, verbose=False)


@pytest.fixture
def ctx(tiny_run, runs_dir):
    return load_context("tiny", runs_dir=runs_dir, device="cpu")
