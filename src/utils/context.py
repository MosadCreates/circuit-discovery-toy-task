"""Shared start-up for every analysis script: load a run and check it is what it claims."""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data.modular_addition import ModularAdditionDataset, split_tensors
from src.utils.config import load_yaml
from src.utils.model import ConfigMismatchError, build_model, load_checkpoint
from src.utils.runs import git_state, resolve_run, write_json


@dataclass
class Context:
    model: object
    cfg: dict          # training config stored in the checkpoint
    step: int
    device: str
    run_dir: Path
    out_dir: Path
    settings: dict     # analysis settings (sample counts, seeds)

    @property
    def p(self):
        return self.cfg["p"]

    def split(self):
        """((train inputs, labels), (val inputs, labels)) exactly as used in training."""
        return split_tensors(self.cfg, self.device)

    def all_pairs(self):
        data = ModularAdditionDataset(self.p)
        return data.inputs.to(self.device), data.labels.to(self.device)

    def untrained_models(self, n=5):
        """Same architecture, fresh random weights: the baseline for 'learned' structure."""
        return [build_model({**self.cfg, "seed": 1000 + i}, self.device) for i in range(n)]

    def save_json(self, name, data):
        path = self.out_dir / f"{name}.json"
        write_json(path, {"run": self.run_dir.name, "checkpoint_step": self.step, "p": self.p,
                          "code": git_state(), **data})
        print(f"Saved {path}")

    def save_figure(self, fig, name):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{name}.png"
        if fig.get_layout_engine() is None:
            fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


def load_context(run, checkpoint="final", settings=None, device=None, tolerance=0.01, **kwargs):
    """Load a run. `settings` may name p or shapes; if so they must match the checkpoint."""
    settings = settings or {}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = resolve_run(run, **kwargs)
    path = run_dir / "checkpoints" / f"{checkpoint}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist. Checkpoints are not stored in git, so train a model first: "
            "python src/training/train.py --run_name NEW_NAME --seed 0")
    loaded = load_checkpoint(path, device, settings)
    if loaded.cfg != load_yaml(run_dir / "config.yaml"):
        raise ConfigMismatchError(f"{run_dir}/config.yaml differs from the checkpoint's config")

    out_dir = run_dir / "analysis"
    if checkpoint != "final":
        out_dir = out_dir / checkpoint
    ctx = Context(loaded.model, loaded.cfg, loaded.step, device, run_dir, out_dir, settings)

    # The loaded model must reproduce the accuracy recorded during training.
    x, y = ctx.split()[1]
    with torch.no_grad():
        acc = (loaded.model(x)[:, -1].argmax(-1) == y).float().mean().item()
    if abs(acc - loaded.val_acc) > max(tolerance, 1.5 / len(y)):
        raise ConfigMismatchError(
            f"Loaded model gets {acc:.4f} validation accuracy, training recorded "
            f"{loaded.val_acc:.4f}")
    return ctx


def context_from_args(default_config, description=None, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", required=True, help="Run name under results/runs/")
    parser.add_argument("--checkpoint", default="final", help="e.g. final or step_001000")
    parser.add_argument("--config", default=default_config, help="Analysis settings YAML")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    ctx = load_context(args.run, args.checkpoint, load_yaml(args.config), args.device)
    print(f"Run '{ctx.run_dir.name}', step {ctx.step}: p={ctx.p}, "
          f"{ctx.cfg['n_heads']} heads, {ctx.cfg['d_mlp']} neurons")
    return ctx
