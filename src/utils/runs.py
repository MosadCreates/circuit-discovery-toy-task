"""One folder per training run: results/runs/<name>/.

    config.yaml      exact settings used
    run.json         git commit, seed, library versions, device, status
    metrics.json     training history
    checkpoints/     step_XXXXXX.pt and final.pt
    analysis/        figures and JSON written by the analysis scripts
"""
import json
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "results" / "runs"


class RunExistsError(FileExistsError):
    """Raised instead of overwriting an earlier run."""


def write_json(path, data):
    """Write via a temporary file, so an interrupted write cannot corrupt results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state():
    """Commit hash, and whether tracked files differ from that commit."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": _git("rev-parse", "HEAD"),
            "uncommitted_changes": None if status is None else bool(status)}


def create_run(name, cfg, runs_dir=RUNS_DIR):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name or ""):
        raise ValueError(f"Invalid run name {name!r}: use letters, digits, '.', '_' and '-'")
    run_dir = Path(runs_dir) / name
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise RunExistsError(
            f"Run '{name}' already exists at {run_dir}. Choose another --run_name; "
            "existing runs are never overwritten."
        ) from None
    (run_dir / "checkpoints").mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    on_gpu = str(cfg["device"]).startswith("cuda")
    write_json(run_dir / "run.json", {
        "name": name,
        "status": "running",
        "seed": cfg["seed"],
        "git": git_state(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": cfg["device"],
        "gpu": torch.cuda.get_device_name() if on_gpu else None,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformer_lens": version("transformer-lens")},
    })
    return run_dir


def update_run(run_dir, **fields):
    path = Path(run_dir) / "run.json"
    write_json(path, {**read_json(path), **fields})


def resolve_run(run, runs_dir=RUNS_DIR):
    """Accept a run name or a path to a run folder."""
    for candidate in (Path(runs_dir) / run, Path(run)):
        if (candidate / "config.yaml").is_file():
            return candidate
    raise FileNotFoundError(f"No run called '{run}' in {runs_dir}")
