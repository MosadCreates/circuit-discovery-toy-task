"""Train one model with full-batch AdamW and save everything to results/runs/<name>/."""
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable CUDA maths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import torch.nn.functional as F

from src.data.modular_addition import split_tensors
from src.utils.config import parse_args_and_config
from src.utils.model import build_model
from src.utils.runs import RUNS_DIR, create_run, update_run, write_json


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def loss_and_accuracy(logits, labels):
    logits = logits[:, -1]
    return F.cross_entropy(logits, labels), (logits.argmax(-1) == labels).float().mean()


def summarise(history, threshold=0.99):
    def first(key):
        return next((s for s, a in zip(history["step"], history[key]) if a >= threshold), None)
    return {
        **{f"final_{k}": v[-1] for k, v in history.items()},
        "max_val_acc": max(history["val_acc"]),
        "first_step_train_acc_99": first("train_acc"),
        "first_step_val_acc_99": first("val_acc"),
    }


def train(cfg: dict, run_name: str, runs_dir=RUNS_DIR, verbose=True):
    """Step N always means "after N optimiser updates", for metrics and checkpoints alike."""
    run_dir = create_run(run_name, cfg, runs_dir)
    try:
        return _train(cfg, run_dir, verbose)
    except BaseException as error:
        update_run(run_dir, status=f"failed: {type(error).__name__}")
        raise


def _train(cfg, run_dir, verbose):
    device, n_steps = cfg["device"], cfg["n_steps"]
    set_seed(cfg["seed"])
    (x, y), (val_x, val_y) = split_tensors(cfg, device)
    model = build_model(cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    wandb_run = None
    if cfg.get("wandb_project"):
        import wandb
        wandb_run = wandb.init(project=cfg["wandb_project"], name=run_dir.name, config=cfg)

    save_steps = set(cfg.get("save_steps") or [])
    history = {k: [] for k in ("step", "train_loss", "train_acc", "val_loss", "val_acc")}
    start = time.time()

    for step in range(n_steps + 1):
        loss, acc = loss_and_accuracy(model(x), y)
        last = step == n_steps

        if step % cfg["log_every"] == 0 or step in save_steps or last:
            with torch.no_grad():
                val_loss, val_acc = loss_and_accuracy(model(val_x), val_y)
            row = dict(step=step, train_loss=loss.item(), train_acc=acc.item(),
                       val_loss=val_loss.item(), val_acc=val_acc.item())
            if not all(map(lambda v: abs(v) < float("inf"), row.values())):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            for key, value in row.items():
                history[key].append(value)
            if wandb_run:
                wandb_run.log(row, step=step)
            if verbose and (step % (cfg["log_every"] * 50) == 0 or last):
                print(f"Step {step:6d} | train loss {row['train_loss']:.4f} "
                      f"acc {row['train_acc']:.4f} | val loss {row['val_loss']:.4f} "
                      f"acc {row['val_acc']:.4f}", flush=True)

        if step in save_steps or last:
            payload = {"step": step, "val_acc": history["val_acc"][-1], "cfg": cfg,
                       "model_state_dict": model.state_dict()}
            torch.save(payload, run_dir / "checkpoints" / f"step_{step:06d}.pt")
            if last:
                torch.save(payload, run_dir / "checkpoints" / "final.pt")
            write_json(run_dir / "metrics.json",
                       {"summary": summarise(history), "history": history})

        if last:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    update_run(run_dir, status="complete", train_seconds=round(time.time() - start, 1))
    if wandb_run:
        wandb_run.finish()
    return run_dir


if __name__ == "__main__":
    config, name = parse_args_and_config()
    print(f"Saved run to {train(config, name)}")
