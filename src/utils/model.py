"""Build models and load checkpoints. The checkpoint is the only source of p and shape."""
from dataclasses import dataclass

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

ARCH_KEYS = ("p", "n_layers", "n_heads", "d_model", "d_mlp")


class ConfigMismatchError(ValueError):
    """Raised when a config, checkpoint config and saved weights disagree."""


@dataclass
class Loaded:
    model: HookedTransformer
    cfg: dict
    step: int
    val_acc: float


def has_layer_norm(cfg):
    """Runs saved before this option existed all used LayerNorm."""
    return cfg.get("layer_norm", True)


def final_norm(model, x):
    """The last step before the unembedding: LayerNorm, or nothing if the model has none."""
    return x if model.cfg.normalization_type is None else model.ln_final(x)


def build_model(cfg, device=None):
    if cfg["d_model"] % cfg["n_heads"]:
        raise ConfigMismatchError("d_model must be divisible by n_heads")
    return HookedTransformer(HookedTransformerConfig(
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_model=cfg["d_model"],
        d_head=cfg["d_model"] // cfg["n_heads"],
        d_mlp=cfg["d_mlp"],
        d_vocab=cfg["p"] + 1,
        n_ctx=3,
        act_fn="relu",
        init_weights=True,
        normalization_type="LN" if has_layer_norm(cfg) else None,
        attention_dir="bidirectional",
        default_prepend_bos=False,
        seed=cfg["seed"],
        device=str(device or cfg.get("device") or "cpu"),
    ))


def check_expected(cfg, expected):
    """Every architecture key named in `expected` must equal the checkpoint's value."""
    wrong = [f"{k}: checkpoint has {cfg[k]}, config says {expected[k]}"
             for k in ARCH_KEYS if expected.get(k) is not None and expected[k] != cfg[k]]
    if wrong:
        raise ConfigMismatchError("Config does not match checkpoint (" + "; ".join(wrong) + ")")


def load_checkpoint(path, device="cpu", expected=None):
    saved = torch.load(path, map_location=device, weights_only=True)
    cfg = saved["cfg"]
    missing = [k for k in (*ARCH_KEYS, "seed", "val_split") if k not in cfg]
    if missing:
        raise ConfigMismatchError(f"Checkpoint config is missing {missing}")
    check_expected(cfg, expected or {})

    # Compare the claimed shape with the actual weights.
    w = saved["model_state_dict"]
    heads, d_model, _ = w["blocks.0.attn.W_Q"].shape
    actual = {"p": w["embed.W_E"].shape[0] - 1, "n_heads": heads, "d_model": d_model,
              "d_mlp": w["blocks.0.mlp.W_in"].shape[1],
              "n_layers": len({k.split(".")[1] for k in w if k.startswith("blocks.")})}
    wrong = [f"{k}: config {cfg[k]}, weights {actual[k]}" for k in ARCH_KEYS if cfg[k] != actual[k]]
    if has_layer_norm(cfg) != ("ln_final.w" in w):
        wrong.append(f"layer_norm: config {has_layer_norm(cfg)}, weights {'ln_final.w' in w}")
    if wrong:
        raise ConfigMismatchError("Checkpoint config does not match its weights ("
                                  + "; ".join(wrong) + ")")

    model = build_model(cfg, device)
    model.load_state_dict(w)
    model.eval()
    return Loaded(model, cfg, saved["step"], saved["val_acc"])
