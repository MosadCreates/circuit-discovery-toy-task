"""Run every analysis on one trained run. Loads the model once; stops on the first error."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.analysis import (attention_patterns, direct_logit_attribution, embedding_analysis,
                          frequency_ablation, logit_lens, minimal_circuit, neuron_analysis, training_curves,
                          weight_analysis)
from src.patching import head_patch, mlp_patch, path_patch, residual_stream_patch
from src.utils.config import load_yaml
from src.utils.context import load_context

ANALYSIS = (embedding_analysis, frequency_ablation, neuron_analysis, attention_patterns,
            logit_lens, direct_logit_attribution, weight_analysis, minimal_circuit)
PATCHING = (residual_stream_patch, head_patch, mlp_patch, path_patch)


def run_all(run, checkpoint="final", device=None,
            analysis_config="configs/analysis/default.yaml",
            patching_config="configs/patching/default.yaml", **kwargs):
    ctx = None
    for config, modules in ((analysis_config, ANALYSIS), (patching_config, PATCHING)):
        ctx = load_context(run, checkpoint, load_yaml(config), device, **kwargs)
        for module in modules:
            print(f"== {module.__name__.split('.')[-1]}")
            module.main(ctx)
    training_curves.main(ctx.run_dir)
    return ctx


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run name under results/runs/")
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run_all(args.run, args.checkpoint, args.device)
