#!/usr/bin/env bash
# Train one run and analyse it.
# Usage: bash scripts/run_full_pipeline.sh RUN_NAME [training options, e.g. --seed 1]
set -euo pipefail
cd "$(dirname "$0")/.."

RUN="${1:?Usage: run_full_pipeline.sh RUN_NAME [training options]}"
shift
python src/training/train.py --run_name "$RUN" "$@"
python src/run_analysis.py --run "$RUN"
