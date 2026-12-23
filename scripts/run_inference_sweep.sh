#!/usr/bin/env bash
# One node, 8x H800. Runs AIME24, AIME25, HMMT Feb25 and HMMT Nov25 one after another; each finishes
# all its conditions before the next starts. Narrow with --suite aime|hmmt or --batch 1|2|3.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0
exec "${LOOPRL_EVAL_PYTHON:-python}" -m rltt_baseline.inference_sweep "$@"
