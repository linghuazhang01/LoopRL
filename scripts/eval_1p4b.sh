#!/usr/bin/env bash
# Fixed nine-dataset Ouro-1.4B-Thinking evaluation. The prepared run root must
# contain eval_math_suite.py, frozen prompts, and base/fixed05/adaptive10 protocols.
# Usage: LOOPRL_EVAL_PYTHON=/path/to/python bash scripts/eval_1p4b.sh RUN_ROOT
# Internal worker entry: eval_1p4b.sh RUN_ROOT MODE RANK
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="${SCRIPT_DIR}/..${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-/usr/local/cuda-13.0/bin/ptxas}
export LOOPRL_EVAL_1P4B_CONFIG='{
  "model_id":"ByteDance/Ouro-1.4B-Thinking",
  "revision":"3aaa2224253a92ca45cf2e3d427c360e1ef9c93d",
  "weights_sha256":"6730581fd366f6d1689728c61637520228385cdfc17c0b24f19aa840b00565fb",
  "questions_sha256":"65f175b98d2b2b284c8706e00d341ecd4462ddfa003ac7a6e65f7cd2f6290a26",
  "datasets":{"aime24":30,"aime25":30,"aime26":30,"math500":500,"amc23":40,"olympiadbench":675,"minerva_math":272,"hmmt_feb25":30,"hmmt_nov25":30},
  "k":8,"max_new_tokens":16384,"max_model_len":17920,"loops":4,
  "dtype":"bfloat16","temperature":0.6,"top_p":0.95,"top_k":-1,
  "seed":42,"concurrency_per_gpu":16,"max_num_batched_tokens":32768,
  "gpu_memory_utilization":0.85,"tensor_parallel_size":1,
  "enforce_eager":false,"enable_chunked_prefill":true,
  "enable_prefix_caching":false,"async_scheduling":false,
  "world_size":8,"ref_loop":1,"space":"logits",
  "modes":{"base":0.0,"fixed05":0.5,"adaptive10":1.0}
}'
if [[ ${1:-} == --show-config ]]; then
  printf '%s\n' "$LOOPRL_EVAL_1P4B_CONFIG"
  exit 0
fi
exec "${LOOPRL_EVAL_PYTHON:-python}" "${SCRIPT_DIR}/eval_1p4b.py" "$@"
