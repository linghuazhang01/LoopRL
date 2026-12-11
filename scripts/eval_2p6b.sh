#!/usr/bin/env bash
# Ouro-2.6B-Thinking: frozen nine-benchmark evaluation on eight GPUs.
# Requires the prepared run directory (sequence.py, worker.py, probe.py,
# eval_math_suite.py, code/, and per-mode data/protocol.json).
# Show the contract without touching GPUs: ./eval_2p6b.sh --show-config
# Launch once in the foreground: ./eval_2p6b.sh [prepared-run-directory]
set -euo pipefail

readonly DEFAULT_ROOT=/mnt/tidalfs-awsatl01-ren/dataset/pai/sz/zlh/looprl/eval_base26b_loopcd_sequential_20261119
readonly PYTHON=${LOOPRL_EVAL_PYTHON:-/opt/looprl-eval-b200/bin/python}
# CUDA build of torch / vLLM: cu130 (B200 results; H800 with driver >= 580) or cu129 (H800, older
# driver: configs/h800_cu129.requirements.txt). The protocol keys are the same; the build is checked
# exactly and printed, so results from different builds stay distinguishable.
readonly CUDA_BUILD=${LOOPRL_EVAL_CUDA_BUILD:-cu130}
case "$CUDA_BUILD" in
  cu130) readonly VLLM_VERSION=0.24.0 PTXAS_DEFAULT=/usr/local/cuda-13.0/bin/ptxas ;;
  # older driver: no CUDA 13 ptxas (its cubins need driver >= 580); Triton's bundled ptxas
  cu129) readonly VLLM_VERSION=0.24.0+cu129 PTXAS_DEFAULT= ;;
  *) echo "LOOPRL_EVAL_CUDA_BUILD must be cu130 or cu129" >&2; exit 2 ;;
esac
readonly ORDER='base fixed05 adaptive15'
readonly GPU_IDS=0,1,2,3,4,5,6,7
readonly N=8 SEED=42 MAX_TOKENS=16384 LOOPS=4 CONCURRENCY=16
readonly TEMPERATURE=0.6 TOP_P=0.95 TOP_K=-1
readonly MEMORY=0.85 BATCHED_TOKENS=32768 MAX_MODEL_LEN=17920
readonly MODEL_ID=ByteDance/Ouro-2.6B-Thinking
readonly REVISION=f1edd81e7ac41355db670500ceaf204e0f73af68
readonly WEIGHTS_SHA=c506a79247dc51fc0400d789365c3d43932f718abce9810f3606ace47d0a3080
readonly DATASETS='aime24:30 aime25:30 aime26:30 math500:500 amc23:40 olympiadbench:675 minerva_math:272 hmmt_feb25:30 hmmt_nov25:30'
if [[ ${1:-} == --show-config ]]; then
  cat <<EOF
model=$MODEL_ID revision=$REVISION
order=$ORDER
modes: base omega=0; fixed05 omega=0.5; adaptive15 omega_max=1.5
LoopCD: logits space, ref_loop=1, source_loop=4, delta_cap=none
datasets=$DATASETS
questions=1637 responses_per_group=13096
n=$N seed=$SEED max_tokens=$MAX_TOKENS loops=$LOOPS
temperature=$TEMPERATURE top_p=$TOP_P top_k=$TOP_K
gpus=$GPU_IDS tensor_parallel_size=1 concurrency_per_gpu=$CONCURRENCY
cuda_graph=enabled enforce_eager=false async_scheduling=false
memory_fraction=$MEMORY max_num_batched_tokens=$BATCHED_TOKENS max_model_len=$MAX_MODEL_LEN
KV policy=actual-token scheduling with recompute preemption
python=$PYTHON
triton_ptxas=${TRITON_PTXAS_PATH:-${PTXAS_DEFAULT:-<bundled>}}
versions: torch=2.11.0+$CUDA_BUILD vllm=$VLLM_VERSION transformers=5.9.0 verl=0.9.1 math-verify=0.8.0
EOF
  exit 0
fi
[[ $# -le 1 ]] || { echo 'Usage: eval_2p6b.sh [prepared-run-directory | --show-config]' >&2; exit 2; }
readonly RUN_ROOT=${1:-$DEFAULT_ROOT}
export PYTHONPATH="$RUN_ROOT/code"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
if [[ -n ${TRITON_PTXAS_PATH:-$PTXAS_DEFAULT} ]]; then
  export TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-$PTXAS_DEFAULT}
fi
export VLLM_ENABLE_V1_MULTIPROCESSING=0

"$PYTHON" - "$RUN_ROOT" "$CUDA_BUILD" "$VLLM_VERSION" <<'PY'
import hashlib, importlib.metadata as md, json, pathlib, subprocess, sys
r = pathlib.Path(sys.argv[1]).resolve()
assert not (r/'submission.json').exists(), 'Existing submission: inspect receipt; do not duplicate launch'
for f in ('sequence.py', 'worker.py', 'probe.py', 'eval_math_suite.py'):
    assert (r/f).is_file(), f'Missing prepared runner: {f}'
versions = {'torch':f'2.11.0+{sys.argv[2]}','vllm':sys.argv[3],'transformers':'5.9.0','verl':'0.9.1','math-verify':'0.8.0'}
got = {k:md.version(k) for k in versions}
assert got == versions, f'runtime {got} != {versions}'
gpus = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
import os
print('runtime', got, 'gpus:', gpus.splitlines()[0], 'x', len(gpus.splitlines()),
      'triton_ptxas:', os.environ.get('TRITON_PTXAS_PATH', '<bundled>'), flush=True)
expected = dict(model_id='ByteDance/Ouro-2.6B-Thinking', revision='f1edd81e7ac41355db670500ceaf204e0f73af68',
    weights_sha256='c506a79247dc51fc0400d789365c3d43932f718abce9810f3606ace47d0a3080',
    questions=1637, responses=13096, k=8, max_new_tokens=16384, loops=4,
    temperature=0.6, top_p=0.95, top_k=-1, dtype='bfloat16', tensor_parallel_size=1,
    concurrency_per_gpu=16, max_num_batched_tokens=32768, gpu_memory_utilization=0.85,
    max_model_len=17920, enforce_eager=False)
datasets = dict(aime24=30,aime25=30,aime26=30,math500=500,amc23=40,olympiadbench=675,minerva_math=272,hmmt_feb25=30,hmmt_nov25=30)
data_hashes = set()
for mode, omega, adaptive in [('base',0,False),('fixed05',0.5,False),('adaptive15',1.5,True)]:
    p = json.loads((r/mode/'protocol.json').read_text())
    for k,v in expected.items():
        assert p.get(k) == v, f'{mode}: {k} must be {v!r}, got {p.get(k)!r}'
    assert p['datasets'] == datasets
    assert p['loop_cd'] == dict(omega=omega, adaptive=adaptive, ref_loop=1, space='logits')
    assert hashlib.sha256((r/'eval_math_suite.py').read_bytes()).hexdigest() == p['source_sha256']
    h = hashlib.sha256((r/mode/'data/questions.jsonl').read_bytes()).hexdigest()
    assert h == p['questions_sha256']; data_hashes.add(h)
assert len(data_hashes) == 1, 'All three modes must use identical tokenized questions'
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU occupied'
print('Frozen 2.6B protocol verified. Starting sequential controller.', flush=True)
PY
exec "$PYTHON" -u "$RUN_ROOT/sequence.py"
