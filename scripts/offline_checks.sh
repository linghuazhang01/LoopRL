#!/usr/bin/env bash
# Offline checks A, R and check 1 in one command (runbook:
# experiment_method/merged-loop-rl/iterations/iter-02/offline_checks.md). No training; seeds 42.
#
#   bash scripts/offline_checks.sh <work dir> [GPU0,GPU1,GPU2]
#
# GPU0: fixed prefixes, then teacher_probe (and the fp32 recheck of rule R); GPU1 / GPU2: check 1
# at w = 0.5 / 1.0. Inputs come from Hugging Face (fetch_inputs; needs HF_TOKEN in env.local or a
# huggingface-cli login). Optional environment:
#   LOOPRL_MODEL_DIR  an existing prepared model dir (default: built under <work dir>/inputs)
#   ANCHOR_DIRS       extra checkpoints for A / R, e.g. "anchor28=/p/anchor_after_step_28,..."
#   PYTHON            interpreter of the training environment (default: python)
# Re-running continues: a finished step is skipped; an unfinished output dir is moved aside to
# <dir>.incomplete.<time>. Everything is logged under <work dir>/logs; the report is
# <work dir>/report (decision.json and the summary files) and <work dir>/report.tar.gz.
set -euo pipefail

[[ $# -ge 1 ]] || { echo "usage: $0 <work dir> [GPU0,GPU1,GPU2]" >&2; exit 2; }
ROOT=$(mkdir -p "$1" && cd "$1" && pwd)
IFS=, read -r G0 G1 G2 <<< "${2:-0,1,2}"
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON:-python}
export PYTHONPATH="$REPO/code:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0
mkdir -p "$ROOT/logs"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$ROOT/logs/steps.log"; }

# run_step <done file> <output dir> <log name> <command...>: skip when done, else move a partial
# output aside and run
run_step() {
  local done=$1 out=$2 name=$3; shift 3
  if [[ -f "$done" ]]; then log "skip $name (done)"; return 0; fi
  if [[ -e "$out" ]]; then mv "$out" "$out.incomplete.$(date +%s)"; fi
  log "start $name"
  "$@" > "$ROOT/logs/$name.log" 2>&1 || { log "FAILED $name (see logs/$name.log)"; return 1; }
  log "done $name"
}

cd "$REPO"
log "commit $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') modified files"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tee -a "$ROOT/logs/steps.log"

# 0. inputs (Hugging Face)
run_step "$ROOT/inputs/inputs.json" "$ROOT/inputs.partial" fetch_inputs \
  "$PY" -m looprl_method.offline.fetch_inputs --root "$ROOT/inputs" \
  ${LOOPRL_MODEL_DIR:+--model-dir "$LOOPRL_MODEL_DIR"}
get() { "$PY" -c "import json,sys; d=json.load(open('$ROOT/inputs/inputs.json')); print(eval(sys.argv[1]))" "$1"; }
MODEL=$(get 'd["model_dir"]')
FROZEN=$(get 'd["checkpoints"]["frozen100"]["dir"]')
GRPO=$(get 'd["checkpoints"]["grpo100"]["dir"]')
TRAIN=$(get 'd["train_file"]')
QUESTIONS=$(get 'd["test_questions"]')
CKPTS=(--checkpoint "frozen100=$FROZEN" --checkpoint "grpo100=$GRPO")
if [[ -n "${ANCHOR_DIRS:-}" ]]; then
  IFS=, read -ra extra <<< "$ANCHOR_DIRS"
  for spec in "${extra[@]}"; do CKPTS+=(--checkpoint "$spec"); done
fi

# 1. replayed training order and slices (CPU; checked against the four runs' wandb lengths)
M=$ROOT/dev_manifest
run_step "$M/manifest.json" "$M" dev_manifest \
  "$PY" -m looprl_method.offline.dev_manifest --train-file "$TRAIN" --tokenizer "$MODEL" \
  --test-questions "$QUESTIONS" --out "$M"

# 2. GPU work: prefixes -> probe on GPU0, check 1 on GPU1 / GPU2, in parallel
probe_chain() (
  export CUDA_VISIBLE_DEVICES=$G0
  run_step "$ROOT/prefixes_base/summary.json" "$ROOT/prefixes_base" prefixes \
    "$PY" -m looprl_method.offline.sample --model "$MODEL" --slice "$M/health.jsonl" \
    --max-problems 256 --prompt train --temperature 1.0 --top-p 1.0 --n 1 --save-token-ids \
    --out "$ROOT/prefixes_base" &&
  run_step "$ROOT/probe_bf16/done" "$ROOT/probe_bf16" probe_bf16 \
    bash -c '"$@" && touch "'"$ROOT"'/probe_bf16/done"' _ \
    "$PY" -m looprl_method.offline.teacher_probe --model-dir "$MODEL" \
    --prefixes "$ROOT/prefixes_base/samples.jsonl" --noise-floor "${CKPTS[@]}" \
    --out "$ROOT/probe_bf16"
)
check1() (  # $1 = omega, $2 = GPU
  export CUDA_VISIBLE_DEVICES=$2
  run_step "$ROOT/check1_w$1/summary.json" "$ROOT/check1_w$1" "check1_w$1" \
    "$PY" -m looprl_method.offline.sample --model "$MODEL" --slice "$M/health.jsonl" \
    --max-problems 512 --prompt eval --omega "$1" --n 4 --temperature 0.6 --top-p 0.95 \
    --out "$ROOT/check1_w$1"
)
probe_chain & P0=$!
check1 0.5 "$G1" & P1=$!
check1 1.0 "$G2" & P2=$!
status=0
wait $P0 || status=1
wait $P1 || status=1
wait $P2 || status=1
[[ $status -eq 0 ]] || { log "a GPU step failed; fix it and re-run the same command"; exit 1; }

# 3. rule R condition 4: fp32 recheck of the checkpoints meeting condition 1 (if at least two)
read -ra R1 <<< "$("$PY" -m looprl_method.offline.decide --probe "$ROOT/probe_bf16/summary.json" --list-r1 | tr '\n' ' ')"
RECHECK=()
if [[ ${#R1[@]} -ge 2 ]]; then
  for spec in "${CKPTS[@]}"; do
    if [[ $spec == --checkpoint ]]; then continue; fi
    for name in "${R1[@]}"; do
      if [[ ${spec%%=*} == "$name" ]]; then RECHECK+=(--checkpoint "$spec"); fi
    done
  done
  for tag in probe_fp32 probe_bf16_64; do
    if [[ $tag == probe_fp32 ]]; then dt=fp32; else dt=bf16-autocast; fi
    (
      export CUDA_VISIBLE_DEVICES=$G0
      run_step "$ROOT/$tag/done" "$ROOT/$tag" "$tag" \
        bash -c '"$@" && touch "'"$ROOT/$tag"'/done"' _ \
        "$PY" -m looprl_method.offline.teacher_probe --model-dir "$MODEL" \
        --prefixes "$ROOT/prefixes_base/samples.jsonl" "${RECHECK[@]}" --max-prefixes 64 \
        --dtype "$dt" --out "$ROOT/$tag"
    )
  done
else
  log "rule R: fewer than two checkpoints meet condition 1; no fp32 recheck"
fi

# 4. check 1 comparison and the decision rules
run_step "$ROOT/check1_w1.0_vs_w0.5.json" "$ROOT/check1_w1.0_vs_w0.5.json.partial" compare \
  "$PY" -m looprl_method.offline.compare_evals --a "$ROOT/check1_w0.5" --b "$ROOT/check1_w1.0" \
  --rule check1 --out "$ROOT/check1_w1.0_vs_w0.5.json"
"$PY" -m looprl_method.offline.decide --probe "$ROOT/probe_bf16/summary.json" \
  --probe-fp32 "$ROOT/probe_fp32/summary.json" --probe-bf16-64 "$ROOT/probe_bf16_64/summary.json" \
  --check1 "$ROOT/check1_w1.0_vs_w0.5.json" --out "$ROOT/decision.json" > "$ROOT/logs/decide.log"

# 5. report
R=$ROOT/report
mkdir -p "$R"
cp "$ROOT/decision.json" "$ROOT/inputs/inputs.json" "$M/manifest.json" "$ROOT/check1_w1.0_vs_w0.5.json" "$R/"
cp "$ROOT/logs/steps.log" "$R/"
for d in prefixes_base check1_w0.5 check1_w1.0; do cp "$ROOT/$d/summary.json" "$R/$d.summary.json"; done
for d in probe_bf16 probe_fp32 probe_bf16_64; do
  [[ -f "$ROOT/$d/summary.json" ]] && cp "$ROOT/$d/summary.json" "$R/$d.summary.json"
done
tar -czf "$ROOT/report.tar.gz" -C "$ROOT" report
log "report: $R ($ROOT/report.tar.gz)"
"$PY" -c "import json; d=json.load(open('$ROOT/decision.json')); print(json.dumps({k: d[k]['conclusion'] for k in ('A','R') } | {'check1': (d['check1'] or {}).get('conclusion'), 'options': d['options']}, indent=2))"
