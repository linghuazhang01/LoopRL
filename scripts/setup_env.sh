#!/usr/bin/env bash
# Create the training venv (CPython 3.12; verl 0.9.1, vLLM 0.24.0, torch 2.11.0) and run CPU-only
# import checks.
#   bash setup_env.sh <venv dir> [cu130|cu129]      (UV=/path/to/uv to pick a uv binary)
#   cu130 (default): configs/b200.requirements.txt, CUDA 13.0 wheels, driver >= 580
#                    (B200; H800 with a driver >= 580 or cuda-compat-13-0 on R535 / R570).
#   cu129:           configs/h800_cu129.requirements.txt, the same versions as CUDA 12.9 wheels,
#                    for an H800 host whose driver is older than 580.
# flash-attn 2.8.3 has no wheel for torch 2.11, so it is compiled in a second step against the
# installed torch (no build isolation). That needs an nvcc of the same CUDA major version as torch
# in $CUDA_HOME (default /usr/local/cuda) and takes a while; FLASH_ATTN_CUDA_ARCHS picks the GPU
# architectures (default "90;100", one build for H800 and B200, when nvcc >= 12.8; "90" with an
# older nvcc 12.x), MAX_JOBS the parallel compiles (unset: flash-attn's own memory-aware default,
# each job needs about 9 GB of RAM). FLASH_ATTN_WHEEL=<file.whl> installs a wheel built earlier
# for the same torch build (a cu129 wheel does not work in a cu130 venv) instead.
# Driver check: cu130 refuses a driver < 580 unless the CUDA 13 forward-compat libcuda
# (cuda-compat-13-0, R535 / R570 datacenter drivers) is on LD_LIBRARY_PATH; LOOPRL_IGNORE_DRIVER=1
# skips the check (e.g. building on a different machine than the one that trains).
set -euo pipefail
VENV="${1:?Usage: $0 <venv dir> [cu130|cu129]}"
VARIANT="${2:-cu130}"
UV="${UV:-$(command -v uv || true)}"
[[ -x "$UV" ]] || { echo "uv not found; install it (https://docs.astral.sh/uv/) or set UV=" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
case "$VARIANT" in
  cu130) REQUIREMENTS="$HERE/../configs/b200.requirements.txt"; CUDA_MAJOR=13; MIN_DRIVER=580 ;;
  cu129) REQUIREMENTS="$HERE/../configs/h800_cu129.requirements.txt"; CUDA_MAJOR=12; MIN_DRIVER=575.57.08 ;;
  *) echo "variant must be cu130 or cu129, got $VARIANT" >&2; exit 2 ;;
esac
[[ -f "$REQUIREMENTS" ]] || { echo "requirements file not found: $REQUIREMENTS" >&2; exit 2; }
[[ ! -e "$VENV" ]] || { echo "$VENV exists; refusing to overwrite" >&2; exit 2; }
FLASH_ATTN_PIN="$(grep -E '^flash-attn==' "$REQUIREMENTS" | head -1 || true)"
[[ -n "$FLASH_ATTN_PIN" ]] || { echo "no flash-attn== pin in $REQUIREMENTS" >&2; exit 2; }

# true when version $1 < version $2
version_lt() { [[ "$1" != "$2" && "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$1" ]]; }

# Driver check where a driver is visible (a CPU-only build host has none: skipped).
if command -v nvidia-smi >/dev/null 2>&1 \
    && DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)" \
    && [[ -n "$DRIVER" ]]; then
  echo "GPU driver $DRIVER ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"
  if [[ "$VARIANT" == cu130 ]] && version_lt "$DRIVER" "$MIN_DRIVER"; then
    COMPAT=""
    IFS=: read -r -a LIB_DIRS <<< "${LD_LIBRARY_PATH:-}"
    for dir in ${LIB_DIRS[@]+"${LIB_DIRS[@]}"}; do
      if [[ "$dir" == *cuda-13*/compat* ]] && compgen -G "$dir/libcuda.so.*" >/dev/null; then
        COMPAT="$dir"
      fi
    done
    if [[ -n "$COMPAT" ]]; then
      echo "driver $DRIVER < 580: using the CUDA 13 forward-compat libcuda in $COMPAT" \
           "(keep it on LD_LIBRARY_PATH when training)"
    elif [[ "${LOOPRL_IGNORE_DRIVER:-0}" == 1 ]]; then
      echo "warning: driver $DRIVER < 580, check skipped (LOOPRL_IGNORE_DRIVER=1)" >&2
    else
      echo "driver $DRIVER < 580: CUDA 13.0 wheels need driver >= 580, or cuda-compat-13-0 with" \
           "/usr/local/cuda-13.0/compat on LD_LIBRARY_PATH; otherwise use 'bash $0 $VENV cu129'" \
           "(LOOPRL_IGNORE_DRIVER=1 skips this check)" >&2
      exit 2
    fi
  elif [[ "$VARIANT" == cu129 ]] && version_lt "$DRIVER" "$MIN_DRIVER"; then
    echo "warning: driver $DRIVER < $MIN_DRIVER: CUDA 12.9 runs only under minor-version" \
         "compatibility (or cuda-compat-12-9)" >&2
  fi
fi

"$UV" python install 3.12
PY="$("$UV" python find --managed-python 3.12)"
INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
[[ -f "$INC/Python.h" ]] || { echo "Python.h missing under $INC" >&2; exit 2; }
"$UV" venv --python "$PY" "$VENV"

# Step 1: everything except flash-attn.
REQ_NO_FA="$(mktemp)"
trap 'rm -f "$REQ_NO_FA"' EXIT
grep -vE '^flash-attn==' "$REQUIREMENTS" > "$REQ_NO_FA"
"$UV" pip install --index-strategy unsafe-best-match --python "$VENV/bin/python" -r "$REQ_NO_FA"

# Step 2: flash-attn against the installed torch (its setup.py imports torch).
if [[ -n "${FLASH_ATTN_WHEEL:-}" ]]; then
  "$UV" pip install --python "$VENV/bin/python" --no-deps "$FLASH_ATTN_WHEEL"
else
  CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  NVCC="$CUDA_HOME/bin/nvcc"
  [[ -x "$NVCC" ]] || { echo "flash-attn build needs nvcc $CUDA_MAJOR.x: $NVCC not found" \
                             "(set CUDA_HOME, or FLASH_ATTN_WHEEL=<prebuilt wheel>)" >&2; exit 2; }
  NVCC_RELEASE="$("$NVCC" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p')"
  [[ "${NVCC_RELEASE%%.*}" == "$CUDA_MAJOR" ]] || {
    echo "$NVCC is CUDA ${NVCC_RELEASE:-?}; torch +$VARIANT needs nvcc $CUDA_MAJOR.x" >&2; exit 2; }
  # flash-attn emits sm_100 only with nvcc >= 12.8 (and drops it silently otherwise)
  if version_lt "$NVCC_RELEASE" 12.8; then FA_ARCHS_DEFAULT="90"; else FA_ARCHS_DEFAULT="90;100"; fi
  export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-$FA_ARCHS_DEFAULT}"
  if [[ ";$FLASH_ATTN_CUDA_ARCHS;" == *";100;"* ]] && version_lt "$NVCC_RELEASE" 12.8; then
    echo "sm_100 needs nvcc >= 12.8 (found $NVCC_RELEASE); set FLASH_ATTN_CUDA_ARCHS=90" >&2; exit 2
  fi
  echo "building $FLASH_ATTN_PIN for archs $FLASH_ATTN_CUDA_ARCHS with nvcc $NVCC_RELEASE"
  "$UV" pip install --python "$VENV/bin/python" wheel ninja psutil packaging einops
  [[ -z "${MAX_JOBS:-}" ]] || export MAX_JOBS
  # --no-cache: uv keys a built sdist on the sdist alone, not on the venv's torch build or archs
  CUDA_HOME="$CUDA_HOME" FLASH_ATTENTION_FORCE_BUILD=TRUE \
    "$UV" pip install --python "$VENV/bin/python" --no-build-isolation --no-cache "$FLASH_ATTN_PIN"
fi

CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" - "$CUDA_MAJOR" <<'PY'
import importlib
import sys
for m in ["torch", "vllm", "verl", "transformers", "flash_attn", "bitsandbytes", "ray",
          "omegaconf", "wandb"]:
    print(f"{m:13s}", getattr(importlib.import_module(m), "__version__", "?"))
import setuptools  # noqa: F401  (torch.utils.cpp_extension)
import flash_attn_2_cuda  # noqa: F401  (the compiled extension loads against this torch)
import torch
from vllm.model_executor.models.registry import ModelRegistry
# compiled architectures; torch.cuda.get_arch_list() is empty without a visible GPU
archs = (torch._C._cuda_getArchFlags() or "").split()
print("torch CUDA   ", torch.version.cuda, archs)
assert torch.version.cuda.split(".")[0] == sys.argv[1], "torch CUDA major differs from the variant"
assert "sm_90" in archs, "torch build lacks sm_90 (H800)"
assert "OuroForCausalLM" in ModelRegistry.get_supported_archs(), "vLLM lacks Ouro support"
print("ENV_OK")
PY
