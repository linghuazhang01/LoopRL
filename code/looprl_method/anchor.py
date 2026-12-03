"""Write the actor's current weights as a model directory: the refreshed OPD anchor.

``opd.teacher: refresh`` (``looprl_method.refresh``) moves the teacher's anchor to the current
model. The actor worker (``verl09_workers.refresh_opd_anchor``) gathers the FSDP actor's full state
dict on rank 0 (``full_state_dict``: verl's own HF-export helper, FSDP1 or FSDP2), and
``write_model_dir`` writes it next to copies of every non-weight file of the model
directory the run started from (``config.json``, the modeling code, tokenizer files), so the teacher
engine can be rebuilt from it exactly as the frozen anchor is built from ``model.path``. The
parameters are saved in their own dtype (the actor's float32 master weights); the teacher engine
loads float32 anyway.

The state dict keys must equal the source checkpoint's parameter names (read from the safetensors
headers) up to a common wrapper prefix; anything else stops the run before the teacher changes.

``anchor_worker_config`` builds the training-worker config of the teacher engine (the frozen anchor,
or a refreshed one from such a directory).
"""

import json
import os
import shutil
import struct
from copy import deepcopy
from dataclasses import replace
from typing import Dict, Iterable, Mapping, Optional, Set

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
ANCHOR_COMPLETE = "ANCHOR_COMPLETE.json"  # = opd_refresh.ANCHOR_COMPLETE
WRAPPER_PREFIXES = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "module.",
                    "_orig_mod.")


def anchor_worker_config(config, weights_dir: Optional[str] = None):
    """The actor's training-worker ``config`` turned into a forward-only, CPU-offloaded float32
    engine (no optimiser); ``weights_dir`` (a refreshed anchor) replaces the weights only.

    verl 0.9.1 configs are dataclasses whose fields are frozen once constructed, apart from each
    class's ``_mutable_fields`` (``BaseConfig.__setattr__``): ``TrainingWorkerConfig`` has none and
    ``FSDPEngineConfig.model_dtype`` is frozen, so every change goes through
    ``dataclasses.replace``. The anchor's weights go into ``model_config.path``:
    ``HFModelConfig.__post_init__`` sets ``local_path = copy_to_local(path)`` unconditionally and
    runs again on every ``replace`` of the model config (``OuroFSDPEngine._build_module`` makes one
    before the FSDP engine loads the weights from ``local_path``), so setting ``local_path`` alone
    would load the initial model again.
    The resolved ``hf_config_path`` / ``tokenizer_path`` (those of model.path) are kept, and the
    anchor directory carries the same config.json and tokenizer files.
    """
    config = deepcopy(config)
    engine = replace(config.engine_config, forward_only=True, model_dtype="float32",
                     param_offload=True)
    model = config.model_config if weights_dir is None else replace(config.model_config,
                                                                     path=weights_dir)
    return replace(config, engine_config=engine, model_config=model, optimizer_config=None)


def safetensors_keys(path: str) -> Set[str]:
    """Tensor names in a .safetensors file, read from its JSON header (no tensor data loaded)."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    return {k for k in header if k != "__metadata__"}


def checkpoint_keys(model_dir: str) -> Set[str]:
    """Parameter names of the model directory's safetensors weights."""
    files = sorted(n for n in os.listdir(model_dir) if n.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors weights in {model_dir}")
    keys: Set[str] = set()
    for name in files:
        keys |= safetensors_keys(os.path.join(model_dir, name))
    return keys


def _strip(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key, changed = key[len(prefix):], True
            key = key.replace("." + prefix, ".")
    return key


def match_keys(state: Mapping[str, object], expected: Iterable[str]) -> Dict[str, object]:
    """``state`` renamed to the checkpoint's parameter names (wrapper prefixes removed).

    Raises if the key sets differ, so a wrapped or partial state dict never becomes the teacher.
    """
    expected = set(expected)
    renamed = {}
    for key, value in state.items():
        name = key if key in expected else _strip(key)
        if name in renamed:
            raise ValueError(f"two state dict entries map to {name!r}")
        renamed[name] = value
    missing = sorted(expected - set(renamed))
    extra = sorted(set(renamed) - expected)
    if missing or extra:
        raise ValueError(f"actor state dict does not match the checkpoint: missing "
                         f"{missing[:5]}{' ...' if len(missing) > 5 else ''} ({len(missing)}), "
                         f"unexpected {extra[:5]}{' ...' if len(extra) > 5 else ''} ({len(extra)})")
    return renamed


def is_weight_file(name: str) -> bool:
    return name.endswith(WEIGHT_SUFFIXES) or name in WEIGHT_INDEXES


def write_model_dir(state: Mapping[str, object], source_dir: str, out_dir: str,
                    info: Mapping[str, object] = ()) -> Dict[str, object]:
    """Write ``state`` (name -> CPU tensor) as ``out_dir/model.safetensors`` next to copies of the
    non-weight files of ``source_dir``; ``ANCHOR_COMPLETE.json`` is written last. An existing
    ``out_dir`` is replaced (a resumed run re-executes the same refresh)."""
    import torch
    from safetensors.torch import save_file

    tensors = match_keys(state, checkpoint_keys(source_dir))
    tmp = out_dir.rstrip("/") + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    copied = []
    for name in sorted(os.listdir(source_dir)):
        src = os.path.join(source_dir, name)
        if os.path.isfile(src) and not is_weight_file(name):
            shutil.copy2(src, os.path.join(tmp, name))
            copied.append(name)
    out = {}
    for name, value in tensors.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state dict entry {name!r} is not a tensor ({type(value).__name__})")
        out[name] = value.detach().to("cpu").contiguous()
    save_file(out, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
    dtypes = sorted({str(v.dtype) for v in out.values()})
    record = {"source_dir": source_dir, "tensors": len(out), "dtypes": dtypes,
              "parameters": int(sum(v.numel() for v in out.values())), "copied_files": copied,
              **dict(info)}
    with open(os.path.join(tmp, ANCHOR_COMPLETE), "w") as f:
        json.dump(record, f, indent=1)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)
    return record


def full_state_dict(module) -> Dict[str, object]:
    """The FSDP module's full state dict on rank 0's CPU (an empty dict on the other ranks).

    Collective. Uses verl's own HF-export helper
    (``verl.utils.fsdp_utils.get_fsdp_full_state_dict``: FSDP1 FULL_STATE_DICT or FSDP2
    ``get_model_state_dict``) and falls back to torch's
    ``get_model_state_dict`` when verl does not provide it."""
    try:
        from verl.utils.fsdp_utils import get_fsdp_full_state_dict
    except ImportError:
        get_fsdp_full_state_dict = None
    if get_fsdp_full_state_dict is not None:
        return get_fsdp_full_state_dict(module, offload_to_cpu=True, rank0_only=True)
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    return get_model_state_dict(module, options=StateDictOptions(full_state_dict=True,
                                                                 cpu_offload=True))


def save_engine_as_model_dir(engine, source_dir: str, out_dir: str,
                             info: Mapping[str, object] = ()) -> None:
    """Collective: every rank calls it. Rank 0 writes the engine's current weights as a model
    directory; all ranks wait until it is complete. A parameter-offloaded engine is brought to
    the GPU for the gather and offloaded again."""
    import torch.distributed as dist

    distributed = dist.is_available() and dist.is_initialized()
    offloaded = bool(getattr(engine, "_is_offload_param", False))
    if offloaded:
        engine.to("cuda", model=True, optimizer=False, grad=False)
    try:
        state = full_state_dict(engine.module)
        if not distributed or dist.get_rank() == 0:
            write_model_dir(state, source_dir, out_dir, info)
        del state
    finally:
        if offloaded:
            engine.to("cpu", model=True, optimizer=False, grad=False)
    if distributed:
        dist.barrier()
