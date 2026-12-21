"""Hardware profiles: memory settings for GPUs smaller than the B200 the configs were tuned on.

``python -m rltt_baseline.launch --hardware h800 ...`` (or ``LOOPRL_HARDWARE=h800``) puts the
profile's dot-list overrides in front of the command-line overrides, so an explicit command-line
value still wins. The dry-run and ``rltt_baseline_resolved.json`` report them under ``hardware``,
separately from ``cli_overrides``.

No override below changes the training objective of a config whose loss is row-normalized
(``loss_agg`` seq-mean-token-mean or drgrpo: GRPO, PLC, extrap, OPD and the merged-paper family).
The exception is the vendor RLTT loss (``rltt_baseline*.yaml``): it averages tokens inside each
micro-batch, so a different micro-batch token budget re-weights its tokens; ``notes`` says so.
Diagnostics that are averaged per micro-batch (``rltt/loop_*_entropy``, ``opd/*``,
``plc/*_per_loop``) also shift with the split; ``loss/*`` and ``actor/entropy`` do not. The
overrides are shared settings in the sense of CLAUDE.md: every run of a comparison group must use
the same profile, and the experiment record must name it.

``h800`` (80 GB; the configs were tuned on 180 GB B200 cards):

- ``rollout.free_cache_engine=true``: the vendor scripts hard-code ``false``, so vLLM keeps its
  ``vllm_gpu_memory_utilization`` share through ``compute_log_prob`` and the actor update. With
  ``true`` verl puts vLLM to sleep after generation (weights and KV freed) and wakes it in the
  weight sync it does every step anyway.
- ``model.override_config.rltt_logprob_checkpoint=true``: the per-loop log-prob chunks are
  recomputed in backward instead of keeping each loop's fp32 logits (4 x 49152 x 4 bytes per
  padded token). The recompute is exact; no-grad passes are unaffected. Same as building the
  model directory with ``prepare_model --checkpoint-chunks``, without a new model directory.
- ``ppo_max_token_len`` / ``log_prob_max_token_len`` 18432 (= prompt 2048 + completion 16384, the
  smallest legal value): the forward is padded (remove-padding is off), so a 32768-token dynamic
  micro-batch is padded to about 50k-80k tokens.
- ``vllm_gpu_memory_utilization`` 0.85 (user 2026-12-18: use as much of the 80 GB as possible; it
  was 0.7): with vLLM asleep during training the actor no longer needs the other half. At 0.5 the
  2.6B KV cache holds about one full-length sequence per GPU. 0.85 has not been run on an H800;
  configs that keep an unsharded float32 teacher on every GPU (OPD ``full`` / ``topk``: about
  5.6 GB at 1.4B, 10.6 GB at 2.6B) are the tightest. The config files keep 0.5: on the default
  profile vLLM never sleeps (``free_cache_engine`` false), so a higher share there would take the
  actor's memory.
- ``actor.fsdp_config.param_offload=true`` (user 2026-12-21): the actor's FSDP parameters rest on
  CPU outside its own forward / backward (verl loads them for compute_log_prob, update_actor and the
  weight sync), and so does the unsharded float32 OPD ``full`` / ``topk`` teacher
  (``verl09_workers._opd_teacher_rest_device``; it is moved to the GPU only for ``update_actor``).
  Without it that teacher stays on the GPU through rollout (10.6 GB per GPU at 2.6B) and, with the
  0.85 vLLM share above, the 2.6B full-vocabulary configs were estimated not to fit in 80 GB. Exact:
  the same parameters are computed on the GPU; it costs host-device copies every step (about
  1.3 GB of actor shard and, with a full / topk teacher, 10.6 GB at 2.6B), not measured.
  The optimizer state is left on the GPU: it is 8-bit AdamW (bitsandbytes), about 0.65 GB per
  GPU at 2.6B, and verl's optimizer offload has not been checked with bitsandbytes state.
"""

import subprocess
from typing import List, Optional

DEFAULT = "default"
ROW_TOKEN_BUDGET = 18432  # max_prompt_length 2048 + max_completion_length 16384

PROFILES = {
    DEFAULT: [],
    "h800": [
        "verl_overrides.actor_rollout_ref.rollout.free_cache_engine=true",
        "verl_overrides.actor_rollout_ref.model.override_config.rltt_logprob_checkpoint=true",
        f"args.ppo_max_token_len={ROW_TOKEN_BUDGET}",
        f"args.log_prob_max_token_len={ROW_TOKEN_BUDGET}",
        "args.vllm_gpu_memory_utilization=0.85",  # user 2026-12-18 (was 0.7)
        # user 2026-12-21: actor parameters (and the full / topk OPD teacher) on CPU in rollout
        "verl_overrides.actor_rollout_ref.actor.fsdp_config.param_offload=true",
    ],
}

# below this much memory per GPU the default profile (tuned on B200) is expected to run out
SMALL_GPU_MIB = 100 * 1024


def profile_overrides(name: str) -> List[str]:
    if name not in PROFILES:
        raise SystemExit(f"unknown hardware profile {name!r}; choose one of {sorted(PROFILES)}")
    return list(PROFILES[name])


def query_gpus() -> Optional[List[dict]]:
    """``nvidia-smi`` name, driver and memory of each visible GPU; None without a driver."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        name, driver, memory, cap = parts
        try:
            memory_mib = int(float(memory))
        except ValueError:
            memory_mib = None
        gpus.append({"name": name, "driver": driver, "memory_mib": memory_mib,
                     "compute_cap": cap})
    return gpus or None


def hardware_report(name: str, row_normalized_loss: bool, gpus: Optional[List[dict]],
                    budget: Optional[int] = None, config_budget: Optional[int] = None) -> dict:
    """The ``hardware`` entry of the resolved config: profile, its overrides, notes, warnings.

    ``budget`` is the resolved ``ppo_max_token_len``, ``config_budget`` the config file's own.
    """
    notes, warnings = [], []
    if name != DEFAULT:
        notes.append("profile overrides are shared settings: use the same profile for every run "
                     "of a comparison group and name it in the experiment record")
    if budget != config_budget:
        notes.append(f"micro-batch token budget {budget} (config: {config_budget}): diagnostics "
                     "averaged per micro-batch (rltt/loop_*_entropy, opd/*, plc/*_per_loop) are "
                     "not directly comparable with runs at the config's budget")
        if not row_normalized_loss:
            notes.append("this config keeps the vendor RLTT loss (token mean inside each "
                         f"micro-batch): budget {budget} instead of {config_budget} re-weights its "
                         "tokens, a change of the training objective")
    if gpus:
        small = [g for g in gpus if g["memory_mib"] is not None
                 and g["memory_mib"] < SMALL_GPU_MIB]
        if small and name == DEFAULT:
            warnings.append(f"{small[0]['name']} has {small[0]['memory_mib']} MiB per GPU; the "
                            "configs were tuned on 180 GB cards and are expected to run out of "
                            "memory: pass --hardware h800 (or LOOPRL_HARDWARE=h800)")
    return {"profile": name, "overrides": profile_overrides(name), "gpus": gpus,
            "notes": notes, "warnings": warnings}
