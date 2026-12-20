"""Launch the vendored RLTT or GRPO trainer from a YAML config.

    python -m rltt_baseline.launch --config code/configs/rltt_baseline.yaml \
        [--dry-run] [args.learning_rate=2e-6 wandb.mode=online ...]

``trainer: rltt`` runs ``rltt_experiments/rltt_train.py``; ``trainer: grpo`` runs
``grpo_experiments/grpo_train.py`` (standard verl GRPO, the RLTT paper's GRPO baseline).
What this adds around the vendor script (whose files are not modified; located by
``paths.rltt_source_dir``):

1. argparse values come from the YAML ``args`` section (vendor defaults for unlisted keys);
2. ``verl_overrides`` are merged into the final verl config inside ``RayPPOTrainer.__init__``;
3. ``wandb`` settings become ``--no_wandb`` / ``--wandb_project``, the experiment name and
   ``WANDB_*`` variables;
4. the driver adds ``reasoning/*`` metrics; for RLTT the trainer also uses
   ``MetricsRLTTActorRolloutRefWorker`` (per-loop entropy, expected exit step, total loss);
5. a ``train_file`` ending in ``.parquet`` is used as a verl dataset with its own prompts
   (``rltt_baseline.verl_data``) instead of the vendor's MATH JSONL conversion;
6. ``rollout.kv_layout=decode_last`` adds the verl settings for decode_last rollouts
   (``rltt_baseline.config.add_rollout_overrides``);
7. ``model.num_hidden_layers``, when set, is checked against the model directories'
   ``config.json`` (the 1.4B and 2.6B configs share ``LOOPRL_MODEL_DIR``);
8. the resolved config is saved to ``<output_dir>/rltt_baseline_config.yaml``;
9. ``audit.loop_distribution.enabled`` writes per-loop token distributions to
   ``<output_dir>/audit/`` (``rltt_baseline.loop_audit``); for GRPO it also selects
   ``LoopRLGRPOActorRolloutRefWorker``;
10. ``plc.enabled`` (RLTT trainer) replaces the vendor loss by PLC (``rltt_baseline.plc``: GRPO
    on the final loop plus the earlier-loop auxiliary term) through ``PLCActorRolloutRefWorker``;
11. when neither ``actor.use_kl_loss`` nor ``algorithm.use_kl_in_reward`` is on in the final verl
    config, ``Role.RefPolicy`` is removed from the trainer's ``role_worker_mapping``, so the GRPO
    script (the only one that registers it) neither loads the frozen reference model nor runs its
    forward each step; ``rltt_baseline_resolved.json`` records the outcome as ``reference_policy``;
12. variables in the local, gitignored ``env.local`` (repo root, or ``LOOPRL_ENV_FILE``) are loaded
    first without overriding the environment, e.g. ``WANDB_API_KEY``; the resolved config lists
    only their names. A launch with ``wandb.mode=online`` and no ``WANDB_API_KEY`` stops before Ray;
13. the project rules of AGENTS.md are enforced before Ray starts, with no override: the training
    file must be the 14,684-row set (SHA256 and row count checked), ``args.seed`` and
    ``data.seed`` must be 42, and wandb must be enabled, online, project ``looprl-ouro``. The
    dry-run reports ``train_file_check`` and ``policy_violations`` without stopping.
14. the HF actor forward must give the last loop's logits (the loop vLLM samples from): the
    final verl overrides must set ``actor_rollout_ref.model.override_config.early_exit_threshold``
    to null, else the dry-run already refuses (``check_last_loop_logits``).
15. a row-normalized ``loss_agg.mode`` (``rltt_baseline.loss_agg``) passes the section as
    ``actor_rollout_ref.loss_agg``; PLC applies it in ``PLCActor``, GRPO through
    ``LoopRLGRPOActorRolloutRefWorker`` (``RowAggPPOActor``). Not available for the vendor RLTT
    loss (``add_loss_agg_overrides`` refuses it). ``global-token-mean`` divides by verl 0.9.1's
    all-rank token count of the update mini-batch: it needs one update per step (the dry-run
    refuses otherwise) and the verl 0.9.1 engine path (a verl 0.6.1 launch stops after the
    dry-run).
16. ``extrap.enabled`` (RLTT trainer, not with PLC) trains the extrapolated LoopCD policy with
    on-policy GRPO (``rltt_baseline.extrap``) through ``ExtrapActorRolloutRefWorker``, and makes
    the vLLM rollout sample from that policy (``config.add_extrap_overrides``).
17. ``opd.enabled`` (RLTT trainer, not with PLC or extrap) distils the last loop towards the
    frozen initial model's LoopCD policy (``opd.teacher=online``: the current model's own,
    stop-gradient) on its own rollouts (``looprl_method.opd``). Only the
    verl 0.9.1 engine path implements it: a verl 0.6.1 launch stops after the dry-run.
18. ``--hardware h800`` (or ``LOOPRL_HARDWARE=h800``) puts the memory settings of an 80 GB GPU in
    front of the command-line overrides (``rltt_baseline.hardware``); the resolved config reports
    the profile, its overrides and the visible GPUs (``nvidia-smi``) under ``hardware``.

GRPO safety: the vendor ``grpo_train.py`` edits ``<model>/modeling_ouro.py`` in place to drop
``@check_model_inputs``. The launcher therefore refuses a model directory whose
``modeling_ouro.py`` still has that decorator (an official, possibly shared, model directory);
use the directory built by ``rltt_baseline.prepare_model``.

Only the vendor multi-GPU verl path is supported (the vendor falls back to its simple
single-GPU trainer when fewer than two GPUs are visible, which bypasses 2-4).
"""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

from rltt_baseline.config import (
    add_audit_overrides,
    add_extrap_overrides,
    add_loss_agg_overrides,
    add_opd_overrides,
    add_plc_overrides,
    add_rollout_overrides,
    advantage_audit_settings,
    apply_verl_overrides,
    build_args,
    check_kl_not_in_reward,
    check_last_loop_logits,
    check_rollout_token_budget,
    drop_unused_reference,
    env_file_path,
    extrap_settings,
    load_config,
    load_env_file,
    looprl_method,
    loss_agg_settings,
    opd_settings,
    plc_settings,
    policy_violations,
    reference_policy_status,
    required_train_file,
    train_file_check,
    verl_overrides,
    wandb_env,
    wandb_key_problem,
    wandb_key_status,
)
from rltt_baseline.hardware import DEFAULT as DEFAULT_HARDWARE
from rltt_baseline.hardware import PROFILES as HARDWARE_PROFILES
from rltt_baseline.hardware import hardware_report, profile_overrides, query_gpus
from rltt_baseline.paths import CODE_DIR, SRC_DIR, rltt_source_dir
from rltt_baseline.runtime_compat import require_legacy_trainer, runtime_status

TRAINER_MODULES = {"rltt": ("rltt_experiments", "rltt_train"),
                   "grpo": ("grpo_experiments", "grpo_train")}
OFFICIAL_DECORATOR = "    @check_model_inputs\n    @auto_docstring\n    def forward("


def setup_paths(trainer: str) -> None:
    """Make the vendor modules importable here and in Ray workers (which inherit PYTHONPATH).

    Only the chosen experiments directory is added: both define modules named ``config``,
    ``data_utils`` and ``simple_trainer``.
    """
    vendor = rltt_source_dir()
    paths = [str(p) for p in (SRC_DIR, CODE_DIR, vendor / TRAINER_MODULES[trainer][0], vendor)]
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [p for p in existing if p not in paths])


def vendor_defaults(module) -> argparse.Namespace:
    saved = sys.argv
    sys.argv = [module.__file__]
    try:
        return module.parse_args()
    finally:
        sys.argv = saved


def check_grpo_model_dir(model_path: str) -> None:
    modeling = Path(model_path) / "modeling_ouro.py"
    if modeling.is_file() and OFFICIAL_DECORATOR in modeling.read_text():
        raise SystemExit(f"{model_path} holds the official modeling_ouro.py, which grpo_train.py "
                         "would edit in place; pass the prepare_model output directory instead")


def check_model_layers(args, expected) -> None:
    """Refuse model directories whose ``config.json`` has another ``num_hidden_layers``."""
    if expected is None:
        return
    dirs = [args.model_path]
    if getattr(args, "use_rltt_model", False):
        dirs.append(args.rltt_model_path)
    for model_dir in dirs:
        found = json.loads((Path(model_dir) / "config.json").read_text()).get("num_hidden_layers")
        if found != expected:
            raise SystemExit(f"{model_dir}: num_hidden_layers {found}, but the config expects "
                             f"{expected} (model.num_hidden_layers); wrong model directory?")


def install_trainer_overrides(overrides: dict) -> None:
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    original = RayPPOTrainer.__init__
    if getattr(original, "_rltt_overrides", False):
        return

    def __init__(self, config, *args, **kwargs):
        config = apply_verl_overrides(config, overrides)
        # role_worker_mapping: a keyword in the vendor scripts, else the positional after tokenizer
        if "role_worker_mapping" in kwargs:
            kwargs["role_worker_mapping"], dropped = drop_unused_reference(
                kwargs["role_worker_mapping"], config)
        elif len(args) >= 2:
            mapping, dropped = drop_unused_reference(args[1], config)
            args = (args[0], mapping, *args[2:])
        else:
            dropped = False
        if dropped:
            print("[rltt_baseline] KL off: reference policy not built (Role.RefPolicy removed "
                  "from role_worker_mapping)", flush=True)
        original(self, config, *args, **kwargs)

    __init__._rltt_overrides = True
    RayPPOTrainer.__init__ = __init__


def install_parquet_train_data() -> None:
    """Route a ``.parquet`` train_file to ``verl_data.copy_verl_parquet`` (prompts unchanged)."""
    import data_utils

    from rltt_baseline.verl_data import copy_verl_parquet

    original = data_utils.prepare_train_data
    if getattr(original, "_rltt_parquet", False):
        return

    def prepare_train_data(train_file, output_dir, *args, **kwargs):
        if not str(train_file).endswith(".parquet"):
            return original(train_file, output_dir, *args, **kwargs)
        return copy_verl_parquet(train_file, os.path.join(output_dir, "train.parquet"))

    prepare_train_data._rltt_parquet = True
    data_utils.prepare_train_data = prepare_train_data


def install_metrics_worker() -> None:
    import verl_rltt

    from rltt_baseline.workers import MetricsRLTTActorRolloutRefWorker

    verl_rltt.RLTTActorRolloutRefWorker = MetricsRLTTActorRolloutRefWorker


def install_plc_worker() -> None:
    import verl_rltt

    from rltt_baseline.plc_workers import PLCActorRolloutRefWorker

    verl_rltt.RLTTActorRolloutRefWorker = PLCActorRolloutRefWorker


def install_extrap_worker() -> None:
    import verl_rltt

    from rltt_baseline.extrap_workers import ExtrapActorRolloutRefWorker

    verl_rltt.RLTTActorRolloutRefWorker = ExtrapActorRolloutRefWorker


def install_grpo_worker() -> None:
    import verl_grpo

    from rltt_baseline.grpo_workers import LoopRLGRPOActorRolloutRefWorker

    verl_grpo.GRPOActorRolloutRefWorker = LoopRLGRPOActorRolloutRefWorker


def install_reasoning_metrics(args, loop_audit=None) -> None:
    from math_utils import extract_boxed_answer

    from rltt_baseline.metrics import install_driver_metrics

    use_rltt = getattr(args, "use_rltt_model", False)
    model_path = args.rltt_model_path if use_rltt else args.model_path
    tokenizer = {}

    def decode(token_ids):
        if "tok" not in tokenizer:
            from transformers import AutoTokenizer

            tokenizer["tok"] = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True, local_files_only=True
            )
        return tokenizer["tok"].decode(token_ids, skip_special_tokens=True)

    install_driver_metrics(decode=decode, extract_answer=extract_boxed_answer,
                           loop_audit=loop_audit)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RLTT / GRPO baseline launcher")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--dry-run", action="store_true",
                        help="resolve and print the configuration, then exit without training")
    parser.add_argument("--hardware", choices=sorted(HARDWARE_PROFILES), default=None,
                        help="memory profile (rltt_baseline.hardware); default: $LOOPRL_HARDWARE "
                             f"or {DEFAULT_HARDWARE!r} (the configs as written, tuned on B200)")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dot-list overrides")
    opts = parser.parse_args(argv)

    # local secrets (WANDB_API_KEY ...) from env.local, before the config resolves ${oc.env:...};
    # existing variables win, and only the names are reported
    env_file = env_file_path(os.environ, SRC_DIR)
    env_file_keys = load_env_file(env_file, os.environ)
    # after env.local, like every other LOOPRL_* variable
    hardware_name = opts.hardware or os.environ.get("LOOPRL_HARDWARE") or DEFAULT_HARDWARE
    if hardware_name not in HARDWARE_PROFILES:
        parser.error(f"LOOPRL_HARDWARE={hardware_name!r}: "
                     f"choose one of {sorted(HARDWARE_PROFILES)}")
    # the hardware profile first, so an explicit command-line override still wins
    cfg = load_config(opts.config, profile_overrides(hardware_name) + list(opts.overrides))
    setup_paths(cfg.trainer)
    vendor = importlib.import_module(TRAINER_MODULES[cfg.trainer][1])  # sets HF_*_OFFLINE=1

    args = build_args(cfg, vendor_defaults(vendor))
    env = {**wandb_env(cfg), **{str(k): str(v) for k, v in cfg.env.items()}}
    overrides = add_audit_overrides(cfg, add_rollout_overrides(cfg, verl_overrides(cfg)), args)
    overrides = add_plc_overrides(cfg, overrides, args)
    overrides = add_extrap_overrides(cfg, overrides, args)
    overrides = add_opd_overrides(cfg, overrides, args)
    overrides = add_loss_agg_overrides(cfg, overrides)
    plc = plc_settings(cfg)
    ext = extrap_settings(cfg)
    opd = opd_settings(cfg)
    agg = loss_agg_settings(cfg)
    check_kl_not_in_reward(cfg.trainer, overrides)
    check_rollout_token_budget(overrides, args)
    check_last_loop_logits(overrides)
    loop_audit = (overrides.get("actor_rollout_ref") or {}).get("loop_audit")
    advantage_audit = advantage_audit_settings(cfg, args)
    train_check = train_file_check(args.train_file)
    violations = policy_violations(cfg, args, overrides, train_check)

    file_args = OmegaConf.load(opts.config).get("args") or {}
    hardware = hardware_report(hardware_name, agg.row_normalized, query_gpus(),
                               budget=args.ppo_max_token_len,
                               config_budget=file_args.get("ppo_max_token_len"))
    runtime = runtime_status()
    native_config = None
    if (runtime["installed"]["verl"] or "").split("+", 1)[0] == "0.9.1":
        if not runtime["target_versions_match"]:
            raise RuntimeError("verl 0.9.1 requires the pinned LoopRL target runtime tuple")
        from rltt_baseline.verl09_launcher import build_native_config
        legacy = apply_verl_overrides(OmegaConf.create(vendor.build_verl_config(args)), overrides)
        legacy.actor_rollout_ref.looprl = {
            "method": looprl_method(cfg),
            "plc": OmegaConf.to_container(cfg.get("plc", {}), resolve=True),
            "extrap": OmegaConf.to_container(cfg.get("extrap", {}), resolve=True),
            "opd": OmegaConf.to_container(cfg.get("opd", {}), resolve=True),
            "loss_agg": OmegaConf.to_container(cfg.get("loss_agg", {}), resolve=True),
            "loop_weighting": getattr(args, "loop_weighting", "uniform"),
            "progressive_alpha": getattr(args, "progressive_alpha", 1.0),
            # driver-side per-token advantage audit (rltt_baseline.advantage_audit), or None
            "advantage_audit": advantage_audit,
        }
        native_config = build_native_config(legacy, args)

    resolved = {
        "runtime_compatibility": runtime,
        "native_verl_config": OmegaConf.to_container(native_config, resolve=True) if native_config is not None else None,
        "trainer": cfg.trainer,
        "config_file": str(Path(opts.config).resolve()),
        "cli_overrides": list(opts.overrides),
        "hardware": hardware,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "vendor_args": vars(args),
        "env": env,
        "verl_overrides": overrides,
        "reference_policy": reference_policy_status(cfg.trainer, overrides),
        # written by the verl 0.9.1 driver only (rltt_baseline.advantage_audit)
        "advantage_audit": advantage_audit,
        "env_file": {"path": str(env_file), "exists": env_file.is_file(),
                     "loaded_keys": env_file_keys},
        "wandb_api_key": wandb_key_status(cfg, os.environ),
        "train_file_check": train_check,
        # the set rule 1 requires for this model size (1.4B: 14,684 rows; 2.6B: 8,417 rows)
        "train_file_required": required_train_file(cfg),
        "policy_violations": violations,  # non-empty: a real launch stops (AGENTS.md 1, 2, 4)
    }
    if opts.dry_run:
        print(json.dumps(resolved, indent=2, default=str))
        return 0

    for warning in hardware["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    key_problem = wandb_key_problem(cfg, os.environ, env_file)
    problems = violations + ([key_problem] if key_problem else [])
    if problems:
        raise SystemExit("refusing to train, project rules broken (AGENTS.md):\n  - "
                         + "\n  - ".join(problems))
    if native_config is None:
        if opd.enabled:
            raise SystemExit("opd.enabled is implemented only on the verl 0.9.1 engine path "
                             f"(installed verl: {runtime['installed']['verl']})")
        if agg.global_tokens:
            raise SystemExit("loss_agg.mode=global-token-mean needs verl 0.9.1's global token "
                             "count (batch_num_tokens); it is implemented only on the verl 0.9.1 "
                             f"engine path (installed verl: {runtime['installed']['verl']})")
        require_legacy_trainer(runtime)
        if advantage_audit:
            print("warning: audit.advantage_tokens is written by the verl 0.9.1 driver only; "
                  "this verl 0.6.1 run writes no advantage_audit/", file=sys.stderr)
    n_gpus = args.n_gpus
    if n_gpus is None:
        import torch

        n_gpus = torch.cuda.device_count()
    if n_gpus <= 1 or args.debug:
        raise SystemExit("rltt_baseline needs the vendor verl path: >= 2 GPUs and debug=false")
    check_model_layers(args, cfg.model.get("num_hidden_layers"))
    if cfg.trainer == "grpo":
        check_grpo_model_dir(args.model_path)
    if str(args.train_file).endswith(".parquet"):
        from rltt_baseline.verl_data import load_rows

        load_rows(args.train_file)  # fail before Ray starts

    os.makedirs(args.output_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(args.output_dir, "rltt_baseline_config.yaml"), resolve=True)
    with open(os.path.join(args.output_dir, "rltt_baseline_resolved.json"), "w") as fh:
        json.dump(resolved, fh, indent=2, default=str)

    os.environ.update(env)
    if native_config is not None:
        from rltt_baseline.verl09_launcher import run
        run(native_config)
        return 0
    vendor.parse_args = lambda: args
    install_trainer_overrides(overrides)
    if loop_audit:
        from rltt_baseline.loop_audit import install_trainer_step_tracking

        install_trainer_step_tracking()
    install_parquet_train_data()
    if cfg.trainer == "rltt" and plc.enabled:
        install_plc_worker()
    elif cfg.trainer == "rltt" and ext.enabled:
        install_extrap_worker()
    elif cfg.trainer == "rltt":
        install_metrics_worker()
    elif loop_audit or agg.row_normalized:
        install_grpo_worker()
    install_reasoning_metrics(args, loop_audit)
    vendor.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
