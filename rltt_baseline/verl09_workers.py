"""LoopRL actor/ref/rollout composition using native verl 0.9 engine workers."""
from functools import partial

from omegaconf import OmegaConf
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import ActorRolloutRefWorker

from rltt_baseline.engine_utils import opd_teacher_on_device
from rltt_baseline.verl09_engine import OuroTrainingWorker
from rltt_baseline.verl09_losses import looprl_loss


def load_frozen_teacher(model_path, student_module=None, device=None):
    """The initial model as a frozen, unsharded float32 module on this rank (OPD full / topk).

    Uses the student's attention implementation when it can be read, so the teacher's forward
    matches the student's numerics at step 0 (the student keeps float32 master weights under the
    engine's bf16 autocast, as the teacher does here). ``device`` defaults to this rank's GPU;
    with ``actor.fsdp_config.param_offload`` the worker keeps it on CPU outside ``update_actor``.
    """
    import torch
    from transformers import AutoModelForCausalLM

    config = getattr(student_module, "config", None)
    attn = getattr(config, "_attn_implementation", None) or "sdpa"
    teacher = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32,
        attn_implementation=attn)
    teacher.config.early_exit_threshold = None  # per-loop outputs only; never exit early
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    teacher.to(device)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


class LoopRLActorRolloutRefWorker(ActorRolloutRefWorker):
    actor_worker_cls = OuroTrainingWorker
    ref_worker_cls = OuroTrainingWorker

    def __init__(self, config, role, **kwargs):
        super().__init__(config, role, **kwargs)
        self.looprl_settings = OmegaConf.to_container(config.looprl, resolve=True)
        self.initial_anchor = None

    def _opd_teacher_offload(self) -> bool:
        fsdp_cfg = self.config.actor.get("fsdp_config") or {}
        return bool(getattr(self.actor.engine, "_is_offload_param", False)
                    or fsdp_cfg.get("param_offload", False))

    def _opd_teacher_rest_device(self):
        import torch

        if self._opd_teacher_offload():
            return torch.device("cpu")
        return torch.device("cuda", torch.cuda.current_device())

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        if self._is_actor:
            self.actor.engine.looprl_settings = self.looprl_settings
            self.actor.engine.looprl_kl_loss_coef = float(
                self.config.actor.get("kl_loss_coef", 0.0) or 0.0)
            if self.looprl_settings.get("audit"):
                from rltt_baseline.verl09_audit import NativeLoopAudit
                self.actor.engine.looprl_audit = NativeLoopAudit(
                    self.actor.engine.module, self.looprl_settings["audit"], self.rank,
                    self.looprl_settings)
            self.loss_fn = partial(looprl_loss, config=self.config.actor, settings=self.looprl_settings)
            self.actor.set_loss_fn(self.loss_fn)
            opd = self.looprl_settings.get("method") == "opd"
            opd_values = self.looprl_settings.get("opd", {})
            # full / topk: the KL is computed in the student's forward against the teacher model
            opd_full = opd and opd_values.get("estimator") in ("full", "topk")
            if opd and opd_values.get("teacher", "frozen") == "online":
                # ELPO: the teacher is the current model's own LoopCD distribution (stop-gradient):
                # full reads it in the training forward, sampled / k2 get teacher_log_probs from
                # the actor's compute_log_prob pass (verl09_engine); no frozen copy, no engine
                pass
            elif opd_full:
                # Full-vocabulary OPD: the student's training forward needs the teacher's hidden
                # states and lm_head in the same micro-batch, so every actor rank holds a frozen,
                # unsharded float32 copy of the initial model (model.path, never a checkpoint).
                self.actor.engine.looprl_opd_teacher_model = load_frozen_teacher(
                    self.config.model.path, self.actor.engine.module,
                    device=self._opd_teacher_rest_device())
            elif opd or (self.looprl_settings.get("method") == "plc"
                         and self.looprl_settings.get("plc", {}).get("init_kl_coef", 0.) > 0):
                # Frozen initial model: the PLC anchor, or the OPD teacher (the base model's
                # LoopCD policy). This engine loads only model.path, never actor checkpoint
                # state, so a resumed run keeps the same anchor / teacher (opd.teacher=refresh:
                # the driver reloads the refreshed anchor on resume, looprl_method.refresh).
                self.initial_anchor = self._new_anchor_engine()
        if self._is_ref:
            self.ref.engine.looprl_settings = self.looprl_settings

    def _new_anchor_engine(self, weights_dir=None):
        """A forward-only, CPU-offloaded float32 engine of the actor's model (collective).

        ``weights_dir`` (the refreshed OPD anchor) replaces only the weights: the model config
        (with its override_config), tokenizer and generation config stay those of model.path,
        and the anchor directory carries the same config.json. The config is built with
        ``dataclasses.replace`` (verl 0.9.1 config fields are frozen; ``looprl_method.anchor``).
        """
        from looprl_method.anchor import anchor_worker_config

        anchor = OuroTrainingWorker(anchor_worker_config(self.actor.config, weights_dir))
        anchor.reset()
        anchor.engine.looprl_settings = self.looprl_settings
        anchor.engine.looprl_opd_teacher = self.looprl_settings.get("method") == "opd"
        return anchor

    def _replace_full_teacher(self, weights_dir):
        """full / topk: replace this rank's unsharded teacher copy by the anchor directory's
        weights (the old copy is freed first; every rank reads the directory itself)."""
        import gc

        import torch

        engine = self.actor.engine
        if getattr(engine, "looprl_opd_teacher_model", None) is None:
            raise RuntimeError("only a full / topk OPD run holds a teacher model to move")
        old, engine.looprl_opd_teacher_model = engine.looprl_opd_teacher_model, None
        del old
        gc.collect()
        torch.cuda.empty_cache()
        engine.looprl_opd_teacher_model = load_frozen_teacher(
            weights_dir, engine.module, device=self._opd_teacher_rest_device())

    def _opd_full_teacher(self):
        return (self.looprl_settings.get("method") == "opd"
                and (self.looprl_settings.get("opd") or {}).get("estimator") in ("full", "topk"))

    def _replace_opd_teacher(self, weights_dir):
        import gc

        import torch

        if self.initial_anchor is None or self.looprl_settings.get("method") != "opd":
            raise RuntimeError("only an OPD run with a teacher engine can move its anchor")
        old, self.initial_anchor = self.initial_anchor, None
        del old
        gc.collect()
        torch.cuda.empty_cache()
        self.initial_anchor = self._new_anchor_engine(weights_dir)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def refresh_opd_anchor(self, path):
        """opd.teacher=refresh: anchor <- the actor's current weights (all ranks together).

        Rank 0 writes the actor's full state dict to ``path`` as a model directory
        (``looprl_method.anchor``), then every rank rebuilds the teacher engine from it
        (``sampled`` / ``k2``), or reloads its unsharded teacher copy from it (``full`` / ``topk``).
        """
        from looprl_method.anchor import copy_engine_weights, save_engine_as_model_dir

        source = self.actor.config.model_config.local_path
        # the directory is what a resumed run loads (load_opd_anchor), so it is always written
        save_engine_as_model_dir(self.actor.engine, source, path)
        if self._opd_full_teacher():
            self._replace_full_teacher(path)
            return path
        if self.initial_anchor is None or self.looprl_settings.get("method") != "opd":
            raise RuntimeError("only an OPD run with a teacher engine can move its anchor")
        # the teacher takes the actor's shards in place (the same float32 values it would load
        # from the directory); rebuilt from the directory only if the layouts differ
        if not copy_engine_weights(self.actor.engine, self.initial_anchor.engine):
            print("[looprl] refresh: teacher and actor layouts differ, rebuilding the teacher "
                  "engine from the anchor directory", flush=True)
            self._replace_opd_teacher(path)
        return path

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_opd_anchor(self, path):
        """opd.teacher=refresh, resumed run: rebuild the teacher from a saved anchor."""
        if self._opd_full_teacher():
            self._replace_full_teacher(path)
        else:
            self._replace_opd_teacher(path)
        return path

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_opd_omega(self, omega):
        """opd.omega_entropy_scaled: every rank's teacher uses extrapolation strength ``omega``
        from now on (the driver calls it after a refresh, ``looprl_method.refresh``).

        The actor engine, the teacher engine and the loss read ``opd.omega`` from this one
        settings dict at every forward (``OuroFSDPEngine``), so replacing the value is enough; a
        teacher engine rebuilt later is given the same dict.
        """
        if self.looprl_settings.get("method") != "opd":
            raise RuntimeError("only an OPD run has a teacher strength to set")
        omega = float(omega)
        if not 0 < omega < float("inf"):
            raise ValueError(f"the teacher's w must be a finite number > 0, got {omega!r}")
        self.looprl_settings["opd"]["omega"] = omega
        return omega

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def compute_log_prob(self, data):
        # Old-policy evaluation must not call a loss which needs old-policy fields.
        tu.assign_non_tensor(data, compute_loss=False)
        audit = getattr(self.actor.engine, "looprl_audit", None)
        if audit is not None:
            audit.begin(data)
        try:
            output = self.actor.infer_batch(data)
        finally:
            if audit is not None:
                audit.end()
        if self.initial_anchor is not None:
            anchor = self.initial_anchor.infer_batch(data)
            if output is not None:
                if self.looprl_settings.get("method") == "opd":
                    output["teacher_log_probs"] = anchor["teacher_log_probs"]
                    teacher_entropy = tu.get(anchor, "teacher_entropy")
                    if teacher_entropy is not None:
                        output["teacher_entropy"] = teacher_entropy
                else:
                    output["init_log_probs_loops"] = anchor["per_loop_log_probs"]
        return output.cpu() if output is not None else None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def wait_for_checkpoint_writes(self):
        """Join the background ``huggingface/`` export of the last checkpoint (verl09_engine).
        Non-blocking: the driver gets one ObjectRef per rank (only rank 0 has an export)."""
        if self._is_actor:
            self.actor.engine.wait_for_checkpoint_writes()

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data):
        try:
            with opd_teacher_on_device(self.actor.engine, self._opd_teacher_offload()):
                return super().update_actor(data)
        finally:
            # the loop-audit shard of this step's compute_log_prob is written in the background
            # (verl09_audit); it must be complete before the driver finalizes the step
            audit = getattr(self.actor.engine, "looprl_audit", None)
            if audit is not None:
                audit.flush()

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="ref"))
    def compute_ref_log_prob(self, data):
        tu.assign_non_tensor(data, compute_loss=False)
        output = self.ref.infer_batch(data)
        return output.cpu() if output is not None else None
