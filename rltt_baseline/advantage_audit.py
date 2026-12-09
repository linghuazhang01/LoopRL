"""Per-token advantage audit: what every response token's policy-gradient coefficient was made of.

On every audited step the driver writes, for each response token of the step's batch, the GRPO
outcome advantage and the sampled-token log-prob, and with an OPD sampled-token teacher (estimator
``sampled`` / ``k2``, ``looprl_method.opd``) also the teacher's log-prob and

    R    = log pi_T(y) - log P_old(y)                 (the per-token reward of the k2 term)
    coef = rl_coef * A + kd_coef * R                  (the token's coefficient on grad log P(y))

With one optimiser update per step (PPO ratio 1, no clip), the update of the GRPO + k2 objective is
``-agg_ij[coef_ij * grad log P(y_ij)]``, so ``coef`` is the token's effective advantage. The loss
reads ``R`` from the training forward's log-prob, ``log P``, and the audit from verl's
``old_log_probs`` (the ``compute_log_prob`` pass of the same weights); they agree up to numerics.
For PLC runs ``old_log_probs`` is the last loop; for EP-GRPO it is the extrapolated policy.

The audit reads the batch that ``RayPPOTrainer._update_actor`` receives (it already has the
advantages), once the update has returned: no forward pass, no change to the loss. It is written
from the driver, so the file holds the whole step (every rank's rollouts), in the batch's row
order.

File ``<output_dir>/advantage_audit/step_<step>.npz`` (``np.load``; ``read_step`` returns a dict):

    per token (N = total response tokens, rows concatenated in batch order; row i is
    ``offsets[i]:offsets[i + 1]``):
        token_id (int32), advantage (float32, verl's token advantage), student_log_prob (float32),
        and with an OPD sampled-token teacher: teacher_log_prob, r, coef (float32)
    per response (B rows):
        offsets (int64, B + 1), uid (str: rollouts of one prompt share it), score (float32, the
        summed token-level reward), correct (score >= 0.5), response_length (int32), truncated
        (length >= max_response_length), row_advantage (float32, the row's first-token advantage:
        GRPO's A_i), row_advantage_spread (float32, max |advantage - row_advantage| in the row; 0
        for GRPO's outcome advantages)
    scalars: step, method, rl_coef, kd_coef (NaN without an OPD teacher), estimator, teacher,
        omega, has_teacher

Sizes (1.4B, 512 rollouts x ~8,000 tokens): uncompressed (float32 log-probs barely compress and
compressing would block the driver for seconds every step), 24 bytes per token with a teacher,
about 100 MB per step and 10 GB per 100-step run; ``every_n_steps`` thins the steps. When the
step's file already exists (an attempt that crashed before a resume, or an earlier run in the same
output directory) it is renamed to ``step_<step>.npz.stale-<time>`` and the new file is written,
so ``step_<step>.npz`` belongs to the latest execution of the step. Failures are logged and, when
the directory is writable, written to ``error_step_<step>.txt``; the audit never stops training.
"""

import json
import os
import time
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

PREFIX = "advantage_audit/"
TOKEN_ARRAYS = ("token_id", "advantage", "student_log_prob")
TEACHER_ARRAYS = ("teacher_log_prob", "r", "coef")
ROW_ARRAYS = ("offsets", "uid", "score", "correct", "response_length", "truncated",
              "row_advantage", "row_advantage_spread")


def step_file_name(step: int) -> str:
    return f"step_{step:06d}.npz"


def is_audited_step(step: int, every_n_steps: int) -> bool:
    """Steps 1, 1 + n, 1 + 2n, ... (as ``audit.loop_distribution``)."""
    return step >= 1 and (step - 1) % every_n_steps == 0


def extract(tensors: Mapping[str, torch.Tensor], uids: Optional[Sequence], *,
            max_response_length: int, rl_coef: float = 1.0, kd_coef: Optional[float] = None,
            correct_threshold: float = 0.5) -> Dict[str, np.ndarray]:
    """The audit arrays of one batch (``DataProto.batch`` tensors, ``[B, L]`` on the response).

    Needs ``responses``, ``response_mask``, ``advantages``, ``old_log_probs`` and
    ``token_level_scores``. With ``kd_coef`` (an OPD sampled-token teacher) it also needs
    ``teacher_log_probs`` and adds ``teacher_log_prob``, ``r`` and ``coef``.
    """
    mask = tensors["response_mask"].detach().to("cpu").bool()
    if mask.dim() != 2:
        raise ValueError(f"response_mask must be [B, L], got {tuple(mask.shape)}")
    names = ["responses", "advantages", "old_log_probs"]
    if kd_coef is not None:
        names.append("teacher_log_probs")
    for name in names:
        if name not in tensors:
            raise KeyError(f"the batch has no {name!r}")
        if tuple(tensors[name].shape) != tuple(mask.shape):
            raise ValueError(f"{name} {tuple(tensors[name].shape)} does not match response_mask "
                             f"{tuple(mask.shape)}")

    def flat(name, dtype):
        """The row-major masked values of ``name``: row i's tokens, in order, then row i + 1's."""
        values = tensors[name].detach().to("cpu")[mask]
        return (values if dtype == np.int32 else values.float()).numpy().astype(dtype)

    lengths = mask.sum(-1).numpy().astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    advantage = flat("advantages", np.float32)
    out = {
        "token_id": flat("responses", np.int32),
        "advantage": advantage,
        "student_log_prob": flat("old_log_probs", np.float32),
    }
    if kd_coef is not None:
        teacher = flat("teacher_log_probs", np.float32)
        r = teacher - out["student_log_prob"]
        out.update(teacher_log_prob=teacher, r=r,
                   coef=(float(rl_coef) * advantage + float(kd_coef) * r).astype(np.float32))

    rows = len(lengths)
    row_advantage = np.zeros(rows, np.float32)
    spread = np.zeros(rows, np.float32)
    for i in range(rows):
        start, stop = offsets[i], offsets[i + 1]
        if stop > start:
            row_advantage[i] = advantage[start]
            spread[i] = np.abs(advantage[start:stop] - advantage[start]).max()
    if "token_level_scores" not in tensors:
        raise KeyError("the batch has no 'token_level_scores'")
    scores = tensors["token_level_scores"]
    if scores.dim() != 2 or scores.shape[0] != rows:
        raise ValueError(f"token_level_scores {tuple(scores.shape)} is not [{rows}, L]")
    score = scores.detach().to("cpu").float().sum(-1).numpy()
    uid = np.array([str(u) for u in uids] if uids is not None else [""] * rows)
    if len(uid) != rows:
        raise ValueError(f"{len(uid)} uids for {rows} rows")
    out.update(
        offsets=offsets, uid=uid, score=score.astype(np.float32),
        correct=score >= correct_threshold, response_length=lengths.astype(np.int32),
        truncated=lengths >= int(max_response_length), row_advantage=row_advantage,
        row_advantage_spread=spread,
    )
    return out


def write_step(directory: str, step: int, arrays: Mapping[str, np.ndarray],
               meta: Mapping[str, object]) -> Tuple[int, Optional[str]]:
    """Write ``step_<step>.npz`` uncompressed, through a temporary file that is removed on
    failure. An existing file of the step (an earlier execution of it: a crashed attempt before
    a resume, or an earlier run in the same output directory) is kept as
    ``step_<step>.npz.stale-<time>``, so ``step_<step>.npz`` always belongs to the latest
    execution of the step, the one the final model descends from. Returns the size in bytes and
    the stale file's path (or None)."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, step_file_name(step))
    tmp = path + ".partial.npz"
    scalars = {name: np.array(value) for name, value in meta.items()}
    try:
        # float32 log-probs barely compress; savez_compressed would block the driver for seconds
        np.savez(tmp, **arrays, **scalars)
        stale = None
        if os.path.exists(path):
            stale = f"{path}.stale-{time.strftime('%Y%m%d-%H%M%S')}"
            os.replace(path, stale)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return os.path.getsize(path), stale


def read_step(path: str) -> Dict[str, np.ndarray]:
    """All arrays of one audited step (scalars as 0-d arrays)."""
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def opd_coefficients(looprl: Mapping) -> Optional[Dict[str, object]]:
    """``rl_coef``, ``kd_coef`` and the teacher description of an OPD sampled-token run, or None
    (no teacher log-probs: GRPO, RLTT, PLC, EP-GRPO, OPD ``full``)."""
    if looprl.get("method") != "opd":
        return None
    from looprl_method.opd import OPDSettings
    settings = OPDSettings.from_mapping(dict(looprl.get("opd") or {}))
    if not settings.sampled_teacher:
        return None
    return {"rl_coef": settings.rl_coef, "kd_coef": settings.kd_coef,
            "estimator": settings.estimator, "teacher": settings.teacher,
            "omega": settings.omega}


def _report_failure(directory: Optional[str], step: int, exc: BaseException) -> Dict[str, float]:
    """Log the failure first, then try to leave ``error_step_<step>.txt`` (the directory itself
    may be the problem: disk full, not writable)."""
    print(f"advantage_audit: step {step} failed: {exc!r}", flush=True)
    if directory:
        try:
            os.makedirs(directory, exist_ok=True)
            with open(os.path.join(directory, f"error_step_{step:06d}.txt"), "w") as fh:
                fh.write(repr(exc) + "\n")
        except OSError:
            pass
    return {PREFIX + "error": 1.0}


def audit_batch(batch, step: int, settings: Mapping, looprl: Mapping,
                max_response_length: int) -> Dict[str, float]:
    """Write one step's audit from a verl ``DataProto``; returns ``advantage_audit/*`` metrics.
    Never raises: a failure is logged, written to ``error_step_<step>.txt`` when possible and
    reported as a metric."""
    directory = settings.get("dir") if isinstance(settings, Mapping) else None
    started = time.time()
    try:
        if not directory:
            raise KeyError("advantage audit settings have no 'dir'")
        opd = opd_coefficients(looprl)
        tensors = batch.batch
        uids = batch.non_tensor_batch.get("uid") if batch.non_tensor_batch else None
        arrays = extract(tensors, uids, max_response_length=max_response_length,
                         rl_coef=opd["rl_coef"] if opd else 1.0,
                         kd_coef=opd["kd_coef"] if opd else None)
        meta = {"step": step, "method": str(looprl.get("method")), "has_teacher": opd is not None,
                "rl_coef": float(opd["rl_coef"]) if opd else float("nan"),
                "kd_coef": float(opd["kd_coef"]) if opd else float("nan"),
                "estimator": str(opd["estimator"]) if opd else "",
                "teacher": str(opd["teacher"]) if opd else "",
                "omega": float(opd["omega"]) if opd else float("nan")}
        size, stale = write_step(directory, step, arrays, meta)
    except Exception as exc:  # the audit must not stop training
        return _report_failure(directory, step, exc)
    if stale:
        print(f"advantage_audit: step {step} existed, kept the earlier file as {stale}",
              flush=True)
    return {PREFIX + "tokens": float(len(arrays["advantage"])),
            PREFIX + "responses": float(len(arrays["response_length"])),
            PREFIX + "megabytes": size / 2 ** 20,
            PREFIX + "write_s": time.time() - started,
            PREFIX + "replaced_stale": float(stale is not None)}


class AdvantageAuditTrainerMixin:
    """Hook of verl's trainer (``verl09_launcher.LoopRLTrainer``) for ``audit.advantage_tokens``.

    Needs ``self.config`` (the native verl config, with ``actor_rollout_ref.looprl`` and
    ``data.max_response_length``) and ``self.global_steps``. Audits the batch that
    ``_update_actor`` received, after the update has run (so a step whose update fails writes
    nothing; verl 0.9.1's ``_update_actor`` only sets ``batch.meta_info`` and sends a converted
    copy to the workers, and ``fit`` reads the same batch afterwards), and adds its metrics to the
    update's output (the fit loop's metrics dict is local to ``fit``). The write time is part of
    ``timing_s/update_actor``. Without the setting it passes through; no audit error reaches
    training.
    """

    def _advantage_audit_settings(self) -> Optional[dict]:
        if not hasattr(self, "_looprl_advantage_audit"):
            settings = self.config.actor_rollout_ref.looprl.get("advantage_audit")
            if settings is not None and not isinstance(settings, dict):
                from omegaconf import OmegaConf
                settings = OmegaConf.to_container(settings, resolve=True)
            self._looprl_advantage_audit = settings or None
        return self._looprl_advantage_audit

    def _advantage_audit(self, batch) -> Optional[Dict[str, float]]:
        step = getattr(self, "global_steps", None)
        try:
            settings = self._advantage_audit_settings()
            if not settings or not is_audited_step(step, int(settings.get("every_n_steps", 1))):
                return None
            looprl = self.config.actor_rollout_ref.looprl
            if not isinstance(looprl, dict):
                from omegaconf import OmegaConf
                looprl = OmegaConf.to_container(looprl, resolve=True)
            max_length = int(self.config.data.max_response_length)
        except Exception as exc:  # the audit must not stop training
            return _report_failure(None, step if isinstance(step, int) else -1, exc)
        return audit_batch(batch, step, settings, looprl, max_length)

    def _update_actor(self, batch, *args, **kwargs):
        output = super()._update_actor(batch, *args, **kwargs)
        metrics = self._advantage_audit(batch)
        if metrics:
            output.meta_info.setdefault("metrics", {}).update(
                {key: [value] for key, value in metrics.items()})  # reduce_metrics: mean
        return output


def summary(path: str) -> str:
    """One line of JSON with the step's main magnitudes (for a quick look from the shell)."""
    data = read_step(path)
    a = data["advantage"].astype(np.float64)
    out = {"step": int(data["step"]), "tokens": int(a.size),
           "rms_advantage": float(np.sqrt(np.mean(a ** 2))) if a.size else None}
    if bool(data["has_teacher"]) and a.size:
        r = data["r"].astype(np.float64)
        beta = float(data["kd_coef"])
        out.update(mean_r=float(r.mean()), rms_beta_r=float(beta * np.sqrt(np.mean(r ** 2))),
                   rms_coef=float(np.sqrt(np.mean(data["coef"].astype(np.float64) ** 2))))
    return json.dumps(out)
