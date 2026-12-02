"""Refreshed OPD anchor (``opd.teacher: refresh``): the driver-side KL-threshold rule and its state.

The merged paper's main method (user 2026-12-02; calibration on the frozen-anchor run ``tpw90n1q``
in ``plan/method_story_refresh.md`` 4.3). The teacher is the LoopCD distribution of an anchor copy
of the model (``looprl_method.opd``); the anchor starts as the frozen initial model and is moved to
the current model in steps:

- D_t: the token mean, over the response tokens of step t's rollouts, of
  k1 = log P^(4)_old(y) - log pi_T(y), the unbiased on-policy estimate of KL(P^(4) || pi_T) (the
  value of k2 overstates the KL by 14-24 % on the frozen-anchor run, so k2 is not used here).
- Blocks: D is averaged over blocks of K = ``refresh_block`` consecutive steps, counted from the
  start of each phase (phase 0 starts at step 1).
- The first block of a phase is its reference D_ref. The first later block whose mean is below
  c * D_ref (c = ``refresh_ratio``) ends the phase after its last step t.
- At the start of step t + 1 the actor's weights (after step t's update, i.e. the policy that
  samples step t + 1) are written to ``<output>/opd_refresh/anchor_after_step_<t>`` and the teacher
  engine is rebuilt from that directory: the teacher becomes the current model's LoopCD
  distribution, frozen until the next refresh. A new phase starts at step t + 1.

With c = 0.7, K = 5 the rule replayed on the frozen-anchor run refreshes first after step 30
(reference 0.0434, threshold 0.0304, block 26-30 = 0.0283). Every phase uses the same w (no cap on
the accumulated extrapolation, user decision); the measured effective strength is reported per
phase.

The state (every step's D, the refresh events and their anchor directories) is written to
``<output>/opd_refresh/state.json`` after every step. A resumed run (first step N > 1) replays the
rule on D_1 .. D_{N-1}: an event that ended at step N - 1 is executed at step N (from the resumed
weights, which are the weights it would have used); otherwise the latest executed event's anchor
directory is loaded. Pure Python apart from ``kl_k1_token_mean``; the driver (``verl09_launcher``)
calls ``RefreshDriver`` and the actor worker (``verl09_workers``) does the weight sync.
"""

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Mapping, Optional

from looprl_method.anchor import ANCHOR_COMPLETE  # written last into an anchor directory

STATE_DIR = "opd_refresh"
STATE_FILE = "state.json"
ANCHOR_PREFIX = "anchor_after_step_"


def kl_k1_token_mean(old_log_probs, teacher_log_probs, response_mask) -> float:
    """Token mean over the response of ``log P^(4)_old(y) - log pi_T(y)`` (torch tensors [B, L])."""
    if old_log_probs.shape != teacher_log_probs.shape or old_log_probs.shape != response_mask.shape:
        raise ValueError(f"shapes differ: old {tuple(old_log_probs.shape)}, teacher "
                         f"{tuple(teacher_log_probs.shape)}, mask {tuple(response_mask.shape)}")
    mask = response_mask.float()
    total = float(mask.sum())
    if total <= 0:
        raise ValueError("no response tokens to measure the KL on")
    return float(((old_log_probs.float() - teacher_log_probs.float()) * mask).sum()) / total


@dataclass
class RefreshEvent:
    after_step: int       # last step of the block that met the rule; anchor = weights after it
    phase: int            # the phase this event ends (0: the frozen initial anchor)
    block_mean: float     # mean D of that block
    reference: float      # the phase's reference D_ref (its first block's mean)
    anchor_dir: Optional[str] = None  # set once the anchor has been written and loaded
    executed_at_step: Optional[int] = None
    sync_seconds: Optional[float] = None


class RefreshController:
    """The KL-threshold rule over consecutive steps 1, 2, ... (no I/O)."""

    def __init__(self, ratio: float, block: int):
        if not 0 < ratio < 1:
            raise ValueError(f"refresh ratio must be in (0, 1), got {ratio!r}")
        if isinstance(block, bool) or not isinstance(block, int) or block < 1:
            raise ValueError(f"refresh block must be an integer >= 1, got {block!r}")
        self.ratio = float(ratio)
        self.block = block
        self.values: Dict[int, float] = {}
        self.events: List[RefreshEvent] = []
        self.phase = 0
        self.reference: Optional[float] = None
        self._buffer: List[float] = []
        self.last_step = 0

    @property
    def threshold(self) -> Optional[float]:
        return None if self.reference is None else self.ratio * self.reference

    def observe(self, step: int, value: float) -> Optional[RefreshEvent]:
        """Record D at ``step`` (must follow the previous step); return the event if the block
        that ends here meets the rule."""
        if step != self.last_step + 1:
            raise ValueError(f"steps must be consecutive: got {step} after {self.last_step}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"KL estimate at step {step} is not finite: {value!r}")
        self.values[step] = value
        self.last_step = step
        self._buffer.append(value)
        if len(self._buffer) < self.block:
            return None
        mean = sum(self._buffer) / len(self._buffer)
        self._buffer = []
        if self.reference is None:
            self.reference = mean
            return None
        if mean < self.ratio * self.reference:
            event = RefreshEvent(after_step=step, phase=self.phase, block_mean=mean,
                                 reference=self.reference)
            self.events.append(event)
            self.phase += 1
            self.reference = None
            return event
        return None

    @classmethod
    def replay(cls, ratio: float, block: int, values: Mapping[int, float],
               until: int) -> "RefreshController":
        """The controller after observing ``values`` at steps 1 .. ``until``."""
        missing = [s for s in range(1, until + 1) if s not in values]
        if missing:
            raise ValueError(f"cannot replay the refresh rule: no KL value for steps {missing[:5]}"
                             + (" ..." if len(missing) > 5 else ""))
        controller = cls(ratio, block)
        for step in range(1, until + 1):
            controller.observe(step, values[step])
        return controller

    def metrics(self) -> Dict[str, float]:
        nan = float("nan")
        return {"opd_refresh/phase": float(self.phase),
                "opd_refresh/refreshes": float(len(self.events)),
                "opd_refresh/reference": nan if self.reference is None else self.reference,
                "opd_refresh/threshold": nan if self.threshold is None else self.threshold,
                "opd_refresh/block_fill": float(len(self._buffer))}


def anchor_is_complete(path: str) -> bool:
    return os.path.isfile(os.path.join(path, ANCHOR_COMPLETE))


class RefreshDriver:
    """Driver-side bookkeeping of the refreshed anchor.

    ``before_step(step, wg)`` runs at the start of a step's ``compute_log_prob`` (it executes a
    pending refresh, or restores the anchor of a resumed run); ``after_step(step, old, teacher,
    mask)`` records that step's D and returns the step's ``opd_refresh/*`` metrics. ``wg`` needs
    ``refresh_opd_anchor(path)`` (write the actor's weights to ``path`` and rebuild the teacher
    from it) and ``load_opd_anchor(path)`` (rebuild the teacher from an existing directory).
    """

    def __init__(self, ratio: float, block: int, output_dir: str,
                 log: Callable[[str], None] = print, clock: Callable[[], float] = time.time):
        self.ratio, self.block = float(ratio), int(block)
        self.dir = os.path.join(output_dir, STATE_DIR)
        self.state_path = os.path.join(self.dir, STATE_FILE)
        self.controller = RefreshController(self.ratio, self.block)
        self.pending: Optional[RefreshEvent] = None
        self.started = False
        self._refreshed_at: Optional[int] = None
        self._log = log
        self._clock = clock

    # ---------- state file ----------

    def _state(self) -> dict:
        return {"ratio": self.ratio, "block": self.block, "statistic": "kl_k1_token_mean",
                "values": {str(k): v for k, v in sorted(self.controller.values.items())},
                "events": [asdict(e) for e in self.controller.events]}

    def save(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self._state(), f, indent=1)
        os.replace(tmp, self.state_path)

    def _load_state(self) -> Optional[dict]:
        if not os.path.isfile(self.state_path):
            return None
        with open(self.state_path) as f:
            return json.load(f)

    # ---------- per step ----------

    def _start(self, step: int, wg) -> None:
        state = self._load_state()
        if step == 1:
            if state is not None:  # a previous run in the same output directory
                stale = f"{self.state_path}.stale-{int(self._clock())}"
                os.replace(self.state_path, stale)
                self._log(f"[opd_refresh] fresh start: moved the old state to {stale}")
            self.started = True
            self.save()
            return
        if state is None:
            raise RuntimeError(f"resuming at step {step} needs {self.state_path} (the refresh "
                               "state of the run being resumed)")
        if (float(state["ratio"]), int(state["block"])) != (self.ratio, self.block):
            raise RuntimeError(f"refresh settings changed on resume: saved ratio "
                               f"{state['ratio']}, block {state['block']}; now {self.ratio}, "
                               f"{self.block}")
        values = {int(k): float(v) for k, v in state["values"].items()}
        self.controller = RefreshController.replay(self.ratio, self.block, values, step - 1)
        saved = {int(e["after_step"]): e for e in state.get("events", [])}
        executed = None
        for event in self.controller.events:
            if event.after_step == step - 1:
                self.pending = event  # its sync happens now, from the resumed weights
                continue
            record = saved.get(event.after_step) or {}
            event.anchor_dir = record.get("anchor_dir")
            event.executed_at_step = record.get("executed_at_step")
            event.sync_seconds = record.get("sync_seconds")
            if not event.anchor_dir or not anchor_is_complete(event.anchor_dir):
                raise RuntimeError(f"resume: the anchor of the refresh after step "
                                   f"{event.after_step} is missing or incomplete "
                                   f"({event.anchor_dir!r})")
            executed = event
        if self.pending is None and executed is not None:
            t0 = self._clock()
            wg.load_opd_anchor(executed.anchor_dir)
            self._log(f"[opd_refresh] resume at step {step}: loaded the anchor "
                      f"{executed.anchor_dir} ({self._clock() - t0:.1f} s)")
        elif self.pending is None:
            self._log(f"[opd_refresh] resume at step {step}: no refresh yet, frozen initial anchor")
        self.started = True
        self.save()

    def before_step(self, step: int, wg) -> None:
        if not self.started:
            self._start(step, wg)
        self._refreshed_at = None
        if self.pending is None:
            return
        event = self.pending
        path = os.path.join(self.dir, f"{ANCHOR_PREFIX}{event.after_step}")
        t0 = self._clock()
        wg.refresh_opd_anchor(path)
        if not anchor_is_complete(path):
            raise RuntimeError(f"the actor worker did not finish the anchor directory {path}")
        event.anchor_dir = path
        event.executed_at_step = step
        event.sync_seconds = self._clock() - t0
        self.pending = None
        self._refreshed_at = step
        self._log(f"[opd_refresh] step {step}: anchor <- current model (refresh "
                  f"{len(self.controller.events)}, block mean {event.block_mean:.5f} < "
                  f"{self.ratio} x {event.reference:.5f}; {event.sync_seconds:.1f} s) -> {path}")
        self.save()

    def after_step(self, step: int, old_log_probs, teacher_log_probs,
                   response_mask) -> Dict[str, float]:
        value = kl_k1_token_mean(old_log_probs, teacher_log_probs, response_mask)
        reference = self.controller.reference
        event = self.controller.observe(step, value)
        if event is not None:
            self.pending = event
            self._log(f"[opd_refresh] step {step}: block mean {event.block_mean:.5f} < "
                      f"{self.ratio} x {event.reference:.5f}; refresh at step {step + 1}")
        self.save()
        metrics = self.controller.metrics()
        if event is not None:  # report the phase that just ended at its last step
            metrics["opd_refresh/reference"] = reference
            metrics["opd_refresh/threshold"] = self.ratio * reference
        metrics["opd_refresh/kl_k1"] = value
        metrics["opd_refresh/refreshed"] = float(self._refreshed_at == step)
        metrics["opd_refresh/scheduled"] = float(event is not None)
        return metrics


class RefreshTrainerMixin:
    """Hooks of verl's trainer (``verl09_launcher.LoopRLTrainer``) for ``opd.teacher: refresh``.

    Needs ``self.config`` (the native verl config), ``self.global_steps`` (1 on a fresh run, N + 1
    after resuming from ``global_step_N``) and ``self.actor_rollout_wg``. ``_compute_old_log_prob``
    calls ``_opd_refresh_before_old_log_prob`` first and ``_opd_refresh_after_old_log_prob`` once
    it has ``old_log_probs`` and ``teacher_log_probs``; the step's ``opd_refresh/*`` metrics ride
    on ``_update_actor``'s output (the fit loop's metrics dict is local to ``fit``). Other methods
    and teachers pass through unchanged.
    """

    def _opd_refresh(self) -> Optional[RefreshDriver]:
        if not hasattr(self, "_looprl_refresh"):
            self._looprl_refresh = None
            looprl = self.config.actor_rollout_ref.looprl
            if looprl.get("method") == "opd":
                from omegaconf import OmegaConf

                from looprl_method.opd import OPDSettings
                values = looprl.get("opd") or {}
                if OmegaConf.is_config(values):
                    values = OmegaConf.to_container(values, resolve=True)
                settings = OPDSettings.from_mapping(values)
                if settings.refresh_teacher:
                    self._looprl_refresh = RefreshDriver(
                        settings.refresh_ratio, settings.refresh_block,
                        str(self.config.trainer.default_local_dir))
        return self._looprl_refresh

    def _opd_refresh_before_old_log_prob(self) -> Optional[RefreshDriver]:
        refresh = self._opd_refresh()
        if refresh is not None:
            refresh.before_step(self.global_steps, self.actor_rollout_wg)
        return refresh

    def _opd_refresh_after_old_log_prob(self, refresh: Optional[RefreshDriver], result: Mapping,
                                        response_mask) -> None:
        if refresh is None:
            return
        self._looprl_refresh_metrics = refresh.after_step(
            self.global_steps, result["old_log_probs"], result["teacher_log_probs"], response_mask)

    def _update_actor(self, *args, **kwargs):
        output = super()._update_actor(*args, **kwargs)
        extra = getattr(self, "_looprl_refresh_metrics", None)
        if extra:
            metrics = output.meta_info.setdefault("metrics", {})
            metrics.update({key: [value] for key, value in extra.items()})  # reduce_metrics: mean
            self._looprl_refresh_metrics = None
        return output
