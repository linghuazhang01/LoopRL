"""Refreshed OPD anchor (``opd.teacher: refresh``): the driver-side KL-threshold rule and its state.

The merged paper's main method (user 2026-12-02; rule revised 2026-12-03, calibration on the
frozen-anchor run ``tpw90n1q`` and the online-anchor run in ``plan/method_story_refresh.md`` 4.3).
The teacher is the LoopCD distribution of an anchor copy of the model (``looprl_method.opd``); the
anchor starts as the frozen initial model and is moved to the current model in steps:

- D_t: the token mean, over the response tokens of step t's rollouts, of the divergence the
  estimator itself measures (user 2026-12-16: ``full`` uses full, ``topk`` uses topk, the
  sampled-token estimators use the sampled token):
  - ``sampled`` / ``k2``: k1 = log P^(4)_old(y) - log pi_T(y), the unbiased on-policy estimate of
    KL(P^(4) || pi_T) (the value of k2 overstates the KL by 14-24 % on the frozen-anchor run, so
    k2 is not used here), from the ``compute_log_prob`` pass (``kl_k1_token_mean``);
  - ``full``: the exact full-vocabulary divergence ``opd.divergence`` at every response position;
  - ``topk``: the divergence of the two distributions renormalised on the teacher's top-k tokens.
  For ``full`` / ``topk`` it is the loss's own per-position term ``opd_kd``, read from the training
  forward of ``update_actor`` (one update per step: every micro-batch runs at the parameters that
  sampled step t, as ``old_log_probs`` do), summed over the response tokens of every micro-batch
  and rank and divided by their number (``KD_SUM_METRIC`` / ``KD_TOKENS_METRIC``), so no extra
  forward is run. The statistic is recorded in the state file (``statistic``) and a resume with a
  different one is refused.
- The statistic compared with the threshold is the mean of D over the latest W =
  ``refresh_window`` steps, checked at every step once those W steps all lie in the current phase
  (phase 0 starts at step 1; a phase starts at the step after a refresh).
- The threshold kappa is fixed for the whole run, given in one of two ways:
  ``refresh_threshold`` (an absolute KL, e.g. 0.03), or ``refresh_ratio`` c: kappa = c * the mean
  of D over the run's first W steps (D_1 .. D_W, the frozen initial anchor), set at step W.
- When the W-step mean falls below kappa after step t, at the start of step t + 1 the actor's
  weights (after step t's update, i.e. the policy that samples step t + 1) are written to
  ``<output>/opd_refresh/anchor_after_step_<t>`` and the teacher engine is rebuilt from that
  directory: the teacher becomes the current model's LoopCD distribution, frozen until the next
  refresh. A new phase starts at step t + 1, so a phase lasts at least W steps.

On the frozen-anchor run both forms (kappa = 0.03, or 0.7 x the first 5 steps = 0.0304) first fire
after step 27. The online-anchor run, whose D is the current model's distance to its own LoopCD
distribution (where every phase starts after a refresh), stays near 0.042, and the frozen-anchor
plateau is about 0.021, so kappa = 0.03 lies between the two. A fixed kappa slows the refreshes
down as the extrapolation accumulates (a sharper anchor starts its phase at a larger D). If the
first window of a phase is already below kappa, the anchor moves every W steps; the driver logs a
warning. Every phase uses the same w (no cap, user decision).

Entropy-scaled w with a per-phase threshold (user 2026-12-19; ``refresh_phase_ratio`` c and
``omega_entropy_scaled``):

- kappa of a phase = c * D at the phase's first step. At that step the anchor is the model that
  sampled the step (phase 0: the initial model; later: the weights the refresh copied), so D there
  is the k1 estimate of KL(anchor || teacher), the distance the phase starts from. The rule is then
  "refresh once the student has closed 1 - c of that distance" and it scales with w by itself (the
  starting distance is about w^2 / 2 times the variance of the loop contrast).
- with ``omega_entropy_scaled`` the phase after a refresh uses w_m = w_0 * min(1, H_m / H_0): H_t
  is the token mean of the last loop's entropy on step t's rollouts (the ``compute_log_prob``
  pass), H_0 its mean over steps 1 .. W and H_m its mean over the W steps that triggered the
  refresh. Phase 0 uses w_0 = ``opd.omega``. The driver sends w_m to every actor rank
  (``set_opd_omega``) right after the anchor moves. It needs the per-phase threshold: a fixed KL
  threshold does not shrink with w.

The state (every step's D, with entropy-scaled w every step's H and every event's w, the refresh
events and their anchor directories) is written to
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
# D_t per estimator (``OPDSettings.refresh_statistic``); the metric is opd_refresh/<name without
# _token_mean>: kl_k1 (sampled, k2), kl_full, kl_topk
STATISTICS = ("kl_k1_token_mean", "kl_full_token_mean", "kl_topk_token_mean")
# full / topk: per micro-batch sums of opd_kd and of the response tokens (verl09_losses, aggregated
# as SUM); D_t = their ratio, which the driver reads from update_actor's metrics
KD_SUM_METRIC = "opd_refresh/kd_token_sum"
KD_TOKENS_METRIC = "opd_refresh/kd_token_count"


def statistic_metric(statistic: str) -> str:
    return "opd_refresh/" + statistic[:-len("_token_mean")]


def _metric_value(value) -> float:
    """A driver-side metric as one float: verl gives a list (per rank or per micro-batch), a
    ``Metric`` or a number; lists are averaged."""
    value = getattr(value, "value", value)
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("empty metric list")
        return sum(_metric_value(v) for v in value) / len(value)
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _lookup_kd_metric(metrics: Mapping, name: str):
    for key in (name, "actor/" + name):
        if key in metrics:
            return metrics[key]
    return None


def kd_token_mean_from_metrics(metrics: Mapping) -> float:
    """D_t of ``full`` / ``topk``: the summed ``opd_kd`` over the summed response tokens. Both
    metrics are aggregated the same way (a mean or a sum over ranks / micro-batches), so their
    ratio is the token mean over the whole step. Accepts both unprefixed worker keys and verl's
    ``actor/``-prefixed keys from ``RayPPOTrainer._update_actor``."""
    raw_total = _lookup_kd_metric(metrics, KD_SUM_METRIC)
    raw_tokens = _lookup_kd_metric(metrics, KD_TOKENS_METRIC)
    missing = [name for name, val in ((KD_SUM_METRIC, raw_total), (KD_TOKENS_METRIC, raw_tokens))
               if val is None]
    if missing:
        raise RuntimeError(f"opd.teacher=refresh: update_actor returned no {missing} (the "
                           "full / topk loss writes them)")
    total = _metric_value(raw_total)
    tokens = _metric_value(raw_tokens)
    if not tokens > 0:
        raise ValueError("no response tokens to measure the KL on")
    return total / tokens


def entropy_token_mean(entropys, response_mask) -> float:
    """Token mean over the response of the last loop's entropy (torch tensors [B, L])."""
    if entropys.shape != response_mask.shape:
        raise ValueError(f"shapes differ: entropy {tuple(entropys.shape)}, mask "
                         f"{tuple(response_mask.shape)}")
    mask = response_mask.float()
    total = float(mask.sum())
    if total <= 0:
        raise ValueError("no response tokens to measure the entropy on")
    return float((entropys.float() * mask).sum()) / total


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


# keys added to the rule after state files were first written (a state file without them resumes
# as the rule it was written with)
RULE_DEFAULTS = {"phase_ratio": None, "omega": None}


@dataclass(frozen=True)
class RefreshRule:
    """``window`` W and exactly one of ``threshold`` (a fixed KL), ``ratio`` (c: kappa = c * the
    mean D of the run's first W steps) and ``phase_ratio`` (c: kappa of a phase = c * D at the
    phase's first step). ``omega`` (w_0, with ``phase_ratio`` only) scales w by the entropy: the
    phase after a refresh uses w_0 * min(1, H_m / H_0)."""

    window: int
    threshold: Optional[float] = None
    ratio: Optional[float] = None
    phase_ratio: Optional[float] = None
    omega: Optional[float] = None

    def __post_init__(self):
        w = self.window
        if isinstance(w, bool) or not isinstance(w, int) or w < 1:
            raise ValueError(f"refresh window must be an integer >= 1, got {w!r}")
        given = [n for n in ("threshold", "ratio", "phase_ratio") if getattr(self, n) is not None]
        if len(given) != 1:
            raise ValueError("give exactly one of the refresh threshold (a fixed KL), the "
                             "refresh ratio (x the first window's mean) and the phase ratio (x "
                             f"the KL at the phase's first step); got threshold "
                             f"{self.threshold!r}, ratio {self.ratio!r}, phase ratio "
                             f"{self.phase_ratio!r}")
        if self.threshold is not None and not (0 < self.threshold < math.inf):
            raise ValueError(f"refresh threshold must be a finite KL > 0, got {self.threshold!r}")
        if self.ratio is not None and not 0 < self.ratio < 1:
            raise ValueError(f"refresh ratio must be in (0, 1), got {self.ratio!r}")
        if self.phase_ratio is not None and not 0 < self.phase_ratio < 1:
            raise ValueError(f"refresh phase ratio must be in (0, 1), got {self.phase_ratio!r}")
        if self.omega is not None:
            if self.phase_ratio is None:
                raise ValueError("the entropy-scaled w needs the phase ratio: a fixed KL "
                                 "threshold does not shrink with w")
            if not (0 < self.omega < math.inf):
                raise ValueError(f"the initial w must be a finite number > 0, got {self.omega!r}")

    @property
    def entropy_scaled(self) -> bool:
        return self.omega is not None

    def describe(self, statistic: str = "kl_k1_token_mean") -> str:
        if self.threshold is not None:
            kappa = f"{self.threshold}"
        elif self.ratio is not None:
            kappa = f"{self.ratio} x the mean of steps 1-{self.window}"
        else:
            kappa = f"{self.phase_ratio} x its value at the phase's first step"
        name = {"kl_k1_token_mean": "KL k1", "kl_full_token_mean": "full-vocabulary KL",
                "kl_topk_token_mean": "top-k renormalised KL"}[statistic]
        text = f"the latest {self.window}-step mean of {name} < {kappa}"
        if self.entropy_scaled:
            text += (f"; w of the phase after a refresh = {self.omega} x min(1, H / H_0), H the "
                     f"{self.window}-step mean of the last loop's entropy and H_0 its mean over "
                     f"steps 1-{self.window}")
        return text


@dataclass
class RefreshEvent:
    after_step: int       # last step of the window that met the rule; anchor = weights after it
    phase: int            # the phase this event ends (0: the frozen initial anchor)
    window_mean: float    # mean D of steps after_step - W + 1 .. after_step
    threshold: float      # kappa
    anchor_dir: Optional[str] = None  # set once the anchor has been written and loaded
    executed_at_step: Optional[int] = None
    sync_seconds: Optional[float] = None
    # entropy-scaled w only: w of the phase this event starts and the H_m / H_0 it came from
    omega: Optional[float] = None
    entropy_ratio: Optional[float] = None


class RefreshController:
    """The KL-threshold rule over consecutive steps 1, 2, ... (no I/O)."""

    def __init__(self, rule: RefreshRule):
        self.rule = rule
        self.values: Dict[int, float] = {}
        self.entropies: Dict[int, float] = {}   # H_t (entropy-scaled w only)
        self.events: List[RefreshEvent] = []
        self.phase = 0
        self.phase_start = 1   # first step of the current phase
        self.initial: Optional[float] = None   # mean D of steps 1 .. W
        self.threshold: Optional[float] = rule.threshold
        self.window_mean: Optional[float] = None  # latest W-step mean inside the phase
        self.phase_start_value: Optional[float] = None  # D at the phase's first step
        self.entropy_initial: Optional[float] = None    # H_0: mean H of steps 1 .. W
        self.omega: Optional[float] = rule.omega        # w of the current phase
        self.entropy_ratio: Optional[float] = 1.0 if rule.entropy_scaled else None
        self.last_step = 0

    @property
    def window_fill(self) -> int:
        """Steps of the current phase in the window (W: the rule is checked)."""
        return min(self.last_step - self.phase_start + 1, self.rule.window)

    def observe(self, step: int, value: float,
                entropy: Optional[float] = None) -> Optional[RefreshEvent]:
        """Record D (and, with the entropy-scaled w, H) at ``step`` (must follow the previous
        step); return the event if the W-step mean ending here is below the threshold."""
        if step != self.last_step + 1:
            raise ValueError(f"steps must be consecutive: got {step} after {self.last_step}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"KL estimate at step {step} is not finite: {value!r}")
        if self.rule.entropy_scaled:
            if entropy is None:
                raise ValueError(f"the entropy-scaled w needs the entropy of step {step}")
            entropy = float(entropy)
            if not (math.isfinite(entropy) and entropy > 0):
                raise ValueError(f"entropy at step {step} must be finite and > 0: {entropy!r}")
            self.entropies[step] = entropy
        self.values[step] = value
        self.last_step = step
        window = self.rule.window
        if self.rule.phase_ratio is not None and step == self.phase_start:
            # the anchor is the model that sampled this step: D here is KL(anchor || teacher)
            self.phase_start_value = value
            self.threshold = self.rule.phase_ratio * value
        if step == window and self.initial is None:
            self.initial = sum(self.values[s] for s in range(1, window + 1)) / window
            if self.rule.ratio is not None:
                self.threshold = self.rule.ratio * self.initial
            if self.rule.entropy_scaled:
                self.entropy_initial = sum(self.entropies[s] for s in range(1, window + 1)) / window
        if self.window_fill < window:
            self.window_mean = None
            return None
        self.window_mean = sum(self.values[s] for s in range(step - window + 1, step + 1)) / window
        if self.threshold is None or not self.window_mean < self.threshold:
            return None
        event = RefreshEvent(after_step=step, phase=self.phase, window_mean=self.window_mean,
                             threshold=self.threshold)
        if self.rule.entropy_scaled:
            recent = sum(self.entropies[s] for s in range(step - window + 1, step + 1)) / window
            event.entropy_ratio = min(1.0, recent / self.entropy_initial)
            event.omega = self.rule.omega * event.entropy_ratio
            self.omega, self.entropy_ratio = event.omega, event.entropy_ratio
        self.events.append(event)
        self.phase += 1
        self.phase_start = step + 1
        return event

    @classmethod
    def replay(cls, rule: RefreshRule, values: Mapping[int, float], until: int,
               entropies: Optional[Mapping[int, float]] = None) -> "RefreshController":
        """The controller after observing ``values`` (and ``entropies``) at steps 1 .. ``until``."""
        missing = [s for s in range(1, until + 1) if s not in values]
        if missing:
            raise ValueError(f"cannot replay the refresh rule: no KL value for steps {missing[:5]}"
                             + (" ..." if len(missing) > 5 else ""))
        entropies = entropies or {}
        if rule.entropy_scaled:
            missing = [s for s in range(1, until + 1) if s not in entropies]
            if missing:
                raise ValueError("cannot replay the entropy-scaled w: no entropy for steps "
                                 f"{missing[:5]}" + (" ..." if len(missing) > 5 else ""))
        controller = cls(rule)
        for step in range(1, until + 1):
            controller.observe(step, values[step], entropies.get(step))
        return controller

    def metrics(self) -> Dict[str, float]:
        nan = float("nan")
        metrics = {"opd_refresh/phase": float(self.phase),
                   "opd_refresh/refreshes": float(len(self.events)),
                   "opd_refresh/threshold": nan if self.threshold is None else self.threshold,
                   "opd_refresh/initial": nan if self.initial is None else self.initial,
                   "opd_refresh/window_mean": nan if self.window_mean is None else self.window_mean,
                   "opd_refresh/window_fill": float(max(self.window_fill, 0))}
        if self.rule.phase_ratio is not None:
            start = self.phase_start_value
            metrics["opd_refresh/phase_start_kl"] = nan if start is None else start
        if self.rule.entropy_scaled:
            # after the step that schedules a refresh these are the next phase's w and ratio
            metrics["opd_refresh/omega"] = self.omega
            metrics["opd_refresh/entropy_ratio"] = self.entropy_ratio
            metrics["opd_refresh/entropy"] = self.entropies.get(self.last_step, nan)
            initial = self.entropy_initial
            metrics["opd_refresh/entropy_initial"] = nan if initial is None else initial
        return metrics


def anchor_is_complete(path: str) -> bool:
    return os.path.isfile(os.path.join(path, ANCHOR_COMPLETE))


class RefreshDriver:
    """Driver-side bookkeeping of the refreshed anchor.

    ``before_step(step, wg)`` runs at the start of a step's ``compute_log_prob`` (it executes a
    pending refresh, or restores the anchor of a resumed run); ``after_step(step, old, teacher,
    mask)`` records that step's D and returns the step's ``opd_refresh/*`` metrics. ``wg`` needs
    ``refresh_opd_anchor(path)`` (write the actor's weights to ``path`` and rebuild the teacher
    from it) and ``load_opd_anchor(path)`` (rebuild the teacher from an existing directory); with
    the entropy-scaled w also ``set_opd_omega(w)`` (every rank's teacher uses w from now on).
    ``statistic`` (``STATISTICS``) names D_t: ``kl_k1_token_mean`` is computed by ``after_step``
    from the sampled-token log-probs; the others are passed to ``record`` by the caller.
    """

    def __init__(self, rule: RefreshRule, output_dir: str,
                 log: Callable[[str], None] = print, clock: Callable[[], float] = time.time,
                 statistic: str = "kl_k1_token_mean"):
        if statistic not in STATISTICS:
            raise ValueError(f"refresh statistic must be one of {STATISTICS}, got {statistic!r}")
        self.statistic = statistic
        self.rule = rule
        self.dir = os.path.join(output_dir, STATE_DIR)
        self.state_path = os.path.join(self.dir, STATE_FILE)
        self.controller = RefreshController(self.rule)
        self.pending: Optional[RefreshEvent] = None
        self.started = False
        self._refreshed_at: Optional[int] = None
        self._log = log
        self._clock = clock

    # ---------- state file ----------

    def _state(self) -> dict:
        # the later keys are written only when set: the state file of the earlier rules is unchanged
        rule = {k: v for k, v in asdict(self.rule).items()
                if k not in RULE_DEFAULTS or v != RULE_DEFAULTS[k]}
        state = {"rule": rule, "statistic": self.statistic,
                 "values": {str(k): v for k, v in sorted(self.controller.values.items())},
                 "events": [asdict(e) for e in self.controller.events]}
        if self.rule.entropy_scaled:
            state["entropies"] = {str(k): v
                                  for k, v in sorted(self.controller.entropies.items())}
        return state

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
        saved_rule = state.get("rule")
        if isinstance(saved_rule, dict):
            saved_rule = {**RULE_DEFAULTS, **saved_rule}
        if saved_rule != asdict(self.rule):
            saved = state.get("rule") or {k: state[k] for k in ("ratio", "block") if k in state}
            raise RuntimeError(f"refresh settings changed on resume: saved {saved}; now "
                               f"{asdict(self.rule)}")
        saved_statistic = state.get("statistic", "kl_k1_token_mean")
        if saved_statistic != self.statistic:
            raise RuntimeError(f"refresh statistic changed on resume: saved {saved_statistic}; "
                               f"now {self.statistic} (opd.estimator changed)")
        values = {int(k): float(v) for k, v in state["values"].items()}
        entropies = {int(k): float(v) for k, v in (state.get("entropies") or {}).items()}
        self.controller = RefreshController.replay(self.rule, values, step - 1, entropies)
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
            if executed.omega is not None:  # the replayed w of the phase that anchor started
                wg.set_opd_omega(executed.omega)
                self._log(f"[opd_refresh] resume at step {step}: w = {executed.omega:.4f} "
                          f"(entropy ratio {executed.entropy_ratio:.3f})")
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
        if event.omega is not None:
            wg.set_opd_omega(event.omega)
        event.anchor_dir = path
        event.executed_at_step = step
        event.sync_seconds = self._clock() - t0
        self.pending = None
        self._refreshed_at = step
        scaled = ("" if event.omega is None else
                  f"; w = {event.omega:.4f} (entropy ratio {event.entropy_ratio:.3f})")
        self._log(f"[opd_refresh] step {step}: anchor <- current model (refresh "
                  f"{len(self.controller.events)}, {self.rule.window}-step mean "
                  f"{event.window_mean:.5f} < {event.threshold:.5f}; {event.sync_seconds:.1f} s"
                  f"{scaled}) -> {path}")
        self.save()

    def after_step(self, step: int, old_log_probs, teacher_log_probs, response_mask,
                   entropys=None) -> Dict[str, float]:
        """D_t = k1 from the sampled-token log-probs (``sampled`` / ``k2``), then ``record``.
        ``entropys`` (the last loop's per-token entropy) gives H_t for the entropy-scaled w."""
        if self.statistic != "kl_k1_token_mean":
            raise RuntimeError(f"after_step computes KL k1; this run's statistic is "
                               f"{self.statistic} (use record)")
        return self.record(step, kl_k1_token_mean(old_log_probs, teacher_log_probs,
                                                  response_mask),
                           self.step_entropy(entropys, response_mask))

    def step_entropy(self, entropys, response_mask) -> Optional[float]:
        """H_t of the entropy-scaled w (None when the rule does not use it)."""
        if not self.rule.entropy_scaled:
            return None
        if entropys is None:
            raise RuntimeError("opd.omega_entropy_scaled needs the last loop's entropy from "
                               "compute_log_prob (entropys)")
        return entropy_token_mean(entropys, response_mask)

    def record(self, step: int, value: float, entropy: Optional[float] = None) -> Dict[str, float]:
        """Record D_t = ``value`` (this run's ``statistic``), with the entropy-scaled w also
        H_t = ``entropy``, and return the step's metrics."""
        phase_start = self.controller.phase_start
        event = self.controller.observe(step, value, entropy)
        if self.rule.phase_ratio is not None and step == phase_start:
            self._log(f"[opd_refresh] step {step}: phase {self.controller.phase} starts at KL "
                      f"{value:.5f}; threshold {self.controller.threshold:.5f}")
        elif step == self.rule.window and self.controller.initial is not None:
            self._log(f"[opd_refresh] step {step}: mean KL of steps 1-{step} "
                      f"{self.controller.initial:.5f}; threshold {self.controller.threshold:.5f}")
        if event is not None:
            self.pending = event
            scaled = ("" if event.omega is None else
                      f" with w = {event.omega:.4f} (entropy ratio {event.entropy_ratio:.3f})")
            self._log(f"[opd_refresh] step {step}: {self.rule.window}-step mean "
                      f"{event.window_mean:.5f} < {event.threshold:.5f}; refresh at step "
                      f"{step + 1}{scaled}")
            if event.phase > 0 and step - phase_start + 1 == self.rule.window:
                self._log(f"[opd_refresh] warning: the first {self.rule.window} steps after the "
                          f"refresh at step {phase_start} are already below the threshold; the "
                          f"anchor moves every {self.rule.window} steps while this lasts")
        self.save()
        metrics = self.controller.metrics()
        metrics[statistic_metric(self.statistic)] = value
        metrics["opd_refresh/refreshed"] = float(self._refreshed_at == step)
        metrics["opd_refresh/scheduled"] = float(event is not None)
        return metrics


class RefreshTrainerMixin:
    """Hooks of verl's trainer (``verl09_launcher.LoopRLTrainer``) for ``opd.teacher: refresh``.

    Needs ``self.config`` (the native verl config), ``self.global_steps`` (1 on a fresh run, N + 1
    after resuming from ``global_step_N``) and ``self.actor_rollout_wg``. ``_compute_old_log_prob``
    calls ``_opd_refresh_before_old_log_prob`` first and ``_opd_refresh_after_old_log_prob`` once
    it has ``old_log_probs`` and ``teacher_log_probs`` (``sampled`` / ``k2``: D_t is k1 there);
    ``full`` / ``topk`` record D_t in ``_update_actor`` from the training forward's
    ``KD_SUM_METRIC`` / ``KD_TOKENS_METRIC``. The step's ``opd_refresh/*`` metrics ride on
    ``_update_actor``'s output (the fit loop's metrics dict is local to ``fit``). Other methods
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
                        settings.refresh_rule(), str(self.config.trainer.default_local_dir),
                        statistic=settings.refresh_statistic)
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
        if refresh.statistic != "kl_k1_token_mean":
            # full / topk: D_t comes from the training forward (_update_actor); H_t is kept for it
            self._looprl_refresh_entropy = refresh.step_entropy(result.get("entropys"),
                                                                response_mask)
            return
        self._looprl_refresh_metrics = refresh.after_step(
            self.global_steps, result["old_log_probs"], result["teacher_log_probs"], response_mask,
            result.get("entropys"))

    def _update_actor(self, *args, **kwargs):
        output = super()._update_actor(*args, **kwargs)
        refresh = self._opd_refresh()
        if refresh is not None and refresh.statistic != "kl_k1_token_mean":
            metrics = output.meta_info.setdefault("metrics", {})
            value = kd_token_mean_from_metrics(metrics)
            for key in (KD_SUM_METRIC, KD_TOKENS_METRIC):
                metrics.pop(key, None)  # raw sums: only their ratio is meaningful
                metrics.pop("actor/" + key, None)
            self._looprl_refresh_metrics = refresh.record(
                self.global_steps, value, getattr(self, "_looprl_refresh_entropy", None))
            self._looprl_refresh_entropy = None
        extra = getattr(self, "_looprl_refresh_metrics", None)
        if extra:
            metrics = output.meta_info.setdefault("metrics", {})
            metrics.update({key: [value] for key, value in extra.items()})  # reduce_metrics: mean
            self._looprl_refresh_metrics = None
        return output
