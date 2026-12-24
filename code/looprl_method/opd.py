"""OPD: on-policy distillation of Ouro's last loop towards the frozen base model's LoopCD policy.

Pure torch, no verl dependency (``tests/test_opd.py``). ``rltt_baseline.verl09_engine`` computes
the teacher's log-probs with a frozen copy of the initial model, ``rltt_baseline.verl09_losses``
applies the loss. Only the verl 0.9.1 engine path implements it (the launcher refuses a verl 0.6.1
training run). Design: ``research/opd_loopcd_design_2026-11-22.md`` (not tracked).

Teacher. With l_t = log P^(t)_base of the frozen initial model (temperature 1) and the
extrapolation strength w (``omega``):

    log pi_T = log_softmax( ((1 + w) l_4 - w l_r) / temperature ),  r = ``ref_loop`` (1)

i.e. "distribution 4 + w (distribution 4 - distribution 1)" in log space, which is LoopCD-Logits
(Liu et al., arXiv 2610.02185, ``rltt_baseline.loop_cd``) of the base model. With the default
``teacher: frozen`` the teacher is fixed for the whole run (it is never the current model), so
distillation has a fixed point instead of re-extrapolating the student every step.

``teacher: online`` (ELPO, user 2026-11-26) instead computes the same formula from the CURRENT
model, with a stop-gradient:

    log pi_T = sg[ log_softmax( ((1 + w) log P^(4)_theta - w log P^(r)_theta) / temperature ) ]

No teacher copy is loaded. ``full`` reads it from the loop-r and last-loop hidden states of the
student's own training forward; ``sampled`` / ``k2`` take its sampled-token log-probs from the
actor's own ``compute_log_prob`` pass (``teacher_log_probs`` at the rollout parameters, no extra
forward). With one optimiser update per step both are the rollout policy's LoopCD distribution,
refreshed every step. The fixed point of distillation then moves with the student (the idealised
argument of the ELPD draft predicts the contrast log P^(4) - log P^(r) to keep growing); this is
the "refreshed teacher" ablation of the frozen teacher.

``teacher: refresh`` (the merged paper's main method, user 2026-12-02; rule revised 2026-12-03)
starts from the frozen teacher and moves its anchor in steps: the driver
(``looprl_method.refresh``) measures the token mean D of the estimator's own divergence on every
step's rollouts (``refresh_statistic``: k1 of KL(P^(4) || pi_T) for ``sampled`` / ``k2``, the
exact full-vocabulary KL for ``full``, the renormalised top-k KL for ``topk``; user 2026-12-16);
when the mean of D over the latest ``refresh_window`` (W = 5) steps of the current phase falls below
a threshold kappa, the actor's current weights are written to a model directory at the start of
the next step and the teacher engine is rebuilt from it (anchor <- theta), so the teacher becomes
the current model's LoopCD distribution, frozen until the next refresh. kappa is fixed for the run:
``refresh_threshold`` (an absolute KL, e.g. 0.03) or ``refresh_ratio`` c (kappa = c * the mean D of
the run's first W steps); or it is set per phase, ``refresh_phase_ratio`` c (user 2026-12-19): kappa
of a phase = c * D at the phase's first step, where the anchor is the model that sampled the step,
so the anchor moves once the student has closed 1 - c of the distance the phase started from.
Exactly one of the three is set. Every phase uses the same w (no cap on the accumulated
extrapolation, user decision), unless ``omega_entropy_scaled: true`` (user 2026-12-19, needs
``refresh_phase_ratio``): phase 0 uses w_0 = ``omega`` and the phase after a refresh uses
w_m = w_0 * min(1, H_m / H_0), H the W-step mean of the last loop's entropy on the rollouts (H_0:
steps 1 .. W; H_m: the W steps that triggered the refresh). The first-order entropy drop a teacher
of strength w imposes is w * C / H with C the covariance of log P^(4) and log P^(4) - log P^(r), so
this rule keeps it at w_0 * C_m / H_0: it shrinks w with the entropy but does not hold the drop per
refresh constant (``experiment_method/merged-loop-rl/discussion/adaptive-w-refresh-2026-12-19``,
not tracked). ``sampled`` / ``k2`` rebuild the CPU-offloaded teacher
engine; ``full`` / ``topk`` reload every rank's unsharded teacher copy from the anchor directory.
Design and the calibration (on k1): ``plan/method_story_refresh.md`` 4.3.

``sharpen_only: true`` (the "sharpened teacher" control) drops the reference loop:
log pi_T = log_softmax((1 + w) log P^(4)_a / temperature), the anchor's last loop sharpened by the
same factor, without the loop-r term. With the frozen anchor it isolates what the loop-1 term adds
to the LoopCD teacher beyond lowering the temperature.

``boost_cap: c`` (the bounded teacher, user 2026-12-18; default null = LoopCD) bounds how far
the teacher raises a token above the anchor's last loop:

    pi_T(y) <= c * P^(4)_a(y)   for every token (at temperature 1)

At every position where LoopCD's teacher already satisfies this, the teacher is LoopCD,
unchanged. Elsewhere the tokens LoopCD would raise more are set to exactly c * P^(4)_a and the
others keep LoopCD's proportions (``rltt_per_loop.bounded_boost``). c = 1.5 with w = 0.5 is the
largest factor the probability-space extrapolation (1 + w) P^(4) - w P^(r) can give a token.
LoopCD's factor (P^(4) / P^(r))^w has no upper bound: a token the last loop gives 1e-3 and the
reference loop 1e-6 is raised about 30-fold at w = 0.5, and ``teacher: refresh`` compounds that at
every refresh (the distillation-only refresh run ``m0w5gp3f`` collapsed onto 1-2 token responses
after its third and fourth refresh; the per-step token mean of pi_T / P^(4) - 1 on the sampled
tokens stays below 3 in the frozen run ``tpw90n1q`` and reaches 1e4 - 1e5 in the refresh runs).
With the bound a response of L tokens gains at most a factor c^L per phase. A first version
capped the factor before normalisation (min(w (l_4 - l_r), log c)); it also weakens the
sharpening wherever the top token has a large l_4 - l_r (the unnormalised factor has geometric
mean 1.24 and 95th percentile 3.9 on the initial model), so the bound is on the normalised ratio.

Student and rollouts. The student is the trained model's last loop P^(4) (the loop evaluated with
w_eval = 0); vLLM samples the rollouts from it, as in GRPO / RLTT / PLC (on-policy).

``student_loop: l`` (LoopOPD / D-LoopOPD, Wang et al., arXiv 2610.10623, Alg. 1 / 2; user
2026-12-12) makes an intermediate loop l < L the student instead: vLLM samples the rollouts from
loop l (the launcher sets the rollout engine's ``total_ut_steps`` to l), and the full-vocabulary
reverse KL of P^(l) is taken on those prefixes against the terminal loop L,

    LoopOPD    (teacher: frozen, omega: 0):  KL( P^(l)_theta || P^(L)_theta0 )         (Eq. 9)
    D-LoopOPD  (teacher: online, omega: 0):  KL( P^(l)_theta || sg[P^(L)_theta] )      (Eq. 11)

with the response-wise normalisation of the paper (``loss_agg: seq-mean-token-mean``) and no
reward. The paper uses l = 2, L = 4. ``full`` estimator and pure distillation only.

Four estimators of the per-position divergence (``estimator``):

- ``sampled`` (reverse KL only): on every response token y_j,

      A_j = sg[ log pi_T(y_j) - log P^(4)_old(y_j) ]            (minus the k1 estimate of KL)
      loss = -agg_j[ PPO_j(A_j) ],  ratio = P^(4)(y_j) / P^(4)_old(y_j)   (1: one update per step)

  With y ~ P^(4) the expected gradient of the per-token term is the gradient of
  KL(P^(4)(.|s) || pi_T(.|s)) at every visited prefix s (E_{y ~ p}[grad log p(y)] = 0). The
  teacher's sampled-token log-probs come from a frozen engine in the ``compute_log_prob`` pass.

- ``full``: the exact divergence over the whole vocabulary at every visited prefix,

      reverse: KL(P^(4)(.|s) || pi_T(.|s)),   forward: KL(pi_T(.|s) || P^(4)(.|s)),
      loss = agg_j[ KL_j ]

  computed inside the student's training forward (``rltt_per_loop.opd_full_kd``) from the hidden
  states of a frozen teacher model that every actor rank holds (``verl09_workers``).

- ``topk`` (user 2026-12-16): ``full`` restricted to the teacher's ``topk`` (k = 32 in the
  configs) most likely tokens at every visited prefix, both distributions renormalised on that set
  S_k(s) = top-k of pi_T(.|s):

      p~(v) = P^(4)(v|s) / P^(4)(S_k|s),   q~(v) = pi_T(v|s) / pi_T(S_k|s),   v in S_k
      reverse: KL(p~ || q~),   forward: KL(q~ || p~),   loss = agg_j[ KL_j ]

  Same forward path and teacher model as ``full`` (``rltt_per_loop.topk_renormalized``). The
  gradient reaches the student's logits on S_k only, so the student's mass outside the teacher's
  top-k is not penalised; ``opd/student_topk_mass`` and ``opd/full_reverse_kl`` monitor it.

- ``k2`` (reverse KL only; KDRL, Xu et al., arXiv 2506.02208, Eq. 6): on every response token,

      R_j = log pi_T(y_j) - log P^(4)(y_j),   loss = agg_j[ R_j^2 / 2 ]

  The gradient flows through the student's log-prob only: grad = -R_j grad log P^(4)(y_j), the
  REINFORCE step with the per-token reward R_j, whose expectation over y ~ P^(4) is the gradient
  of KL(P^(4)(.|s) || pi_T(.|s)) (the value of R^2 / 2 is a biased KL estimate, its gradient is
  not). Same teacher engine as ``sampled``; no PPO ratio or clip (one update per step).

``reward_baseline: false`` (user 2026-12-24; ``sampled`` with ``teacher: online`` only) drops the
normaliser of the teacher, so the token's advantage is the raw loop gap of the current model:

    A_j = sg[ w (log P^(4)_old(y_j) - log P^(r)_old(y_j)) ]        instead of  w (...) - log Z_w

log Z_w depends on the prefix only: at a fixed prefix the expected gradient is the same, the
sampled gradient is not (the raw gap has mean KL(P^(4) || P^(r)) > 0, and the per-response 1/L
weight depends on the sampled tokens). It reads the per-loop log-probs that ``compute_log_prob``
returns anyway: no LoopCD forward and no ``return_extrap_log_probs``.

All four use the token's own term only (no reward-to-go over later tokens) on the student's own
trajectories.

Reward. ``rl_coef`` (default 0) adds GRPO on the batch's outcome advantages, the same element-wise
PPO term as ``trainer: grpo`` (``plc.grpo_policy_loss``), and ``kd_coef`` (beta, default 1) scales
the divergence:

    loss = rl_coef * GRPO(A_outcome) + kd_coef * D

With the defaults the verifiable reward is not part of the objective (pure OPD, the loss is
unchanged): the driver still scores the rollouts (``reasoning/*`` metrics) and computes GRPO
advantages, which the loss then ignores. ``estimator: k2, rl_coef: 1, kd_coef: beta`` is KDRL's
joint objective J_GRPO - beta * k2 with the base model's LoopCD policy as the teacher.
"""

from dataclasses import asdict, dataclass, fields
from typing import Dict, Mapping, Optional, Tuple

import torch

from rltt_baseline import plc

ESTIMATORS = ("sampled", "full", "k2", "topk")
# computed inside the student's training forward from the vocabulary logits (opd_kd): the exact
# full-vocabulary KL, or the KL renormalised on the teacher's top-k tokens
VOCAB_ESTIMATORS = ("full", "topk")
# frozen initial model | the current model (stop-gradient) | anchor refreshed by a KL threshold
TEACHERS = ("frozen", "online", "refresh")
SAMPLED_TOKEN_ESTIMATORS = ("sampled", "k2")   # need the teacher's sampled-token log-probs
DIVERGENCES = ("reverse", "forward")


@dataclass(frozen=True)
class OPDSettings:
    """The ``opd`` config section; ``from_mapping`` validates a dict of user values."""

    enabled: bool = False
    omega: float = 0.5   # w: teacher log pi_T = (1 + w) l_4 - w l_r of the base; 0 = base P^(4)
    ref_loop: int = 1    # reference loop r of the teacher (1-based); the source is the last loop
    estimator: str = "sampled"   # sampled-token k1 PPO | full-vocabulary KL | sampled-token k2
    divergence: str = "reverse"  # reverse KL(P4 || pi_T) | forward KL(pi_T || P4) (full only)
    rl_coef: float = 0.0  # weight of GRPO on the outcome advantages (0: the reward is not used)
    kd_coef: float = 1.0  # beta: weight of the divergence term
    teacher: str = "frozen"  # frozen initial model | online: the current model (stop-gradient)
    #                          | refresh: anchor <- current model when the KL to it stalls
    # teacher: refresh only, exactly one of the three thresholds: refresh when the mean KL k1 of
    # the latest refresh_window steps < refresh_threshold, or < refresh_ratio x the first window's
    # mean, or < refresh_phase_ratio x the KL at the phase's first step
    refresh_threshold: Optional[float] = None  # kappa: a fixed KL
    refresh_ratio: Optional[float] = None      # c: kappa = c * mean D of steps 1 .. W
    refresh_phase_ratio: Optional[float] = None  # c: kappa of a phase = c * D at its first step
    refresh_window: int = 5                    # W: steps in the mean compared with kappa
    # teacher: refresh with refresh_phase_ratio only: w of the phase after a refresh =
    # omega * min(1, H_m / H_0), the last loop's entropy now over its value in steps 1 .. W
    omega_entropy_scaled: bool = False
    sharpen_only: bool = False  # teacher log_softmax((1 + w) log P^(4)_a): no reference-loop term
    # LoopOPD / D-LoopOPD: the student (and the loop vLLM samples from) is this intermediate loop
    # (1-based, < the model's loops) instead of the last loop; None = the last loop
    student_loop: Optional[int] = None
    # estimator topk only (and required there): k, the teacher's most likely tokens per position
    topk: Optional[int] = None
    # bounded teacher: pi_T(y) <= boost_cap * P^(4)_a(y) for every token; None = LoopCD (no bound)
    boost_cap: Optional[float] = None
    # sampled + online only: True: A = w * gap - log Z_w (log pi_T - log P^(4)); False: A = w * gap,
    # gap = log P^(4) - log P^(ref_loop) of the current model, without the per-prefix baseline
    reward_baseline: bool = True

    @classmethod
    def from_mapping(cls, values: Optional[Mapping]) -> "OPDSettings":
        values = dict(values or {})
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise KeyError(f"unknown opd keys {sorted(unknown)}; allowed {sorted(names)}")
        merged = {**asdict(cls()), **values}
        for name in ("enabled", "sharpen_only", "omega_entropy_scaled", "reward_baseline"):
            if not isinstance(merged[name], bool):
                raise TypeError(f"opd.{name} must be a bool, got {merged[name]!r}")
        for name in ("estimator", "divergence", "teacher"):
            if not isinstance(merged[name], str):
                raise TypeError(f"opd.{name} must be a string, got {merged[name]!r}")
        for name in ("omega", "rl_coef", "kd_coef", "refresh_threshold", "refresh_ratio",
                     "refresh_phase_ratio", "boost_cap"):
            value = merged[name]
            if value is None and (name.startswith("refresh_") or name == "boost_cap"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"opd.{name} must be a number, got {value!r}")
            merged[name] = float(value)
        for name in ("ref_loop", "refresh_window", "student_loop", "topk"):
            value = merged[name]
            if value is None and name in ("student_loop", "topk"):
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"opd.{name} must be an integer, got {value!r}")
        settings = cls(**merged)
        settings.validate()
        return settings

    def validate(self, total_loops: Optional[int] = None) -> None:
        if self.omega < 0:
            raise ValueError("opd.omega must be >= 0 (negative values interpolate towards the "
                             "reference loop)")
        if self.ref_loop < 1:
            raise ValueError("opd.ref_loop must be >= 1")
        if total_loops is not None and self.ref_loop >= total_loops:
            raise ValueError(f"opd.ref_loop must be < the {total_loops} loops of the model")
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"opd.estimator must be one of {ESTIMATORS}, got {self.estimator!r}")
        if self.divergence not in DIVERGENCES:
            raise ValueError(f"opd.divergence must be one of {DIVERGENCES}, got "
                             f"{self.divergence!r}")
        if self.estimator == "topk":
            if self.topk is None or self.topk < 2:
                raise ValueError("opd.estimator=topk needs opd.topk, an integer >= 2 (the number "
                                 f"of teacher tokens per position), got {self.topk!r}")
        elif self.topk is not None:
            raise ValueError(f"opd.topk only applies to opd.estimator=topk (estimator is "
                             f"{self.estimator!r})")
        if self.estimator in SAMPLED_TOKEN_ESTIMATORS and self.divergence != "reverse":
            raise ValueError(f"opd.estimator={self.estimator} estimates the reverse KL only (the "
                             "student samples the tokens); use opd.estimator=full for the forward "
                             "KL")
        for name in ("rl_coef", "kd_coef"):
            value = getattr(self, name)
            if not value >= 0 or value == float("inf"):
                raise ValueError(f"opd.{name} must be a finite number >= 0, got {value!r}")
        if self.rl_coef == 0 and self.kd_coef == 0:
            raise ValueError("opd.rl_coef and opd.kd_coef are both 0: the loss would be empty")
        if self.teacher not in TEACHERS:
            raise ValueError(f"opd.teacher must be one of {TEACHERS}, got {self.teacher!r}")
        if self.online_teacher:
            if self.omega == 0 and self.student_loop is None:
                raise ValueError("opd.teacher=online with opd.omega=0 makes the teacher the "
                                 "student itself: the loss and its gradient are zero")
        if self.student_loop is not None:
            if self.student_loop < 1:
                raise ValueError("opd.student_loop must be >= 1")
            if total_loops is not None and self.student_loop >= total_loops:
                raise ValueError(f"opd.student_loop must be < the {total_loops} loops of the "
                                 "model (the last loop is the default student)")
            if self.estimator != "full":
                raise ValueError("opd.student_loop (LoopOPD / D-LoopOPD) is implemented for "
                                 "opd.estimator=full (the full-vocabulary KL of the paper)")
            if self.teacher not in ("frozen", "online"):
                raise ValueError("opd.student_loop needs opd.teacher=frozen (LoopOPD) or online "
                                 f"(D-LoopOPD), got {self.teacher!r}")
            if not self.pure_distillation:
                raise ValueError("opd.student_loop is pure distillation (opd.rl_coef 0, "
                                 "opd.kd_coef 1): the GRPO term is defined on the last loop")
        if self.refresh_window < 1:
            raise ValueError(f"opd.refresh_window must be >= 1, got {self.refresh_window!r}")
        given = [n for n in ("refresh_threshold", "refresh_ratio", "refresh_phase_ratio")
                 if getattr(self, n) is not None]
        if self.refresh_teacher:
            if len(given) != 1:
                raise ValueError("opd.teacher=refresh needs exactly one of opd.refresh_threshold "
                                 "(a fixed KL, e.g. 0.03), opd.refresh_ratio (x the mean KL of "
                                 "the first opd.refresh_window steps, e.g. 0.7) and "
                                 "opd.refresh_phase_ratio (x the KL at the phase's first step, "
                                 f"e.g. 0.5); got {given}")
            if self.omega_entropy_scaled and self.refresh_phase_ratio is None:
                raise ValueError("opd.omega_entropy_scaled needs opd.refresh_phase_ratio: the "
                                 "phase's starting KL shrinks with w, a fixed KL threshold "
                                 f"({given[0]}) does not")
            try:
                self.refresh_rule()
            except ValueError as err:
                raise ValueError(f"opd.{given[0]}: {err}") from None
            if self.omega == 0:
                raise ValueError("opd.teacher=refresh with opd.omega=0: after a refresh the "
                                 "teacher is the student itself")
        elif given or self.omega_entropy_scaled:
            given = given + ["omega_entropy_scaled"] * self.omega_entropy_scaled
            raise ValueError(f"{', '.join('opd.' + n for n in given)} only apply to "
                             f"opd.teacher=refresh (teacher is {self.teacher!r})")
        if self.sharpen_only:
            if self.omega == 0:
                raise ValueError("opd.sharpen_only with opd.omega=0 is the plain anchor last "
                                 "loop; use opd.omega=0 without sharpen_only")
            if self.full_vocab:
                raise ValueError("opd.sharpen_only is implemented for the sampled-token "
                                 f"estimators {SAMPLED_TOKEN_ESTIMATORS}")
        if self.boost_cap is not None:
            if not 1.0 < self.boost_cap < float("inf"):
                raise ValueError("opd.boost_cap must be a finite number > 1 (the largest multiple "
                                 f"of the anchor's probability the teacher may give), got "
                                 f"{self.boost_cap!r}")
            if self.omega == 0:
                raise ValueError("opd.boost_cap with opd.omega=0: the teacher has no contrast "
                                 "term to bound")
            if self.sharpen_only:
                raise ValueError("opd.boost_cap bounds the reference-loop contrast, which "
                                 "opd.sharpen_only drops")
        if not self.reward_baseline:
            if self.estimator != "sampled" or not self.online_teacher:
                raise ValueError("opd.reward_baseline=false (the raw loop gap as the token reward) "
                                 "needs opd.estimator=sampled and opd.teacher=online, got "
                                 f"{self.estimator!r} and {self.teacher!r}")
            if self.sharpen_only or self.boost_cap is not None:
                raise ValueError("opd.reward_baseline=false uses no teacher distribution: "
                                 "opd.sharpen_only and opd.boost_cap do not apply")

    @property
    def full_vocab(self) -> bool:
        """The divergence is computed in the student's training forward from the vocabulary
        logits (``opd_kd``): estimators ``full`` and ``topk``."""
        return self.estimator in VOCAB_ESTIMATORS

    @property
    def refresh_teacher(self) -> bool:
        """The teacher's anchor is refreshed to the current model by the KL-threshold rule
        (``looprl_method.refresh``); it starts as the frozen initial model."""
        return self.teacher == "refresh"

    def refresh_rule(self):
        """The ``looprl_method.refresh.RefreshRule`` of ``teacher: refresh``."""
        from looprl_method.refresh import RefreshRule
        return RefreshRule(window=self.refresh_window, threshold=self.refresh_threshold,
                           ratio=self.refresh_ratio, phase_ratio=self.refresh_phase_ratio,
                           omega=self.omega if self.omega_entropy_scaled else None)

    @property
    def refresh_statistic(self) -> str:
        """D_t of ``teacher: refresh`` (``looprl_method.refresh.STATISTICS``): the estimator's own
        divergence, k1 on the sampled tokens for ``sampled`` / ``k2``."""
        return "kl_k1_token_mean" if self.sampled_teacher else f"kl_{self.estimator}_token_mean"

    @property
    def online_teacher(self) -> bool:
        """The teacher is the current model's LoopCD distribution (stop-gradient), computed from
        the student's own training forward; no frozen copy is loaded."""
        return self.teacher == "online"

    @property
    def actor_teacher_log_probs(self) -> bool:
        """The actor's own ``compute_log_prob`` pass gives ``teacher_log_probs`` (online teacher
        with a sampled-token estimator); no teacher engine is loaded."""
        return self.online_teacher and self.sampled_teacher

    @property
    def frozen_teacher_model(self) -> bool:
        """Every actor rank holds a copy of the initial model (``full`` / ``topk`` with the frozen
        or the refreshed teacher; a refresh reloads it from the anchor directory)."""
        return self.full_vocab and not self.online_teacher

    @property
    def sampled_teacher(self) -> bool:
        """The loss needs the teacher's sampled-token log-probs (``teacher_log_probs`` from the
        ``compute_log_prob`` pass: the frozen engine, or the actor itself with the online
        teacher): estimators ``sampled`` and ``k2``."""
        return self.estimator in SAMPLED_TOKEN_ESTIMATORS

    @property
    def pure_distillation(self) -> bool:
        """``rl_coef = 0, kd_coef = 1``: the original OPD loss, unchanged."""
        return self.rl_coef == 0 and self.kd_coef == 1

    def student_model_kwargs(self) -> dict:
        """Keyword arguments of the student's per-loop forward for the full-vocabulary loss; the
        caller adds ``opd_window`` and, for the frozen teacher, ``opd_teacher_hidden_states`` and
        ``opd_teacher_lm_head``. The online teacher reads the student's own loops instead."""
        kwargs = {"return_opd_kd": True, "opd_omega": self.omega,
                  "opd_divergence": self.divergence}
        if self.online_teacher:
            kwargs.update(opd_online_teacher=True, opd_ref_loop=self.ref_loop)
        if self.student_loop is not None:  # only then: older model directories lack the keyword
            kwargs["opd_student_loop"] = self.student_loop
        if self.topk is not None:  # likewise (model directories before 2026-12-16)
            kwargs["opd_topk"] = self.topk
        if self.boost_cap is not None:  # likewise (model directories before 2026-12-18)
            kwargs["opd_boost_cap"] = self.boost_cap
        return kwargs

    def teacher_model_kwargs(self) -> dict:
        """Keyword arguments of the per-loop forward (``modeling_ouro.py``) that give the
        teacher's log-probs on the sampled tokens: LoopCD-Logits with a fixed strength, no clip.
        The teacher runs without gradient, so ``extrap_ref_grad`` is irrelevant (kept False).
        ``sharpen_only`` adds ``extrap_contrast=False`` (the sharpened last loop, no reference
        loop) and ``boost_cap`` adds ``extrap_boost_cap``; without them the kwargs are
        unchanged."""
        kwargs = {"return_extrap_log_probs": True, "extrap_omega": self.omega,
                  "extrap_ref_loop": self.ref_loop, "extrap_adaptive": False,
                  "extrap_delta_cap": None, "extrap_ref_grad": False}
        if self.sharpen_only:
            kwargs["extrap_contrast"] = False
        if self.boost_cap is not None:
            kwargs["extrap_boost_cap"] = self.boost_cap
        return kwargs

    def describe(self) -> str:
        if self.online_teacher:
            source = "teacher: the current model, stop-gradient"
        elif self.refresh_teacher:
            source = ("teacher: anchor refreshed to the current model when "
                      + self.refresh_rule().describe(self.refresh_statistic))
        else:
            source = "teacher: frozen initial model"
        form = ("sharpened anchor last loop, no reference loop" if self.sharpen_only
                else "LoopCD of the anchor")
        if not self.reward_baseline:
            form = "raw loop gap w * (last - ref_loop) as the token reward, no baseline log Z"
        if self.boost_cap is not None:
            form += f", no token above {self.boost_cap:g}x the anchor's last loop"
        student = ("" if self.student_loop is None
                   else f" student_loop={self.student_loop} (rollouts and student: loop "
                        f"{self.student_loop})")
        topk = "" if self.topk is None else f" topk={self.topk}"
        return (f"omega={self.omega} ref_loop={self.ref_loop} estimator={self.estimator}{topk} "
                f"divergence={self.divergence} rl_coef={self.rl_coef} kd_coef={self.kd_coef} "
                f"teacher={self.teacher} ({source}; {form}){student}")


def opd_full_loss(kd: torch.Tensor, response_mask: torch.Tensor, loss_agg_mode: str = "token-mean",
                  row_div: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, object]]:
    """``agg[KL]`` of the per-position full-vocabulary divergence ``kd`` ``[B, L]`` (with grad)."""
    loss = plc.agg_term(kd, response_mask, loss_agg_mode, row_div)
    value = loss.detach().item()
    return loss, {"loss_term/kd": value, "loss_term/pg": 0.0}


@torch.no_grad()
def opd_full_stats(kd: torch.Tensor, kl_other: torch.Tensor, teacher_entropy: torch.Tensor,
                   top1_agree: torch.Tensor, settings: "OPDSettings",
                   response_mask: torch.Tensor,
                   topk_stats: Optional[Mapping[str, torch.Tensor]] = None) -> Dict[str, float]:
    """Token means over the response of both KL directions, the teacher's entropy and the
    student / teacher top-1 agreement (``full`` and ``topk`` estimators). With ``topk`` the two
    KL directions are those of the renormalised top-k distributions, and ``topk_stats``
    (``rltt_per_loop.OPD_TOPK_STATS``) adds ``opd/full_reverse_kl`` and the student's and teacher's
    mass on the teacher's top-k set."""
    mask = response_mask.float()
    denom = mask.sum().clamp_min(1.0)

    def mean(x):
        return float((x.float() * mask).sum() / denom)

    reverse, forward = ((kd, kl_other) if settings.divergence == "reverse" else (kl_other, kd))
    return {
        "opd/reverse_kl": mean(reverse),
        "opd/forward_kl": mean(forward),
        "opd/teacher_entropy": mean(teacher_entropy),
        "opd/top1_agree": mean(top1_agree),
        **{f"opd/{name}": mean(value) for name, value in (topk_stats or {}).items()},
    }


def raw_gap_targets(per_loop_log_probs: torch.Tensor, settings: "OPDSettings") -> torch.Tensor:
    """``teacher_log_probs`` of ``reward_baseline: false`` from the sampled tokens' per-loop
    log-probs ``[..., T]``: log P^(T) + w (log P^(T) - log P^(r)), unnormalised, so that
    ``opd_advantages`` is the raw gap times w (no gradient)."""
    ell = per_loop_log_probs.detach().float()
    return ell[..., -1] + settings.omega * (ell[..., -1] - ell[..., settings.ref_loop - 1])


def opd_advantages(teacher_log_prob: torch.Tensor, old_log_prob: torch.Tensor) -> torch.Tensor:
    """Per-token advantage ``log pi_T(y) - log P^(4)_old(y)`` (no gradient)."""
    return (teacher_log_prob.detach().float() - old_log_prob.detach().float())


def opd_policy_loss(log_prob: torch.Tensor, old_log_prob: torch.Tensor,
                    teacher_log_prob: torch.Tensor, response_mask: torch.Tensor,
                    clip_ratio: float, loss_agg_mode: str = "token-mean",
                    clip_ratio_low: Optional[float] = None,
                    clip_ratio_high: Optional[float] = None, clip_ratio_c: float = 3.0,
                    row_div: Optional[torch.Tensor] = None
                    ) -> Tuple[torch.Tensor, Dict[str, object]]:
    """``-agg[PPO(A)]`` on the last loop's ``[B, L]`` log-probs with the token-level advantage
    ``A = log pi_T - log P^(4)_old`` (``plc.grpo_policy_loss`` with a per-token advantage)."""
    if teacher_log_prob.shape != log_prob.shape:
        raise ValueError(f"teacher log-probs {tuple(teacher_log_prob.shape)} do not match the "
                         f"student's {tuple(log_prob.shape)}")
    adv = opd_advantages(teacher_log_prob, old_log_prob).to(log_prob.dtype)
    return plc.grpo_policy_loss(log_prob, old_log_prob, adv, response_mask, clip_ratio,
                                loss_agg_mode=loss_agg_mode, clip_ratio_low=clip_ratio_low,
                                clip_ratio_high=clip_ratio_high, clip_ratio_c=clip_ratio_c,
                                row_div=row_div)


def opd_k2_loss(log_prob: torch.Tensor, teacher_log_prob: torch.Tensor,
                response_mask: torch.Tensor, loss_agg_mode: str = "token-mean",
                row_div: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Dict[str, object]]:
    """KDRL's k2 term ``agg[(log pi_T(y) - log P^(4)(y))^2 / 2]`` on the sampled tokens of the last
    loop's ``[B, L]`` log-probs (gradient through the student only: ``-R grad log P^(4)``)."""
    if teacher_log_prob.shape != log_prob.shape:
        raise ValueError(f"teacher log-probs {tuple(teacher_log_prob.shape)} do not match the "
                         f"student's {tuple(log_prob.shape)}")
    log_ratio = teacher_log_prob.detach().to(log_prob.dtype) - log_prob
    loss = plc.agg_term(0.5 * log_ratio.square(), response_mask, loss_agg_mode, row_div)
    return loss, {"loss_term/kd": loss.detach().item(), "loss_term/pg": 0.0}


def opd_loss(settings: "OPDSettings", log_prob: torch.Tensor, old_log_prob: torch.Tensor,
             response_mask: torch.Tensor, clip_ratio: float, *,
             advantages: Optional[torch.Tensor] = None,
             teacher_log_prob: Optional[torch.Tensor] = None, kd: Optional[torch.Tensor] = None,
             loss_agg_mode: str = "token-mean", clip_ratio_low: Optional[float] = None,
             clip_ratio_high: Optional[float] = None, clip_ratio_c: float = 3.0,
             row_div: Optional[torch.Tensor] = None
             ) -> Tuple[torch.Tensor, Dict[str, object]]:
    """``rl_coef * GRPO(advantages) + kd_coef * D`` on the last loop.

    ``D`` is the estimator's divergence term: ``opd_policy_loss`` (``sampled``, needs
    ``teacher_log_prob``), ``opd_full_loss`` (``full`` / ``topk``, needs the student forward's
    ``kd``) or
    ``opd_k2_loss`` (``k2``, needs ``teacher_log_prob``). With ``rl_coef = 0, kd_coef = 1`` the
    loss and metrics are exactly those of the estimator alone (the original OPD). Otherwise the
    metrics report ``loss_term/pg`` (the weighted GRPO term) and ``loss_term/kd`` (the weighted
    divergence) and keep verl's clip statistics for the GRPO term only.
    """
    clip = dict(clip_ratio_low=clip_ratio_low, clip_ratio_high=clip_ratio_high,
                clip_ratio_c=clip_ratio_c)
    if settings.sampled_teacher and teacher_log_prob is None:
        raise ValueError(f"OPD estimator={settings.estimator} needs teacher_log_probs from the "
                         "frozen teacher engine")
    if settings.full_vocab:
        if kd is None:
            raise ValueError(f"OPD estimator={settings.estimator} needs opd_kd from the "
                             "student's forward")
        kd_loss, kd_metrics = opd_full_loss(kd, response_mask, loss_agg_mode, row_div)
    elif settings.estimator == "k2":
        kd_loss, kd_metrics = opd_k2_loss(log_prob, teacher_log_prob, response_mask,
                                          loss_agg_mode, row_div)
    else:
        kd_loss, kd_metrics = opd_policy_loss(log_prob, old_log_prob, teacher_log_prob,
                                              response_mask, clip_ratio, loss_agg_mode,
                                              row_div=row_div, **clip)
    if settings.pure_distillation:
        return kd_loss, kd_metrics
    metrics: Dict[str, object] = {}
    loss = settings.kd_coef * kd_loss
    if settings.rl_coef > 0:
        if advantages is None:
            raise ValueError("opd.rl_coef > 0 needs the batch's outcome advantages")
        pg_loss, pg_metrics = plc.grpo_policy_loss(log_prob, old_log_prob, advantages,
                                                   response_mask, clip_ratio,
                                                   loss_agg_mode=loss_agg_mode, row_div=row_div,
                                                   **clip)
        metrics.update({k: v for k, v in pg_metrics.items() if not k.startswith("loss_term/")})
        loss = settings.rl_coef * pg_loss + loss
        metrics["loss_term/pg"] = settings.rl_coef * pg_loss.detach().item()
    else:
        metrics["loss_term/pg"] = 0.0
    metrics["loss_term/kd"] = settings.kd_coef * kd_loss.detach().item()
    return loss, metrics


@torch.no_grad()
def raw_gap_stats(teacher_log_prob: torch.Tensor, old_log_prob: torch.Tensor,
                  response_mask: torch.Tensor, omega: float) -> Dict[str, float]:
    """Token statistics of LogDiff = log P^(T) - log P^(r) for ``reward_baseline: false``. The
    target is unnormalised there, so the KL estimates of ``opd_stats`` do not apply."""
    mask = response_mask.float()
    denom = mask.sum().clamp_min(1.0)
    gap = opd_advantages(teacher_log_prob, old_log_prob) / omega

    def mean(x):
        return float((x * mask).sum() / denom)

    average = mean(gap)
    return {
        "opd/student_log_prob": mean(old_log_prob.float()),
        "opd/logdiff_mean": average,  # estimates KL(P^(T) || P^(r))
        "opd/logdiff_std": mean((gap - average).square()) ** 0.5,
        "opd/logdiff_positive_frac": mean((gap > 0).float()),
    }


@torch.no_grad()
def opd_stats(teacher_log_prob: torch.Tensor, old_log_prob: torch.Tensor,
              response_mask: torch.Tensor,
              teacher_entropy: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """Token means over the response of the sampled tokens' teacher and student log-probs and two
    estimates of KL(P^(4) || pi_T): k1 = log p - log t (unbiased, can be negative) and
    k3 = t/p - 1 - log(t/p) (non-negative). ``teacher_entropy`` (the teacher engine's
    full-vocabulary entropy of pi_T at each position, ``sampled`` / ``k2``) adds
    ``opd/teacher_entropy``, the same statistic as the ``full`` / ``topk`` estimators log."""
    mask = response_mask.float()
    denom = mask.sum().clamp_min(1.0)
    t, s = teacher_log_prob.float(), old_log_prob.float()
    log_ratio = t - s

    def mean(x):
        return float((x * mask).sum() / denom)

    stats = {
        "opd/teacher_log_prob": mean(t),
        "opd/student_log_prob": mean(s),
        "opd/reverse_kl_k1": mean(-log_ratio),
        "opd/reverse_kl_k3": mean(torch.exp(log_ratio.clamp(max=50.0)) - 1.0 - log_ratio),
        "opd/teacher_prefers_frac": mean((log_ratio > 0).float()),
    }
    if teacher_entropy is not None:
        if teacher_entropy.shape != teacher_log_prob.shape:
            raise ValueError(f"teacher entropy {tuple(teacher_entropy.shape)} does not match the "
                             f"teacher log-probs {tuple(teacher_log_prob.shape)}")
        stats["opd/teacher_entropy"] = mean(teacher_entropy.float())
    return stats
