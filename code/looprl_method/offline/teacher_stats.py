"""Per-position teacher statistics on full-vocabulary log-probs (pure torch, no model).

Inputs are log-probabilities over the vocabulary at the same positions, shape (N, V), float32
or float64: ``l4b``, ``l1b`` from the initial (base) model's loops 4 and 1, ``l4t``, ``l1t`` from
a checkpoint theta. The student is p = exp(l4t) (on-policy: the rollout policy is the student).

Definitions (w = OPD strength, beta = OPD weight, omega0 = w / (1 - w)):
- frozen teacher       q_w      = softmax((1 + w) l4b - w l1b)          (the run tpw90n1q)
- matched static       q_omega0 = softmax((1 + omega0) l4b - omega0 l1b)
- D4 teacher           pi_D4    = softmax(l4b + w (l4t - l1t))   (fixed centre, live contrast)
- rank teacher         q_rank(v) = u_{k(v)}: u = q_w sorted descending, k(v) = rank of v under
                       z_t = (1 + w) l4t - w l1t (ties by token id)
- f_b = l4b - l1b, delta = l1t - l1b, g = l4t - l4b.

Check A (m3-redesign decision #5): with one on-policy update per step,
    grad_z KL(p || sg pi_D4) = (1 - w) grad_z KL(p || q_omega0) + w p * (delta - E_p delta),
so beta * D4 = frozen teacher with (omega0, beta (1 - w)) plus the loop-1 drift term
d1 = beta w p * (delta - E_p delta). ``a_stats`` returns the pieces to tell how large d1 is.
Check R: ``rank_stats`` returns how much probability mass the rank teacher moves.

Every function returns per-position tensors (N,) so the caller can pool and bootstrap.
"""

from typing import Dict, Optional

import torch


def _expect(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (p * x).sum(-1)


def _centered(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return x - _expect(p, x).unsqueeze(-1)


def entropy(log_p: torch.Tensor) -> torch.Tensor:
    p = log_p.exp()
    return -(p * log_p).sum(-1)


def kl(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per position."""
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def teacher(l4: torch.Tensor, l1: torch.Tensor, omega: float) -> torch.Tensor:
    """log softmax((1 + omega) l4 - omega l1)."""
    return torch.log_softmax((1.0 + omega) * l4 - omega * l1, dim=-1)


def kl_logit_grad(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """grad of KL(p || sg q) in the student's logits: p * (a - E_p a), a = log p - log q."""
    p = log_p.exp()
    return p * _centered(p, log_p - log_q)


def a_stats(l4b: torch.Tensor, l1b: torch.Tensor, l4t: torch.Tensor, l1t: torch.Tensor,
            w: float = 0.5, beta: float = 0.05) -> Dict[str, torch.Tensor]:
    """Check A: how much the live loop-1 reference adds to a re-parameterised frozen teacher."""
    if not 0 < w < 1:
        raise ValueError(f"w must be in (0, 1), got {w}")
    p = l4t.exp()
    omega0 = w / (1.0 - w)
    f_b = l4b - l1b
    delta = l1t - l1b
    g = l4t - l4b
    cd, cf, cg = _centered(p, delta), _centered(p, f_b), _centered(p, g)
    q_w = teacher(l4b, l1b, w)
    q_om = teacher(l4b, l1b, omega0)
    log_d4 = torch.log_softmax(l4b + w * (l4t - l1t), dim=-1)
    d1 = beta * w * p * cd                                  # loop-1 drift term
    d0 = beta * (1.0 - w) * kl_logit_grad(l4t, q_om)        # matched static teacher
    d_frozen = beta * kl_logit_grad(l4t, q_w)               # the frozen run's teacher
    return {
        "student_entropy": entropy(l4t),
        "var_fb": _expect(p, cf * cf),
        "var_delta": _expect(p, cd * cd),
        "cov_delta_g": _expect(p, cd * cg),
        "var_g": _expect(p, cg * cg),
        "d1_sq": (d1 * d1).sum(-1),
        "d0_sq": (d0 * d0).sum(-1),
        "d1_dot_d0": (d1 * d0).sum(-1),
        "dfrozen_sq": (d_frozen * d_frozen).sum(-1),
        "kl_frozen": kl(l4t, q_w),
        "kl_matched_static": kl(l4t, q_om),
        "kl_d4": kl(l4t, log_d4),
        "teacher0_entropy": entropy(q_w),
        "teacher_omega0_entropy": entropy(q_om),
        "d4_entropy": entropy(log_d4),
    }


def rank_teacher(log_q0: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Probabilities of the rank teacher: q0's sorted probabilities assigned by z's ranking.

    Ties in ``z`` are broken by token id (stable sort), so the result is deterministic.
    """
    u = torch.sort(log_q0.exp(), dim=-1, descending=True).values
    order = torch.sort(z, dim=-1, descending=True, stable=True).indices
    out = torch.empty_like(u)
    out.scatter_(-1, order, u)
    return out


def rank_stats(l4b: torch.Tensor, l1b: torch.Tensor, l4t: torch.Tensor, l1t: torch.Tensor,
               w: float = 0.5, eos_id: Optional[int] = None,
               mass_floor: float = 1e-3) -> Dict[str, torch.Tensor]:
    """Check R: probability mass the rank teacher moves relative to the initial teacher q_w."""
    log_q0 = teacher(l4b, l1b, w)
    z_t = (1.0 + w) * l4t - w * l1t
    q0 = log_q0.exp()
    q_r = rank_teacher(log_q0, z_t)
    diff = (q_r - q0).abs()
    heavy = (q0 >= mass_floor) | (q_r >= mass_floor)
    out = {
        "tv_rank": 0.5 * diff.sum(-1),
        "tv_rank_heavy": 0.5 * (diff * heavy).sum(-1),
        "top1_swap": (z_t.argmax(-1) != log_q0.argmax(-1)).float(),
        # the same reordering but measured with the current LoopCD itself, for scale
        "tv_raw": 0.5 * (torch.softmax(z_t, -1) - q0).abs().sum(-1),
    }
    if eos_id is not None:
        out["eos_shift"] = q_r[..., eos_id] - q0[..., eos_id]
        out["eos_abs_shift"] = out["eos_shift"].abs()
    return out


def pool(stats: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Token sums of every per-position statistic (float64), plus the count."""
    out = {name: float(value.double().sum()) for name, value in stats.items()}
    out["positions"] = float(next(iter(stats.values())).numel()) if stats else 0.0
    return out


def summarize(sums: Dict[str, float]) -> Dict[str, float]:
    """Pooled ratios from token sums (``pool`` output added over chunks)."""
    n = max(sums.get("positions", 0.0), 1.0)
    out = {f"mean_{k}": v / n for k, v in sums.items() if k != "positions"}
    out["positions"] = sums.get("positions", 0.0)

    def ratio(a, b):
        return sums[a] / sums[b] if sums.get(b) else float("nan")

    if "var_delta" in sums:
        out["ratio_var_delta_to_var_fb"] = ratio("var_delta", "var_fb")
        out["slope_delta_on_g"] = ratio("cov_delta_g", "var_g")
        out["grad_ratio_drift_to_static"] = (ratio("d1_sq", "d0_sq") ** 0.5
                                             if sums.get("d0_sq") else float("nan"))
        denom = (sums["d1_sq"] * sums["d0_sq"]) ** 0.5
        out["grad_cosine_drift_static"] = sums["d1_dot_d0"] / denom if denom else float("nan")
    return out
