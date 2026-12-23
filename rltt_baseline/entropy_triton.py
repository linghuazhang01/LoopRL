"""Fused GPU inverse temperature solver for the inference-only sweep."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _solve_alpha_kernel(
    logp_ptr, target_ptr, out_ptr,
    row_stride, V, max_evals,          # 运行时参数，避免循环被展开
    a_min, a_max, t_min, t_max, tol,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = logp_ptr + row.to(tl.int64) * row_stride
    target = tl.load(target_ptr + row)
    offs = tl.arange(0, BLOCK)

    # 行最大值：平移后 x <= 0 且 Z >= 1
    vmax = tl.full((BLOCK,), -1e30, dtype=tl.float32)
    for start in range(0, V, BLOCK):
        idx = start + offs
        v = tl.load(base + idx, mask=idx < V, other=-1e30)
        vmax = tl.maximum(vmax, v)
    m = tl.max(vmax, axis=0)

    # t = log(alpha)；H 随 t 单调不增
    t = 0.0
    alpha = 1.0
    lo = t_min
    hi = t_max
    lo_seen = 0
    hi_seen = 0
    best_alpha = 1.0
    best_err = 1e30
    prev_err = 1e30
    cur_tol = tol
    it = 0
    done = 0

    while (it < max_evals) & (done == 0):
        # 逐 lane 累加，每次评估只在末尾做 3 次 reduce
        s0 = tl.zeros((BLOCK,), dtype=tl.float32)
        s1 = tl.zeros((BLOCK,), dtype=tl.float32)
        s2 = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, V, BLOCK):
            idx = start + offs
            v = tl.load(base + idx, mask=idx < V, other=-1e30)
            # alpha >= 1e-3 时截断处权重 <= exp(-100)，同时防止 x*x 溢出
            x = tl.maximum(v - m, -1e5)
            w = tl.exp(alpha * x)
            wx = w * x
            s0 += w
            s1 += wx
            s2 += wx * x

        z = tl.sum(s0, axis=0)
        mean = tl.sum(s1, axis=0) / z
        var = tl.maximum(tl.sum(s2, axis=0) / z - mean * mean, 0.0)

        # log(z) >= 0 且 -alpha*mean >= 0，两项相加无相消
        f = tl.log(z) - alpha * mean - target
        err = tl.abs(f)

        # 余量防止舍入噪声在平坦情形下取代 alpha=1
        better = err < best_err - 1e-6
        best_alpha = tl.where(better, alpha, best_alpha)
        best_err = tl.where(better, err, best_err)

        # f > 0：熵偏高，需要增大 alpha
        high = f > 0.0
        unreachable = (high & (t >= t_max)) | ((f < 0.0) & (t <= t_min))
        done = tl.where((err <= cur_tol) | unreachable, 1, 0)

        lo = tl.where(high, t, lo)
        hi = tl.where(high, hi, t)
        lo_seen = tl.where(high, 1, lo_seen)
        hi_seen = tl.where(high, hi_seen, 1)

        # dH/dt = -alpha^2 * Var
        slope = tl.maximum(alpha * alpha * var, 1e-12)
        newton = t + f / slope
        mid = 0.5 * (lo + hi)

        # 首次越界时直接测端点，之后越界则二分
        up = tl.where(hi_seen == 0, hi, mid)
        down = tl.where(lo_seen == 0, lo, mid)
        nxt = tl.where(newton >= hi, up, newton)
        nxt = tl.where(newton <= lo, down, nxt)
        # 误差未减半则二分
        nxt = tl.where(err > 0.5 * prev_err, mid, nxt)

        prev_err = err
        t = nxt
        alpha = tl.minimum(tl.maximum(tl.exp(t), a_min), a_max)
        cur_tol = 0.5 * tol            # 后续评估收紧，给 fp32 复核留余量
        it += 1

    tl.store(out_ptr + row, best_alpha)


@torch.no_grad()
def solve_alpha(
    log_p: torch.Tensor,
    target_entropy: torch.Tensor,
    alpha_min: float = 1e-3,
    alpha_max: float = 64.0,
    tol: float = 1e-4,
    max_evals: int = 24,
) -> torch.Tensor:
    """log_p: [B, V] fp32 CUDA；target_entropy: [B]，单位 nat。返回 [B] fp32。"""
    assert log_p.is_cuda and log_p.ndim == 2 and log_p.dtype == torch.float32
    B, V = log_p.shape
    assert target_entropy.shape == (B,) and target_entropy.device == log_p.device
    assert 1e-3 <= alpha_min <= 1.0 <= alpha_max

    out = torch.empty(B, device=log_p.device, dtype=torch.float32)
    if B == 0:
        return out
    if log_p.stride(1) != 1:
        log_p = log_p.contiguous()
    target = target_entropy.to(torch.float32).contiguous()

    _solve_alpha_kernel[(B,)](
        log_p, target, out,
        log_p.stride(0), V, max_evals,
        float(alpha_min), float(alpha_max),
        math.log(alpha_min), math.log(alpha_max), float(tol),
        BLOCK=4096,
        num_warps=16,
    )
    return out
