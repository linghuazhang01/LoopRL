"""LoopRL 推理实验核心：外推 (logdiff) 与熵匹配温度对照。

记号：p = P4（末轮 loop），p1 = P1（首轮 loop）
  logdiff : q = softmax(log p + w * (log p - log p1))
  entmatch: u = softmax(alpha * log p)，逐前缀取 alpha 使 H(u) = H(q)
u 只改变温度、不改变 token 排序，用于区分外推收益来自“方向”还是“熵变化”。

本模块不负责 vLLM 接入与磁盘读写。torch 延迟导入，无 torch 环境也可 dry run。
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    import torch

DATASETS = ("aime24", "aime25", "hmmt_feb25", "hmmt_nov25")
NUM_QUESTIONS = 30
NUM_SAMPLES = 16

# (唯一目录名, w, 是否熵匹配)，元组顺序即实验优先级；m/p 表示 w 的负/正号。
MODES: tuple[tuple[str, float, bool], ...] = (
    ("base_w0", 0.0, False),
    ("logdiff_wp0.25", 0.25, False),
    ("logdiff_wp0.50", 0.5, False),
    ("entmatch_wp0.25", 0.25, True),
    ("entmatch_wp0.50", 0.5, True),
    ("logdiff_wm0.25", -0.25, False),
    ("logdiff_wp1.00", 1.0, False),
    ("entmatch_wm0.25", -0.25, True),
    ("entmatch_wp1.00", 1.0, True),
    ("logdiff_wm0.10", -0.1, False),
    ("logdiff_wp0.10", 0.1, False),
    ("logdiff_wp0.75", 0.75, False),
)

# 设计稿的三个批次；2、3 也带上共享基线（已完成时直接跳过），差值和前缀检查都要用它。
BATCHES = {"all": MODES, "1": MODES[:5], "2": MODES[:1] + MODES[5:9], "3": MODES[:1] + MODES[9:]}

ALPHA_MIN, ALPHA_MAX = 1e-3, 64.0
ENTROPY_TOL = 1e-4  # nat
MAX_EVALS = 24      # 熵求值总次数，含 alpha=1 与区间端点
# 熵误差直方图的边界（每十倍 20 格，1e-8 到 10 nat）；各卡直方图可以直接相加
ERROR_EDGES = tuple(10.0 ** (i / 20 - 8) for i in range(181))


def histogram_quantile(counts, q: float) -> float:
    """误差分位数的上界：累计占比首次达到 q 的那一格的右边界（相对误差至多 12%）。"""
    total, seen = sum(counts), 0
    if not total:
        raise ValueError("empty histogram")
    for i, count in enumerate(counts):
        seen += count
        if seen >= q * total:
            return ERROR_EDGES[i] if i < len(ERROR_EDGES) else math.inf
    return math.inf


def jobs() -> Iterator[tuple[str, str, float, bool]]:
    """按 (dataset, name, w, match) 产出任务。

    每套题跑完全部模式再切换数据集。
    """
    for dataset in DATASETS:
        for name, w, match in MODES:
            yield dataset, name, w, match


def shard(rank: int, world_size: int = 8) -> list[tuple[int, int]]:
    """返回本卡的全局 (question, sample) 列表。

    按 question 优先展平后连续切分：8 卡各 60 条，每卡至多涉及 5 题，
    同题样本相邻，便于 prefix cache 共享 prompt。
    """
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"invalid rank={rank}, world_size={world_size}")
    total = NUM_QUESTIONS * NUM_SAMPLES
    start = rank * total // world_size
    stop = (rank + 1) * total // world_size
    return [divmod(i, NUM_SAMPLES) for i in range(start, stop)]


def extrapolate(
    log_p: torch.Tensor, log_p1: torch.Tensor, w: float
) -> torch.Tensor:
    """log q = log_softmax(log p + w * (log p - log p1))。"""
    import torch

    return torch.log_softmax(log_p + w * (log_p - log_p1), dim=-1)


def match_entropy(
    log_p: torch.Tensor, log_q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """逐前缀求 alpha > 0，使 H(softmax(alpha * log p)) = H(q)。

    输入：[..., vocab] 的全词表归一 log-probs，不含 -inf。
    返回：(log_u, alpha, abs_error)，后两者 shape 为 [...]。

    令 t = log(alpha)，则 dH/dt = -alpha^2 * Var_u(log p) <= 0，H 对 t 单调，
    可用带区间保护的 Newton；越界或收敛过慢时改用对数区间二分。
    迭代次数固定，无数据相关的 Python 分支，因此不触发 host sync。

    目标熵不可达或 p 平坦时，返回已求值点中误差最小的温度分布，并在
    abs_error 中如实记录误差；任何情况下都不会返回 q。
    """
    import torch

    if log_p.shape != log_q.shape:
        raise ValueError(f"shape mismatch: {log_p.shape} vs {log_q.shape}")

    with torch.no_grad():
        # 半精度不足以达到 1e-4 nat；float32/float64 保持原精度。
        if log_p.dtype not in (torch.float32, torch.float64):
            log_p = log_p.float()
        log_q = log_q.to(log_p.dtype)
        tiny = torch.finfo(log_p.dtype).tiny

        def entropy(log_prob: torch.Tensor) -> torch.Tensor:
            return -(log_prob.exp() * log_prob).sum(-1)

        target = entropy(log_q)

        def evaluate(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """返回残差 f = H(u) - H(q) 与 -dH/dt。"""
            a = t.exp()
            log_u = torch.log_softmax(a.unsqueeze(-1) * log_p, dim=-1)
            u = log_u.exp()
            f = -(u * log_u).sum(-1) - target
            mean = (u * log_p).sum(-1, keepdim=True)
            var = (u * (log_p - mean).square()).sum(-1)
            return f, a.square() * var

        # 求值 1：alpha = 1。若已满足容差，后续不再改动该前缀。
        t = torch.zeros_like(target)
        f, slope = evaluate(t)
        best_t, best_err = t, f.abs()

        def keep_best(
            t_new: torch.Tensor, f_new: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            err = f_new.abs()
            better = (best_err > ENTROPY_TOL) & (err < best_err)
            return (
                torch.where(better, t_new, best_t),
                torch.where(better, err, best_err),
            )

        # f > 0 表示熵偏高，需增大 alpha；否则减小。区间一侧固定为 alpha=1。
        need_larger = f > 0
        t_min = torch.full_like(t, math.log(ALPHA_MIN))
        t_max = torch.full_like(t, math.log(ALPHA_MAX))
        lo = torch.where(need_larger, t, t_min)
        hi = torch.where(need_larger, t_max, t)

        # 求值 2：所需方向的端点。目标不可达时，它就是区间内的最近解。
        t_end = torch.where(need_larger, t_max, t_min)
        f_end, _ = evaluate(t_end)
        best_t, best_err = keep_best(t_end, f_end)

        # 其余求值：从 alpha=1 出发的保护 Newton。
        prev_abs = torch.full_like(f, float("inf"))
        for _ in range(MAX_EVALS - 2):
            newton = t + f / slope.clamp_min(tiny)
            # 必须严格位于区间内，且上一步残差至少减半；NaN/inf 比较为 False。
            use_newton = (
                (newton > lo) & (newton < hi) & (f.abs() <= 0.5 * prev_abs)
            )
            prev_abs = f.abs()
            t = torch.where(use_newton, newton, 0.5 * (lo + hi))

            f, slope = evaluate(t)
            best_t, best_err = keep_best(t, f)
            lo = torch.where(f > 0, t, lo)
            hi = torch.where(f > 0, hi, t)

        alpha = best_t.exp()
        log_u = torch.log_softmax(alpha.unsqueeze(-1) * log_p, dim=-1)
        # 用最终返回的分布重新计算误差，保证记录值与采样分布一致。
        abs_error = (entropy(log_u) - target).abs()
        return log_u, alpha, abs_error


def mode_log_probs(
    log_p: torch.Tensor, log_p1: torch.Tensor, w: float, match: bool
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """返回某个 mode 的采样 log-probs；alpha/误差仅在熵匹配时非 None。"""
    if w == 0.0:
        return log_p, None, None  # base：原样使用 P4
    log_q = extrapolate(log_p, log_p1, w)
    if not match:
        return log_q, None, None
    return match_entropy(log_p, log_q)


def _dry_run() -> None:
    """不依赖 torch：检查目录名与切分，并打印实验顺序。"""
    names = [name for name, _, _ in MODES]
    if len(set(names)) != len(names):
        raise RuntimeError("duplicate mode names")

    shards = [shard(rank) for rank in range(8)]
    expected = [(q, s) for q in range(NUM_QUESTIONS) for s in range(NUM_SAMPLES)]
    if [item for part in shards for item in part] != expected:
        raise RuntimeError("shards do not cover every (question, sample) once")

    for rank, part in enumerate(shards):
        questions = sorted({q for q, _ in part})
        print(f"rank {rank}: {len(part)} samples, questions {questions}")
    for i, (dataset, name, w, match) in enumerate(jobs()):
        print(f"{i:02d} {dataset}/{name} w={w:+.2f} match={match}")


if __name__ == "__main__":
    _dry_run()
