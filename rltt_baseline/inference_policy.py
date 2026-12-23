"""Per-engine, per-group diagnostics on sampled positions only."""
from rltt_baseline.entropy_control import (
    ALPHA_MAX,
    ALPHA_MIN,
    ENTROPY_TOL,
    ERROR_EDGES,
    extrapolate,
    match_entropy,
)


def entropy(logprob):
    return -(logprob.exp() * logprob).sum(-1)


def gpu_match(p, q):
    import torch

    from rltt_baseline.entropy_triton import solve_alpha
    target = entropy(q)
    alpha = solve_alpha(p, target)
    u = torch.log_softmax(p * alpha[:, None], dim=-1)
    return u, alpha, (entropy(u) - target).abs()


def validate_solver():
    """Before the first measured run, compare GPU residuals with the torch reference."""
    import torch

    x = torch.linspace(-8, 8, 49152, device="cuda")
    p = torch.log_softmax(torch.stack([x, x, x * 0, -x.square(), 10 * x, x.sin()]), -1)
    q = torch.log_softmax(p * x.new_tensor([.5, 2., 1., 1.5, .2, 5.])[:, None], -1)
    _, _, error = gpu_match(p, q)
    _, _, ref = match_entropy(p.double(), q.double())
    if not torch.isfinite(error).all() or (error > ref + ENTROPY_TOL).any():
        raise RuntimeError(f"GPU entropy solver failed self-test: {error.tolist()}")


class Policy:
    def __init__(self, w, match, solver):
        self.w, self.match, self.solver = w, match, solver
        self.totals = None
        self.count = 0

    def __call__(self, z4, z1):
        import torch

        p = torch.log_softmax(z4.float(), -1)
        delta = p - torch.log_softmax(z1.float(), -1)
        q = torch.log_softmax(p + self.w * delta, -1) if self.w else p
        result = q
        if self.match:
            solve = gpu_match if self.solver == "triton" else match_entropy
            result, alpha, err = solve(p, q)
        # Keep reductions on device; one transfer at the end of the group.
        prob = result.exp()
        top = p.topk(32, dim=-1).indices
        metrics = {
            "entropy": -(prob * result).sum(-1),
            "kl_p4_policy": (p.exp() * (p - result)).sum(-1),
            "expected_delta_on_policy": (prob * delta).sum(-1),
            "top1_flip": result.argmax(-1) != top[:, 0],
            "outside_p4_top32": 1 - prob.gather(-1, top).sum(-1),
        }
        if self.match:
            metrics.update(entropy_error=err, over_tolerance=err > ENTROPY_TOL,
                           boundary=(alpha <= ALPHA_MIN * 1.00001) |
                                    (alpha >= ALPHA_MAX * .99999),
                           sharpened=alpha > 1, softened=alpha < 1)
        if self.totals is None:
            self.names = list(metrics)
            self.totals = p.new_zeros(len(metrics), dtype=torch.float64)
            self.edges = p.new_tensor(ERROR_EDGES)
            self.hist = p.new_zeros(len(ERROR_EDGES) + 1, dtype=torch.float64)
            self.max_error = p.new_zeros(())
        self.totals.add_(torch.stack([v.float() for v in metrics.values()]).sum(1))
        if self.match:
            bins = torch.bucketize(err.float(), self.edges)
            self.hist.index_add_(0, bins, torch.ones_like(bins, dtype=torch.float64))
            self.max_error = torch.maximum(self.max_error, err.float().max())
        self.count += p.shape[0]
        return result

    def export(self):
        if not self.count:
            raise RuntimeError("No logits processed by inference policy")
        out = dict(positions=self.count, sums=dict(zip(self.names, self.totals.tolist())))
        if self.match:
            out.update(error_hist=self.hist.tolist(), max_error=self.max_error.item())
        return out


class PrefixCheck:
    """Solver check on fixed baseline prefixes: every matched w on the same states.

    Residuals are re-evaluated in float64 at the returned alpha, next to a float64 reference
    solve. It samples from P4 and never looks at correctness.
    """

    def __init__(self, ws, solver):
        self.ws, self.solver = ws, solver
        self.rows = {w: [] for w in ws}

    def __call__(self, z4, z1):
        import torch

        p = torch.log_softmax(z4.float(), -1)
        b = torch.log_softmax(z1.float(), -1)
        p64, b64 = torch.log_softmax(z4.double(), -1), torch.log_softmax(z1.double(), -1)
        solve = gpu_match if self.solver == "triton" else match_entropy
        for w in self.ws:
            _, alpha, _ = solve(p, extrapolate(p, b, w))
            q = extrapolate(p64, b64, w)
            u = torch.log_softmax(alpha.double()[:, None] * p64, -1)
            _, _, ref_error = match_entropy(p64, q)
            columns = (
                (entropy(u) - entropy(q)).abs(), ref_error, alpha.double(),
                entropy(q) - entropy(p64),
                (p64.exp() * (p64 - q)).sum(-1), (p64.exp() * (p64 - u)).sum(-1),
                (q.argmax(-1) != p64.argmax(-1)).double(),
            )
            self.rows[w] += torch.stack(columns, 1).tolist()
        return p

    def export(self):
        return self.rows


CHECK_COLUMNS = ("error", "ref_error", "alpha", "entropy_change", "kl_p4_logdiff",
                 "kl_p4_matched", "top1_flip")


def summarize_check(parts):
    """Merge the ranks' PrefixCheck rows. A solver failure is a prefix that the float64 reference
    matches and the production solver does not; unreachable targets only count as over tolerance."""
    import numpy as np

    result = {}
    for w in parts[0]:
        x = np.asarray([row for part in parts for row in part[w]])
        col = dict(zip(CHECK_COLUMNS, x.T))
        failed = (col["error"] > 2 * ENTROPY_TOL) & (col["ref_error"] <= ENTROPY_TOL)
        result[str(w)] = dict(
            prefixes=len(x), solver_failures=float(failed.mean()),
            over_tolerance=float((col["error"] > ENTROPY_TOL).mean()),
            ref_over_tolerance=float((col["ref_error"] > ENTROPY_TOL).mean()),
            error_p50_p90_p99_max=np.percentile(col["error"], [50, 90, 99, 100]).tolist(),
            boundary=float(((col["alpha"] <= ALPHA_MIN * 1.00001)
                            | (col["alpha"] >= ALPHA_MAX * .99999)).mean()),
            sharpened=float((col["alpha"] > 1).mean()),
            softened=float((col["alpha"] < 1).mean()),
            **{k: float(col[k].mean()) for k in CHECK_COLUMNS[3:]})
    return result


def install(model, control):
    if not hasattr(model, "model") or not hasattr(model.model, "loop_cd"):
        raise RuntimeError("Expected the LoopCD model, not the stock Ouro model")
    model.inference_control = control
    return True


def collect(model):
    result = model.inference_control.export()
    model.inference_control = None
    return result
