"""Paired per-problem comparison of two evaluation outputs (check 1, and later K2-style reads).

Reads ``samples.jsonl`` of ``looprl_method.offline.sample`` or ``rltt_baseline.eval_loopcd``
(rows with ``problem_index``, ``correct``, ``finish_reason``, ``response_tokens``) for a
reference run A and a candidate B on the same problems, and reports B - A for accuracy and
truncation rate and B / A for the mean response length (truncated responses count with their
generated length), each with a 95% paired bootstrap interval over problems (``--reps``, seed 42).

    python -m looprl_method.offline.compare_evals --a out/check1_w05 --b out/check1_w10 \\
        --rule check1 --out out/check1_w10_vs_w05.json

``--rule check1`` applies the decision rule written before the run (runbook
``experiment_method/merged-loop-rl/iterations/iter-02/offline_checks.md``): B passes when the
accuracy difference's 95% lower bound is above ``--min-acc-lower`` (-0.03), the truncation
difference is at most ``--max-trunc-diff`` (+0.02) and the length ratio at most
``--max-len-ratio`` (1.15), both as point estimates. The two runs must cover the same problems
(same slice hash or data hash, same problem indices) with the same number of samples each.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_run(path: Path) -> dict:
    """Per problem: correct count, truncated count, token sum, sample count."""
    per = defaultdict(lambda: [0, 0, 0, 0])
    with open(path / "samples.jsonl") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            p = per[int(r["problem_index"])]
            p[0] += int(bool(r["correct"]))
            p[1] += int(r["finish_reason"] == "length")
            p[2] += int(r["response_tokens"])
            p[3] += 1
    summary_path = path / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return {"per_problem": dict(per), "summary": summary}


def data_identity(summary: dict):
    return summary.get("slice_sha256") or summary.get("data_sha256")


def paired_arrays(a: dict, b: dict) -> Dict[str, np.ndarray]:
    pa, pb = a["per_problem"], b["per_problem"]
    if set(pa) != set(pb):
        raise ValueError(f"runs cover different problems ({len(pa)} vs {len(pb)}, "
                         f"{len(set(pa) ^ set(pb))} differ)")
    ida, idb = data_identity(a["summary"]), data_identity(b["summary"])
    if ida and idb and ida != idb:
        raise ValueError("runs were made on different data files (slice / data sha256 differ)")
    if a["summary"].get("problem_ids_sha256") != b["summary"].get("problem_ids_sha256"):
        raise ValueError("runs cover different problem ids (problem_ids_sha256 differ)")
    keys = sorted(pa)
    out = {f"{side}_{name}": np.array([run[k][j] for k in keys], dtype=np.float64)
           for side, run in (("a", pa), ("b", pb))
           for j, name in enumerate(("correct", "trunc", "tokens", "n"))}
    if np.any(out["a_n"] != out["b_n"]) or np.any(out["a_n"] == 0):
        raise ValueError("the runs have different numbers of samples per problem")
    return out


def stats(arr: Dict[str, np.ndarray], idx=None) -> Dict[str, float]:
    take = (lambda x: x) if idx is None else (lambda x: x[idx])
    n = take(arr["a_n"])
    acc_a = (take(arr["a_correct"]) / n).mean()
    acc_b = (take(arr["b_correct"]) / n).mean()
    trunc_a = take(arr["a_trunc"]).sum() / n.sum()
    trunc_b = take(arr["b_trunc"]).sum() / n.sum()
    len_a = take(arr["a_tokens"]).sum() / n.sum()
    len_b = take(arr["b_tokens"]).sum() / n.sum()
    return {"acc_a": acc_a, "acc_b": acc_b, "acc_diff": acc_b - acc_a,
            "trunc_a": trunc_a, "trunc_b": trunc_b, "trunc_diff": trunc_b - trunc_a,
            "len_a": len_a, "len_b": len_b, "len_ratio": len_b / len_a if len_a else float("nan")}


def compare(a: dict, b: dict, reps: int = 10000, seed: int = 42) -> dict:
    arr = paired_arrays(a, b)
    point = stats(arr)
    rng = np.random.default_rng(seed)
    m = len(arr["a_n"])
    draws: Dict[str, List[float]] = defaultdict(list)
    for _ in range(reps):
        s = stats(arr, rng.integers(0, m, m))
        for k in ("acc_diff", "trunc_diff", "len_ratio"):
            draws[k].append(s[k])
    ci = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
          for k, v in draws.items()}
    acc_a, acc_b = arr["a_correct"] / arr["a_n"], arr["b_correct"] / arr["b_n"]
    return {"problems": m, "samples_per_problem": int(arr["a_n"][0]),
            "point": {k: float(v) for k, v in point.items()}, "ci95": ci,
            "problems_b_better": int((acc_b > acc_a).sum()),
            "problems_b_worse": int((acc_b < acc_a).sum()), "bootstrap": reps, "seed": seed}


def check1(result: dict, min_acc_lower: float, max_trunc_diff: float,
           max_len_ratio: float) -> dict:
    tests = {
        "acc_diff_lower_above": [result["ci95"]["acc_diff"][0], min_acc_lower,
                                 result["ci95"]["acc_diff"][0] > min_acc_lower],
        "trunc_diff_at_most": [result["point"]["trunc_diff"], max_trunc_diff,
                               result["point"]["trunc_diff"] <= max_trunc_diff],
        "len_ratio_at_most": [result["point"]["len_ratio"], max_len_ratio,
                              result["point"]["len_ratio"] <= max_len_ratio],
    }
    return {"tests": {k: {"value": v, "threshold": t, "pass": bool(ok)}
                      for k, (v, t, ok) in tests.items()},
            "pass": all(ok for _, _, ok in tests.values())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=Path, required=True, help="reference run directory")
    parser.add_argument("--b", type=Path, required=True, help="candidate run directory")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)  # project-wide default seed
    parser.add_argument("--rule", choices=("none", "check1"), default="none")
    parser.add_argument("--min-acc-lower", type=float, default=-0.03)
    parser.add_argument("--max-trunc-diff", type=float, default=0.02)
    parser.add_argument("--max-len-ratio", type=float, default=1.15)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = compare(load_run(args.a), load_run(args.b), args.reps, args.seed)
    result.update({"a": str(args.a), "b": str(args.b)})
    if args.rule == "check1":
        result["check1"] = check1(result, args.min_acc_lower, args.max_trunc_diff,
                                  args.max_len_ratio)
    text = json.dumps(result, indent=2)
    if args.out is not None:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; refusing to overwrite")
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
