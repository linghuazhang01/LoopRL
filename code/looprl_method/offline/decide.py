"""Apply the decision rules written before the runs (runbook section 2) to the check outputs.

Runbook: ``experiment_method/merged-loop-rl/iterations/iter-02/offline_checks.md``. The rules
are coded here exactly as written there; this script adds no judgement of its own, and a case
the rules do not cover comes out as "not covered".

    python -m looprl_method.offline.decide --probe out/probe_bf16/summary.json \\
        [--probe-fp32 out/probe_fp32/summary.json --probe-bf16-64 out/probe_bf16_64/summary.json] \\
        [--check1 out/check1_w1.0_vs_w0.5.json] --out out/decision.json

``--list-r1`` only prints the checkpoints that meet rule R's condition 1 (the ones that get the
fp32 recheck), one per line.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

NOISE = "base@bf16"
FROZEN = "frozen100"
RATIO_MIN = 0.05        # A: Var_p[delta] / Var_p[f_b]
NOISE_FACTOR = 3.0      # A and R: times the noise floor
TV_MIN = 0.01           # R condition 1
FINAL_SHARE_MAX = 0.5   # R condition 2
EOS_SHARE_MAX = 0.5     # R condition 3
RECHECK_TOL = 0.2       # R condition 4


def _noise(summary: dict) -> dict:
    if NOISE not in summary["checkpoints"]:
        raise SystemExit(f"the probe summary has no {NOISE} noise floor (run with --noise-floor)")
    return summary["checkpoints"][NOISE]


def _checkpoints(summary: dict) -> Dict[str, dict]:
    return {k: v for k, v in summary["checkpoints"].items() if k != NOISE}


def rule_a(summary: dict) -> dict:
    noise = _noise(summary)
    per = {}
    for name, c in _checkpoints(summary).items():
        o, n = c["overall"], noise["overall"]
        lower = c["ci95_over_prefixes"].get("ratio_var_delta_to_var_fb", [float("nan")])[0]
        c1 = lower >= RATIO_MIN
        c2 = o["grad_ratio_drift_to_static"] >= NOISE_FACTOR * n["grad_ratio_drift_to_static"]
        c3 = {}
        for bucket in ("body", "mid_entropy"):
            b, nb = c["buckets"].get(bucket), noise["buckets"].get(bucket)
            c3[bucket] = bool(b and nb and b["ratio_var_delta_to_var_fb"] >= RATIO_MIN
                              and b["grad_ratio_drift_to_static"]
                              >= NOISE_FACTOR * nb["grad_ratio_drift_to_static"])
        has = c1 and c2 and all(c3.values())
        none = (o["ratio_var_delta_to_var_fb"] < RATIO_MIN
                or o["grad_ratio_drift_to_static"]
                < NOISE_FACTOR * n["grad_ratio_drift_to_static"])
        per[name] = {"ratio": o["ratio_var_delta_to_var_fb"], "ratio_ci_lower": lower,
                     "grad_ratio": o["grad_ratio_drift_to_static"],
                     "noise_grad_ratio": n["grad_ratio_drift_to_static"],
                     "c1": c1, "c2": c2, "c3": c3,
                     "verdict": "drift" if has else ("no drift" if none else "undecided")}
    if FROZEN not in per:
        conclusion = "not covered (no frozen100)"
    elif per[FROZEN]["verdict"] == "drift" and any(
            v["verdict"] == "drift" for k, v in per.items() if k != FROZEN):
        conclusion = "D4 worth training"
    elif per[FROZEN]["verdict"] == "no drift":
        conclusion = "D4 = frozen teacher re-parameterised"
    else:
        conclusion = "undecided (default: do not train D4)"
    return {"checkpoints": per, "conclusion": conclusion}


def r_condition1(summary: dict) -> List[str]:
    noise = _noise(summary)["overall"]["mean_tv_rank_heavy"]
    return [name for name, c in _checkpoints(summary).items()
            if c["overall"]["mean_tv_rank_heavy"] >= TV_MIN
            and c["overall"]["mean_tv_rank_heavy"] >= NOISE_FACTOR * noise]


def rule_r(summary: dict, fp32: Optional[dict] = None, bf16_64: Optional[dict] = None) -> dict:
    noise = _noise(summary)["overall"]["mean_tv_rank_heavy"]
    r1_names = set(r_condition1(summary))
    per = {}
    for name, c in _checkpoints(summary).items():
        o, final = c["overall"], c["buckets"].get("final", {})
        total = o["mean_tv_rank_heavy"] * o["positions"]
        final_share = (final.get("mean_tv_rank_heavy", 0.0) * final.get("positions", 0.0) / total
                       if total else float("nan"))
        eos_share = (o.get("mean_eos_abs_shift", float("nan")) / (2 * o["mean_tv_rank"])
                     if o.get("mean_tv_rank") else float("nan"))
        recheck = None
        if fp32 and bf16_64 and name in fp32["checkpoints"] and name in bf16_64["checkpoints"]:
            a = fp32["checkpoints"][name]["overall"]["mean_tv_rank_heavy"]
            b = bf16_64["checkpoints"][name]["overall"]["mean_tv_rank_heavy"]
            recheck = {"fp32": a, "bf16": b, "rel_diff": abs(a - b) / b if b else float("inf")}
        c4 = None if recheck is None else recheck["rel_diff"] <= RECHECK_TOL
        per[name] = {"tv_rank_heavy": o["mean_tv_rank_heavy"], "noise": noise,
                     "c1": name in r1_names, "final_share": final_share,
                     "c2": final_share < FINAL_SHARE_MAX, "eos_share": eos_share,
                     "c3": eos_share < EOS_SHARE_MAX, "recheck": recheck, "c4": c4}
    passing = [k for k, v in per.items() if v["c1"] and v["c2"] and v["c3"] and v["c4"]]
    pending = [k for k, v in per.items() if v["c1"] and v["c2"] and v["c3"] and v["c4"] is None]
    violating = [k for k, v in per.items()
                 if v["c1"] and (not v["c2"] or not v["c3"] or v["c4"] is False)]
    if len(r1_names) < 2:
        conclusion = "abandon the rank teacher"
    elif len(passing) >= 2:
        conclusion = "rank teacher worth one training run"
    elif r1_names and set(violating) == r1_names:
        conclusion = "abandon the rank teacher"
    elif len(passing) + len(pending) >= 2:
        conclusion = "pending the fp32 recheck"
    else:
        conclusion = "not covered"
    return {"checkpoints": per, "condition1": sorted(r1_names), "conclusion": conclusion}


def rule_check1(compare: dict) -> dict:
    if "check1" not in compare:
        raise SystemExit("the compare_evals output has no check1 block (run with --rule check1)")
    return {"tests": compare["check1"]["tests"],
            "conclusion": "pass (D4 may use w = 0.5)" if compare["check1"]["pass"]
            else "fail (no D4 family)"}


def options(a: Optional[dict], c1: Optional[dict], r: Optional[dict]) -> List[str]:
    rows = []
    if c1 is not None and c1["conclusion"].startswith("fail"):
        rows.append("option 2 (D4): not done (check 1 failed)")
    elif a is not None and a["conclusion"] == "D4 worth training":
        rows.append("option 2 (D4): viable if check 1 passes; train with the exact control frozen "
                    "omega = 1.0, beta = 0.025 at the same budget" if c1 is None else
                    "option 2 (D4): viable; train with the exact control frozen omega = 1.0, "
                    "beta = 0.025 at the same budget")
    elif a is not None:
        rows.append("option 2 (D4): reduces to a hyperparameter candidate of the frozen anchor")
    if r is not None:
        rows.append({"rank teacher worth one training run": "option 3 (rank teacher): viable "
                     "(implement the full-vocabulary ranking first)",
                     "abandon the rank teacher": "option 3 (rank teacher): not done"}.get(
                         r["conclusion"], f"option 3 (rank teacher): {r['conclusion']}"))
    rows.append("options 1 (bounded refresh) and 4 (frozen anchor as the main method) remain")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--probe-fp32", type=Path, default=None)
    parser.add_argument("--probe-bf16-64", type=Path, default=None)
    parser.add_argument("--check1", type=Path, default=None)
    parser.add_argument("--list-r1", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    def load(path):
        return json.loads(path.read_text()) if path is not None and path.is_file() else None

    probe = load(args.probe)
    if args.list_r1:
        print("\n".join(r_condition1(probe)))
        return 0
    a = rule_a(probe)
    r = rule_r(probe, load(args.probe_fp32), load(args.probe_bf16_64))
    c1 = rule_check1(load(args.check1)) if load(args.check1) else None
    result = {"A": a, "R": r, "check1": c1, "options": options(a, c1, r),
              "inputs": {k: str(v) for k, v in vars(args).items() if isinstance(v, Path)}}
    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
