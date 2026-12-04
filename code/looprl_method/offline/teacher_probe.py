"""Checks A and R on fixed prefixes: full-vocabulary loop-1 / loop-4 distributions of checkpoints.

For every checkpoint and every prefix (prompt + sampled response, ``make_prefixes`` output) the
probe runs the initial model (the architecture and weights of ``--model-dir``, float32) and the
checkpoint on the same tokens, takes loops 1 and 4 at every response position and pools the
statistics of ``teacher_stats`` (check A: loop-1 drift against the matched static teacher; check
R: mass moved by the rank teacher). No parameter is updated.

    python -m looprl_method.offline.teacher_probe --model-dir $LOOPRL_MODEL_DIR \\
        --prefixes prefixes.jsonl --out out/teacher_probe \\
        --checkpoint frozen100=/path/to/tpw90n1q_step100 --checkpoint grpo100=/path/to/cf9pywf1 \\
        --checkpoint anchor28=<nlmcfdh5 output>/opd_refresh/anchor_after_step_28 ... --noise-floor

``--noise-floor`` adds the pseudo-checkpoint ``base@bf16``: the initial weights run under bf16
autocast, the training forward's precision. Its statistics are what precision alone produces;
a checkpoint's drift or rank movement counts only well above it. Checkpoints run under
``--dtype`` (default bf16 autocast, as training); the reference initial model always in float32.

Outputs in ``--out`` (must not exist): ``summary.json`` (settings, pooled statistics per
checkpoint, overall and by bucket, bootstrap CIs over prefixes, timing) and
``per_prefix_<name>.jsonl`` (token sums per prefix).
"""

import argparse
import contextlib
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import torch

from looprl_method.offline import teacher_stats as ts

KEY_RATIOS = ("ratio_var_delta_to_var_fb", "slope_delta_on_g", "grad_ratio_drift_to_static",
              "mean_tv_rank_heavy", "mean_tv_rank", "mean_eos_abs_shift", "mean_top1_swap",
              "mean_kl_d4", "mean_kl_matched_static", "mean_d4_entropy", "mean_student_entropy",
              "mean_teacher0_entropy", "mean_teacher_omega0_entropy")


def load_prefixes(path: Path, limit=None, seed: int = 42, max_response=None) -> List[dict]:
    with open(path) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    for r in rows:
        if max_response is not None:
            r["response_ids"] = r["response_ids"][:max_response]
        if not r["response_ids"]:
            raise ValueError(f"prefix {r.get('id')} has an empty response")
    return rows


def infer_eos(rows: List[dict]):
    """The most common last token of responses that stopped (not truncated)."""
    last = Counter(r["response_ids"][-1] for r in rows if r.get("finish_reason") == "stop")
    return last.most_common(1)[0][0] if last else None


def load_model(model_dir: str, weights_dir=None, device="cuda"):
    """The prepared model directory in float32; ``weights_dir`` (a directory of .safetensors, e.g.
    verl's ``global_step_N/actor/huggingface`` or a refresh anchor) replaces its weights."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True,
                                                 local_files_only=True, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa")
    model.config.early_exit_threshold = None  # per-loop outputs only, never exit early
    if weights_dir is not None:
        model.load_state_dict(checkpoint_state(weights_dir, model), strict=True)
    model.to(device).eval().requires_grad_(False)
    return model


def checkpoint_state(weights_dir: str, model) -> Dict[str, torch.Tensor]:
    """The checkpoint's tensors under the model's parameter names, as float32. A tied lm_head
    missing from the checkpoint is filled from the embedding; any other mismatch raises."""
    from safetensors.torch import load_file

    from looprl_method.anchor import _strip, match_keys

    files = sorted(n for n in os.listdir(weights_dir) if n.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors in {weights_dir}")
    raw: Dict[str, torch.Tensor] = {}
    for name in files:
        raw.update(load_file(os.path.join(weights_dir, name)))
    own = model.state_dict()
    names = {k if k in own else _strip(k) for k in raw}
    tied = {k for k in own if k not in names and k.endswith("lm_head.weight")
            and getattr(model.config, "tie_word_embeddings", False)}
    state = match_keys(raw, set(own) - tied)
    for key in tied:
        state[key] = state[key[: -len("lm_head.weight")] + "model.embed_tokens.weight"]
    return {k: v.float() for k, v in state.items()}


@torch.no_grad()
def loop_hiddens(model, ids: torch.Tensor, start: int, stop: int, autocast: bool):
    """Normed hidden states of loops 1 and 4 at positions [start, stop), which predict the
    response tokens."""
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
           else contextlib.nullcontext())
    with ctx:
        out = model(input_ids=ids, use_cache=False, return_loop_hidden_states=True)
    hs = out.loop_hidden_states
    return hs[0][0, start:stop], hs[-1][0, start:stop]


@torch.no_grad()
def log_probs(model, hidden: torch.Tensor, autocast: bool) -> torch.Tensor:
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
           else contextlib.nullcontext())
    with ctx:
        logits = model.lm_head(hidden)
    return torch.log_softmax(logits.float(), dim=-1)


def bucket_masks(positions: torch.Tensor, r_len: int, student_entropy: torch.Tensor,
                 final_tokens: int) -> Dict[str, torch.Tensor]:
    """Position buckets: ``positions`` are indices into the response (0 .. r_len - 1)."""
    final = positions >= r_len - final_tokens
    return {
        "final": final,
        "body": ~final,
        "low_entropy": student_entropy < 0.05,
        "mid_entropy": (student_entropy >= 0.05) & (student_entropy < 1.0),
        "high_entropy": student_entropy >= 1.0,
    }


def add(acc: Dict[str, float], sums: Dict[str, float]) -> None:
    for k, v in sums.items():
        acc[k] = acc.get(k, 0.0) + v


def bootstrap(per_prefix: List[Dict[str, float]], reps: int, seed: int) -> Dict[str, list]:
    """95% percentile intervals of the pooled ratios, resampling whole prefixes."""
    import numpy as np

    keys = sorted({k for p in per_prefix for k in p})
    table = np.array([[p.get(k, 0.0) for k in keys] for p in per_prefix], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(reps):
        sums = table[rng.integers(0, len(per_prefix), len(per_prefix))].sum(0)
        summary = ts.summarize(dict(zip(keys, sums.tolist())))
        for k in KEY_RATIOS:
            if k in summary and summary[k] == summary[k]:
                draws[k].append(summary[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            for k, v in draws.items() if v}


def probe_checkpoint(base, model, rows, args, eos_id, device, autocast):
    overall: Dict[str, float] = {}
    by_bucket: Dict[str, Dict[str, float]] = defaultdict(dict)
    per_prefix, numeric, rank_seconds, positions = [], [], 0.0, 0
    started = time.time()
    for row in rows:
        ids = torch.tensor([row["prompt_ids"] + row["response_ids"]], device=device)
        p_len, r_len = len(row["prompt_ids"]), len(row["response_ids"])
        start, stop = p_len - 1, p_len + r_len - 1
        b1, b4 = loop_hiddens(base, ids, start, stop, autocast=False)
        t1, t4 = loop_hiddens(model, ids, start, stop, autocast=autocast)
        mine: Dict[str, float] = {}
        for lo in range(0, r_len, args.chunk):
            hi = min(lo + args.chunk, r_len)
            l1b, l4b = log_probs(base, b1[lo:hi], False), log_probs(base, b4[lo:hi], False)
            l1t, l4t = log_probs(model, t1[lo:hi], autocast), log_probs(model, t4[lo:hi], autocast)
            stats = ts.a_stats(l4b, l1b, l4t, l1t, w=args.w, beta=args.beta)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.time()
            stats.update(ts.rank_stats(l4b, l1b, l4t, l1t, w=args.w, eos_id=eos_id,
                                       mass_floor=args.mass_floor))
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            rank_seconds += time.time() - t0
            sums = ts.pool(stats)
            add(overall, sums)
            add(mine, sums)
            idx = torch.arange(lo, hi, device=l4t.device)
            masks = bucket_masks(idx, r_len, stats["student_entropy"], args.final_tokens)
            for bname, mask in masks.items():
                if mask.any():
                    add(by_bucket[bname], ts.pool({k: v[mask] for k, v in stats.items()}))
            positions += hi - lo
        numeric.append(mine)
        per_prefix.append({**mine, "id": row.get("id"), "correct": row.get("correct"),
                           "finish_reason": row.get("finish_reason"), "response_tokens": r_len})
    return {
        "overall": ts.summarize(overall),
        "buckets": {b: ts.summarize(s) for b, s in by_bucket.items()},
        "by_correct": {
            label: ts.summarize(_sum_dicts([n for n, p in zip(numeric, per_prefix)
                                            if p.get("correct") == flag]))
            for label, flag in (("correct", True), ("wrong", False))
            if any(p.get("correct") == flag for p in per_prefix)},
        "ci95_over_prefixes": bootstrap(numeric, args.bootstrap, args.seed),
        "timing": {"seconds": round(time.time() - started, 1), "positions": positions,
                   "rank_seconds_per_1k_positions": 1000 * rank_seconds / max(positions, 1)},
    }, per_prefix


def _sum_dicts(items):
    acc: Dict[str, float] = {}
    for item in items:
        add(acc, item)
    return acc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, help="initial model (LOOPRL_MODEL_DIR)")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=DIR",
                        help="model directory with .safetensors weights (repeatable)")
    parser.add_argument("--noise-floor", action="store_true",
                        help="add base@bf16: the initial weights under bf16 autocast")
    parser.add_argument("--prefixes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-prefixes", type=int, default=None)
    parser.add_argument("--max-response-tokens", type=int, default=None)
    parser.add_argument("--w", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--eos-id", type=int, default=None,
                        help="default: the most common last token of stopped responses")
    parser.add_argument("--mass-floor", type=float, default=1e-3)
    parser.add_argument("--final-tokens", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--dtype", choices=("bf16-autocast", "fp32"), default="bf16-autocast",
                        help="checkpoints' forward precision (the initial model is always fp32)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)  # project-wide default seed
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    checkpoints = []
    for spec in args.checkpoint:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--checkpoint expects NAME=DIR, got {spec!r}")
        checkpoints.append((name, path))
    if args.noise_floor:
        checkpoints.insert(0, ("base@bf16", None))
    if not checkpoints:
        raise SystemExit("give at least one --checkpoint or --noise-floor")
    torch.manual_seed(args.seed)

    rows = load_prefixes(args.prefixes, args.max_prefixes, args.seed, args.max_response_tokens)
    eos_id = args.eos_id if args.eos_id is not None else infer_eos(rows)
    base = load_model(args.model_dir, device=args.device)
    args.out.mkdir(parents=True)
    summary = {
        "settings": {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                     "eos_id": eos_id, "prefix_count": len(rows),
                     "prefixes_sha256": hashlib.sha256(args.prefixes.read_bytes()).hexdigest()},
        "checkpoints": {},
    }
    for name, path in checkpoints:
        if path is None:
            model, autocast = base, True
        else:
            model = load_model(args.model_dir, path, args.device)
            autocast = args.dtype == "bf16-autocast"
        result, per_prefix = probe_checkpoint(base, model, rows, args, eos_id, args.device,
                                              autocast)
        result["path"] = path
        result["dtype"] = "bf16-autocast" if autocast else "fp32"
        summary["checkpoints"][name] = result
        with open(args.out / f"per_prefix_{name.replace('/', '_')}.jsonl", "w") as fh:
            for p in per_prefix:
                fh.write(json.dumps(p) + "\n")
        if model is not base:
            del model
            torch.cuda.empty_cache()
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({name: {k: result["overall"].get(k) for k in KEY_RATIOS}}, indent=2),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
