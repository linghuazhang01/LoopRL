"""Sample responses on a manifest slice with per-sample seeds (vLLM): fixed prefixes and check 1.

Every (problem, sample) pair is its own n = 1 request whose seed is derived from
(problem id, sample number, --seed), so a response does not depend on the batch it was generated
in or on how many samples were drawn (the evaluation protocol of iter-02 ``next_experiments.md``
0.4). Two uses (runbook ``experiment_method/merged-loop-rl/iterations/iter-02/offline_checks.md``):

    # fixed prefixes for teacher_probe: the base policy as in training (training prompt ids,
    # temperature 1, top-p 1, 16,384 tokens), one response per problem
    python -m looprl_method.offline.sample --model $LOOPRL_MODEL_DIR \\
        --slice out/dev_manifest/health.jsonl --max-problems 256 --prompt train \\
        --temperature 1.0 --top-p 1.0 --n 1 --save-token-ids --out out/prefixes_base
    # check 1: base LoopCD at w = 0.5 and 1.0 under the evaluation protocol (T 0.6, top-p 0.95)
    python -m looprl_method.offline.sample --model $LOOPRL_MODEL_DIR \\
        --slice out/dev_manifest/health.jsonl --max-problems 512 --prompt eval --omega 1.0 \\
        --n 4 --out out/check1_w10

``--prompt train`` feeds the manifest's ``prompt_ids`` (the training chat prompt, with the
instruction suffix); ``--prompt eval`` builds the RLTT evaluation prompt from ``problem``
(``format_math_prompt``, as ``rltt_baseline.eval_loopcd``). Answers are checked with the RLTT
evaluation's ``rl_extract_boxed_answer`` / ``rl_check_math_answer`` against ``answer``.
LoopCD (``--omega`` > 0) uses the same vLLM model and settings as ``eval_loopcd`` (reference
loop 1, logits space). ``samples.jsonl`` rows: ``id`` ("<problem id>:<sample>"), ``problem_id``,
``problem_index``, ``sample``, ``seed``, ``gold``, ``pred``, ``correct``, ``finish_reason``,
``response_tokens``, ``text``; with ``--save-token-ids`` also ``prompt_ids`` and
``response_ids`` (the teacher_probe input). ``summary.json`` has ``eval_loopcd``'s summary and
every setting. ``--out`` must not exist.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import List


def sample_seed(problem_id, sample: int, seed: int) -> int:
    """A 31-bit seed from (problem id, sample number, base seed)."""
    digest = hashlib.sha256(f"{problem_id}:{sample}:{seed}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def load_slice(path: Path, limit=None) -> List[dict]:
    with open(path) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return rows if limit is None else rows[:limit]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="model directory (vLLM)")
    parser.add_argument("--slice", type=Path, required=True, help="dev_manifest slice (jsonl)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-problems", type=int, default=None, help="the first N problems")
    parser.add_argument("--prompt", choices=("train", "eval"), required=True)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-p", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)  # project-wide default seed
    parser.add_argument("--omega", type=float, default=0.0, help="LoopCD strength (0 = stock)")
    parser.add_argument("--ref-loop", type=int, default=1)
    parser.add_argument("--save-token-ids", action="store_true")
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--cudagraph", action="store_true",
                        help="allow CUDA graphs (default enforce_eager, as eval_loopcd)")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    from rltt_baseline import loop_cd
    from rltt_baseline.eval_loopcd import _git_head, summarize
    from rltt_baseline.paths import rltt_source_dir

    rows = load_slice(args.slice, args.max_problems)
    model_config = json.loads((Path(args.model) / "config.json").read_text())
    loops = int(model_config.get("total_ut_steps", 4))
    cfg = None
    if args.omega != 0.0:
        cfg = loop_cd.LoopCDConfig(ref_loop=args.ref_loop, omega=args.omega).validate(loops)
    overrides = loop_cd.engine_overrides(cfg, loops)

    sys.path.insert(0, str(rltt_source_dir()))
    from math_utils import format_math_prompt
    from math_utils import rl_check_math_answer as check_math_answer
    from math_utils import rl_extract_boxed_answer as extract_boxed_answer
    from transformers import AutoTokenizer

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams

    if cfg is not None:
        from rltt_baseline.runtime_compat import require_loop_cd_runtime

        require_loop_cd_runtime()
        loop_cd.register()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.prompt == "train":
        prompt_ids = [list(r["prompt_ids"]) for r in rows]
    else:
        prompt_ids = [tok(format_math_prompt(r["problem"], tok), add_special_tokens=False).input_ids
                      for r in rows]
    requests, params, keys = [], [], []
    for i, (row, ids) in enumerate(zip(rows, prompt_ids)):
        pid = row.get("dataset_index", i)
        for k in range(args.n):
            seed = sample_seed(pid, k, args.seed)
            requests.append({"prompt_token_ids": ids})
            params.append(SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p,
                                         max_tokens=args.max_tokens, seed=seed))
            keys.append((i, pid, k, seed))

    llm = LLM(model=args.model, tokenizer=args.model, trust_remote_code=True, dtype="bfloat16",
              seed=args.seed, max_model_len=max(map(len, prompt_ids)) + args.max_tokens,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_seqs=args.max_num_seqs, enforce_eager=not args.cudagraph,
              hf_overrides=overrides)
    start = time.time()
    outputs = llm.generate(requests, params)
    elapsed = time.time() - start

    args.out.mkdir(parents=True)
    correct = [[0] * args.n for _ in rows]
    lengths, truncated = [], []
    with open(args.out / "samples.jsonl", "w") as fh:
        for (i, pid, k, seed), out in zip(keys, outputs):
            comp = out.outputs[0]
            gold = str(rows[i]["answer"])
            pred = extract_boxed_answer(comp.text)
            ok = int(pred is not None and check_math_answer(pred, gold))
            correct[i][k] = ok
            lengths.append(len(comp.token_ids))
            truncated.append(int(comp.finish_reason == "length"))
            record = {"id": f"{pid}:{k}", "problem_id": pid, "problem_index": i, "sample": k,
                      "seed": seed, "gold": gold, "pred": pred, "correct": bool(ok),
                      "finish_reason": comp.finish_reason,
                      "response_tokens": len(comp.token_ids)}
            if not args.no_text:
                record["text"] = comp.text
            if args.save_token_ids:
                record["prompt_ids"] = list(out.prompt_token_ids)
                record["response_ids"] = list(comp.token_ids)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = summarize(correct, lengths, truncated, args.n)
    summary.update({
        "loop_cd": None if cfg is None else {**cfg.__dict__, "source_loop": loops},
        "hf_overrides": overrides,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "slice_sha256": hashlib.sha256(args.slice.read_bytes()).hexdigest(),
        "problem_ids_sha256": hashlib.sha256(
            json.dumps([r.get("dataset_index", i) for i, r in enumerate(rows)]).encode()
        ).hexdigest(),
        "code": _git_head(),
        "generate_seconds": round(elapsed, 1),
    })
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
