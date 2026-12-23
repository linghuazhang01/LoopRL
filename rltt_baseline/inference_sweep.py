"""Dataset-major 8x H800 inference. See scripts/run_inference_sweep.sh."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

from rltt_baseline.entropy_control import (
    BATCHES,
    DATASETS,
    MODES,
    NUM_QUESTIONS,
    NUM_SAMPLES,
    histogram_quantile,
    shard,
)
from rltt_baseline.eval_loopcd import summarize
from rltt_baseline.inference_data import MODEL, REVISION, SOURCES, check_model, questions
from rltt_baseline.inference_pool import InferencePool

N_GPU = 8
SEED = 42
MAX_TOKENS = 16384
BASE = MODES[0][0]
CHECK_CUTS = (0., .1, .3, .5, .7, .9)  # prefix check: fractions of a baseline response
MAX_SOLVER_FAILURES = .01


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def selected(which):
    return {"aime": DATASETS[:2], "hmmt": DATASETS[2:], "all": DATASETS}[which]


def mode_job(dataset, mode):
    name, w, match = mode
    return dict(dataset=dataset, mode=name, w=w, match=match)


def schedule(which, batch="all"):
    """One dataset at a time: all its selected conditions, then the next dataset."""
    for dataset in selected(which):
        for mode in BATCHES[batch]:
            yield mode_job(dataset, mode)


def rank_file(folder, rank):
    return folder / f"rank-{rank}.jsonl"


def part(folder, rank, job):
    """Validate a completed shard before reuse. Missing sidecar means unfinished."""
    path = rank_file(folder, rank)
    meta = path.with_suffix(".json")
    if not meta.exists():
        return None
    info = json.loads(meta.read_text())
    if info["job"] != job or hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"Wrong or corrupt shard: {path}")
    return info


def aggregate(folder, job):
    correct = [[None] * NUM_SAMPLES for _ in range(NUM_QUESTIONS)]
    lengths, truncated, totals = [], [], {}
    texts = [set() for _ in range(NUM_QUESTIONS)]
    positions, hist, max_error = 0, None, 0.
    for rank in range(N_GPU):
        info = part(folder, rank, job)
        if info is None:
            raise ValueError(f"Missing rank {rank} in {folder}")
        positions += info["positions"]
        for key, val in info["sums"].items():
            totals[key] = totals.get(key, 0.0) + val
        if job["match"]:
            hist = [a + b for a, b in zip(hist or [0.] * len(info["error_hist"]),
                                          info["error_hist"], strict=True)]
            max_error = max(max_error, info["max_error"])
        with rank_file(folder, rank).open() as f:
            for expected, line in zip(shard(rank), f, strict=True):
                r = json.loads(line)
                i, k = expected
                if (r["question"], r["sample"]) != expected or r["correct"] not in (0, 1):
                    raise ValueError(f"Bad sample in {folder}, rank {rank}, expected {expected}")
                correct[i][k] = r["correct"]
                texts[i].add(r["text"])
                lengths.append(r["tokens"])
                truncated.append(int(r["finish"] == "length"))
    # vLLM also computes (and discards) logits for the unfinished chunks of a split prefill, e.g.
    # when long preempted requests are recomputed. More positions than tokens is therefore normal;
    # fewer means that some tokens were sampled without the policy.
    extra = positions - sum(lengths)
    if extra < 0 or not positions:
        raise ValueError(f"Policy processed {positions} positions for {sum(lengths)} tokens")
    if extra > .01 * positions:
        print(f"WARNING {folder}: {extra} of {positions} positions are discarded prefill chunks; "
              "they are included in the diagnostics", flush=True)
    duplicates = NUM_QUESTIONS * NUM_SAMPLES - sum(map(len, texts))
    if duplicates:
        print(f"WARNING {folder}: {duplicates} responses repeat another sample of their question",
              flush=True)
    summary = summarize(correct, lengths, truncated, NUM_SAMPLES)
    summary.update(job, per_question=[sum(c) / NUM_SAMPLES for c in correct],
                   tokens=sum(lengths), extra_positions=extra, duplicate_responses=duplicates,
                   diagnostics={k: v / positions for k, v in totals.items()})
    if job["match"]:
        summary["entropy_error"] = dict(
            {f"p{q}": histogram_quantile(hist, q / 100) for q in (50, 90, 99)}, max=max_error)
    write_json(folder / "summary.json", summary)
    return summary


# Contrasts as {(w, matched): coefficient}. D of the design is positive_vs_matched, G is
# positive_vs_base; the others are secondary.
CONTRASTS = {
    "positive_vs_base": {(.25, False): .5, (.5, False): .5, (0., False): -1},
    "positive_vs_matched": {(.25, False): .5, (.5, False): .5, (.25, True): -.5, (.5, True): -.5},
    "matched_vs_base": {(.25, True): .5, (.5, True): .5, (0., False): -1},
    "negative_vs_base": {(-.25, False): 1, (0., False): -1},
    "strong_vs_moderate": {(1., False): 1, (.5, False): -1},
    "direction": {(.25, False): 1, (.25, True): -1, (-.25, False): -1, (-.25, True): 1},
    **{f"paired_w{w}": {(w, False): 1, (w, True): -1} for w in (-.25, .25, .5, 1.)},
}


def paired(suites):
    """Within each dataset resample whole questions across all modes together.

    Contrasts whose conditions have not all been run in every dataset are left out."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    # All datasets have 30 questions. Aligned indices also preserve the shared baseline.
    ids = rng.integers(0, NUM_QUESTIONS, (len(suites), 10000, NUM_QUESTIONS))
    scores = [{(s["w"], s["match"]): np.asarray(s["per_question"]) for s in group}
              for group in suites]
    result = {}
    for key, terms in CONTRASTS.items():
        if not all(term in group for group in scores for term in terms):
            continue
        delta = np.asarray([sum(c * group[term] for term, c in terms.items()) for group in scores])
        means = delta[np.arange(len(suites))[:, None, None], ids].mean((0, 2))
        result[key] = dict(delta_pp=float(100 * delta.mean()),
                           ci95_pp=(100 * np.percentile(means, [2.5, 97.5])).tolist())
    return result


def report(root, which):
    """Rebuild every summary from the finished shards on disk (CPU only)."""
    groups = []
    for d in selected(which):
        jobs = [mode_job(d, mode) for mode in MODES]
        done = [job for job in jobs if all(
            rank_file(root / d / job["mode"], r).with_suffix(".json").exists()
            for r in range(N_GPU))]
        if done:
            results = [aggregate(root / d / job["mode"], job) for job in done]
            write_json(root / d / "results.json", dict(groups=results, paired=paired([results])))
            groups.append(results)
        print(f"{d}: {len(done)}/{len(jobs)} conditions finished", flush=True)
    if len(groups) == len(selected(which)):
        write_json(root / f"paired_{which}.json", paired(groups))
    return groups


class EvaluationWorker:
    """One persistent engine per visible device. No model reload on mode switches."""

    def __init__(self, rank, options):
        import torch

        from rltt_baseline import loop_cd
        from rltt_baseline.inference_policy import validate_solver
        from rltt_baseline.paths import rltt_source_dir
        from rltt_baseline.runtime_compat import require_loop_cd_runtime

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        from vllm import LLM

        require_loop_cd_runtime()
        loop_cd.register()
        sys.path.insert(0, str(rltt_source_dir()))
        self.rank = rank
        self.root = Path(options["out"])
        self.solver = options["solver"]
        if self.solver == "triton":
            validate_solver()
        mem = torch.cuda.get_device_properties(0).total_memory
        # Four loops x 24 layers, BF16 K and V, 16 KV heads x 128.
        kv_bytes = 4 * 24 * 2 * 2 * 16 * 128
        budget = max(0, mem * options["memory"] - 6 * 2**30)
        seqs = options["seqs"] or max(1, min(60, int(budget / (kv_bytes * 10240))))
        print(f"rank {rank}: {torch.cuda.get_device_name(0)}, max_num_seqs={seqs}", flush=True)
        self.llm = LLM(
            model=options["model"], trust_remote_code=True, dtype="bfloat16",
            tensor_parallel_size=1, seed=SEED, gpu_memory_utilization=options["memory"],
            max_model_len=MAX_TOKENS + 1536, max_num_seqs=seqs, max_num_batched_tokens=32768,
            enable_prefix_caching=True, enable_chunked_prefill=True, async_scheduling=False,
            compilation_config=loop_cd.COMPILATION,
            hf_overrides=loop_cd.engine_overrides(loop_cd.LoopCDConfig(omega=0.), 4),
        )
        self.dataset = None

    def load(self, dataset):
        from math_utils import format_math_prompt

        if self.dataset != dataset:
            tok = self.llm.get_tokenizer()
            self.rows = json.loads((self.root / dataset / "questions.json").read_text())
            self.prompts = [format_math_prompt(r["problem"], tok) for r in self.rows]
            self.dataset = dataset

    def check_prefixes(self, dataset):
        """Solver statistics on prompts plus truncated baseline responses of this shard."""
        from vllm import SamplingParams

        from rltt_baseline.inference_policy import PrefixCheck, collect, install

        self.load(dataset)
        lines = rank_file(self.root / dataset / BASE, self.rank).read_text().splitlines()
        records = [json.loads(line) for line in lines[::7]]
        prompts = [self.prompts[r["question"]] + r["text"][:int(cut * len(r["text"]))]
                   for r in records for cut in CHECK_CUTS]
        ws = [w for _, w, match in MODES if match]
        self.llm.apply_model(partial(install, control=PrefixCheck(ws, self.solver)))
        self.llm.generate(prompts, SamplingParams(max_tokens=1, temperature=1.), use_tqdm=False)
        (rows,) = self.llm.apply_model(collect)
        return rows

    def __call__(self, job):
        from math_utils import rl_check_math_answer, rl_extract_boxed_answer
        from vllm import SamplingParams

        from rltt_baseline.inference_policy import Policy, collect, install

        d = job["dataset"]
        if job["mode"] == "prefix_check":
            return self.check_prefixes(d)
        folder = self.root / d / job["mode"]
        path = rank_file(folder, self.rank)
        if part(folder, self.rank, job):
            return {"skipped": True}
        self.load(d)
        work = shard(self.rank)
        prompts = [self.prompts[i] for i, _ in work]
        # Leave per-request generators unset: draw from the continuous seed-42 engine
        # stream. Giving each of 16 copies the same request seed repeats samples.
        params = SamplingParams(n=1, temperature=1., top_p=1., top_k=-1, max_tokens=MAX_TOKENS)
        start = time.monotonic()
        self.llm.apply_model(partial(install, control=Policy(job["w"], job["match"],
                                                               self.solver)))
        outputs = self.llm.generate(prompts, params, use_tqdm=self.rank == 0)
        (stats,) = self.llm.apply_model(collect)
        elapsed = time.monotonic() - start
        tmp = path.with_suffix(".jsonl.partial")
        with tmp.open("w") as f:
            for (i, k), output in zip(work, outputs, strict=True):
                (sample,) = output.outputs
                if sample.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"Generation failed: {sample.finish_reason}")
                pred = rl_extract_boxed_answer(sample.text)
                gold = self.rows[i]["gold"]
                ok = int(pred is not None and rl_check_math_answer(pred, gold))
                record = dict(question=i, sample=k, pred=pred, gold=gold, correct=ok,
                              finish=sample.finish_reason, tokens=len(sample.token_ids),
                              text=sample.text)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        tmp.replace(path)
        write_json(path.with_suffix(".json"), dict(job=job, **stats, seconds=elapsed,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return {"seconds": elapsed}


def check_solver(root, pool, dataset):
    """Once per output directory, before the first matched condition."""
    from rltt_baseline.inference_policy import summarize_check

    path = root / "prefix_check.json"
    if path.exists() and json.loads(path.read_text())["passed"]:
        return
    stats = summarize_check(pool.run(dict(dataset=dataset, mode="prefix_check")))
    worst = max(s["solver_failures"] for s in stats.values())
    write_json(path, dict(passed=worst <= MAX_SOLVER_FAILURES, dataset=dataset, by_w=stats))
    if worst > MAX_SOLVER_FAILURES:
        raise RuntimeError(f"Entropy solver missed {worst:.1%} of the fixed prefixes that the "
                           f"float64 reference matches. See {path}")
    print(f"Prefix check passed, see {path}", flush=True)


def run(args, devices, pool_type=InferencePool):
    root = args.out
    options = dict(out=str(root.resolve()), model=str(args.model.resolve()), solver=args.solver,
                   memory=args.memory, seqs=args.seqs)
    manifest = dict(options=options, sources={k: list(v) for k, v in SOURCES.items()},
                    modes=[list(m) for m in MODES], samples=NUM_SAMPLES, seed=SEED,
                    max_tokens=MAX_TOKENS, temperature=1., top_p=1., top_k=-1,
                    world_size=N_GPU, loops=4, ref_loop=1, dtype="bfloat16")
    config = root / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise ValueError("Protocol mismatch. Use a new output directory.")
    write_json(config, manifest)
    with pool_type(devices, EvaluationWorker, options) as pool:
        for d in selected(args.suite):
            path = root / d
            path.mkdir(exist_ok=True)
            write_json(path / "questions.json", questions(d))
            for mode in BATCHES[args.batch]:
                job = mode_job(d, mode)
                folder = path / job["mode"]
                folder.mkdir(exist_ok=True)
                if job["match"]:
                    check_solver(root, pool, d)
                print(f"Starting {d}/{job['mode']}", flush=True)
                pool.run(job)
                result = aggregate(folder, job)
                print(f"{d}/{job['mode']} avg@16={result['avg@16']:.4f}", flush=True)
            report(root, args.suite)  # after each dataset, so its contrasts are ready early


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "aime", "hmmt"], default="all")
    parser.add_argument("--batch", choices=list(BATCHES), default="all",
                        help="conditions to run: 1 = base, w 0.25/0.5 and their matched controls; "
                             "2 = w -0.25/1.0 and controls; 3 = w -0.1/0.1/0.75")
    parser.add_argument("--model", type=Path, default=os.getenv("LOOPRL_OURO_DIR"))
    parser.add_argument("--out", type=Path, default=Path("outputs/logdiff_1p4b"))
    parser.add_argument("--memory", type=float, default=.92)
    parser.add_argument("--seqs", type=int, default=0, help="0: estimate from GPU size")
    parser.add_argument("--solver", choices=["triton", "torch"], default="triton")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--report", action="store_true",
                        help="only rebuild the summaries from finished shards (no GPU)")
    args = parser.parse_args()
    if not 0 < args.memory < 1 or not 0 <= args.seqs <= 60:
        parser.error("expected 0<memory<1 and 0<=seqs<=60")
    if args.dry_run or args.check_data:
        if args.check_data:
            for d in selected(args.suite):
                print(d, len(questions(d)), SOURCES[d][-1])
        jobs = list(schedule(args.suite, args.batch))
        for job in jobs:
            print(job["dataset"], job["mode"], "480 responses")
        print(len(jobs), "groups,", len(jobs)*NUM_QUESTIONS*NUM_SAMPLES, "responses")
        return
    if args.report:
        report(args.out, args.suite)
        return
    import torch
    if torch.cuda.device_count() != N_GPU:
        parser.error("This sweep requires 8 visible CUDA devices.")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    if len(devices) != N_GPU or len(set(devices)) != N_GPU:
        parser.error("Expected 8 distinct CUDA device IDs")
    if args.model is None:
        from huggingface_hub import snapshot_download
        args.model = Path(snapshot_download(MODEL, revision=REVISION))
    check_model(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, devices)


if __name__ == "__main__":
    main()
