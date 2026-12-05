"""Replay the 1.4B runs' training order (seed 42) and write the unseen-problem slices (E0c).

The four 1.4B runs (tpw90n1q, cf9pywf1, nlmcfdh5, kx15po3a) trained on the 14,684-problem file with
verl's ``create_rl_sampler``: ``RandomSampler`` over the dataset with ``torch.Generator()``
seeded by ``data.seed`` = 42, 64 prompts per step, ``drop_last``. Their wandb configs agree on
every setting that decides the order (``WANDB_DATA_SETTINGS``). Checked on 2026-12-05 against
the per-step wandb ``prompt_length/mean`` of all four runs: the batches of steps 1-100 are the
**second** permutation that generator draws (``torch.randperm(14684)`` after one discarded
permutation), 100 of 100 steps exact; the first permutation matches none. verl's trainer
therefore iterates the sampler once before training. Batch b (1-based) is
``order[(b - 1) * 64 : b * 64]`` with ``SKIP_PERMUTATIONS = 1``; steps 1-100 used batches 1-100,
so batches 101-229 of that permutation were never trained on.

This script rebuilds that order without verl, checks it again against wandb (the run fails if
no history is given or any step differs), and writes the slices of the plan
(``experiment_method/merged-loop-rl/02_experiment_plan.md``):

    seen 1-100 (ids only), health 131-165, c2extra 166-197, dev 198-229

Problems of the unseen slices whose normalised text equals a seen problem's, or that overlap a
test question (exact normalised match, or >= ``--containment`` of their word 8-grams found in the
test questions), are excluded and listed in the manifest.

    python -m looprl_method.offline.dev_manifest --train-file <train.parquet> \\
        --tokenizer $LOOPRL_MODEL_DIR --test-questions <questions.jsonl> --out out/dev_manifest

``--train-file`` must have the SHA256 and row count of AGENTS.md rule 1. Prompt ids are the
training prompt's: the tokenizer's chat template (add_generation_prompt, no extra kwargs), then
encode without special tokens (verl ``RLHFDataset``). The tokenizer is loaded with transformers;
when that fails (an old transformers), from ``tokenizer.json`` and ``chat_template.jinja``
directly; the manifest records which. ``--wandb-bundle`` (default:
``prompt_length_history.json`` next to this file, saved from the wandb API on 2026-12-05)
holds the four runs' per-step ``prompt_length/mean`` and data configs, so no wandb access is
needed. ``--wandb-run ID`` reads them from the wandb API instead (``WANDB_API_KEY`` from the
environment or ``env.local``); ``--wandb-history RUN=PATH`` reads a saved JSON list of rows with
``_step`` and ``prompt_length/mean``; ``--wandb-config RUN=PATH`` (a saved run config) is
checked against ``WANDB_DATA_SETTINGS``.
``--out`` must not exist.

Each slice file ``<name>.jsonl`` has per problem: ``dataset_index`` (position in the dataset
after verl's overlong-prompt filter; equal to ``parquet_row`` when nothing is filtered),
``parquet_row``, ``extra_index`` (``extra_info.index``), ``batch``, ``problem`` (the user message
without the training instruction suffix; ``eval_loopcd`` / ``sample --prompt eval``),
``answer`` (``reward_model.ground_truth``), ``messages``, ``prompt_ids`` (what the policy saw)
and ``problem_sha256``.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

INSTRUCTION_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
DEFAULT_SLICES = (("seen", 1, 100), ("health", 131, 165), ("c2extra", 166, 197),
                  ("dev", 198, 229))
# data settings of the four runs' wandb configs (identical in all four)
WANDB_DATA_SETTINGS = {"seed": 42, "shuffle": True, "train_batch_size": 64,
                       "gen_batch_size": None, "filter_overlong_prompts": True,
                       "max_prompt_length": 2048, "apply_chat_template_kwargs": None,
                       "sampler": None, "train_max_samples": -1}
SKIP_PERMUTATIONS = 1  # verified against wandb on 2026-12-05 (module docstring)
BUNDLE = Path(__file__).with_name("prompt_length_history.json")
QUESTION_KEYS = ("problem", "question", "prompt")
_LATEX_SPACING = re.compile(r"\\[,;:!]|\\left|\\right|\\displaystyle|\\quad|\\qquad|~")


# ----------------------------------------------------------------- pure helpers (CPU-tested)
def replay_order(n: int, seed: int = 42, skip: int = SKIP_PERMUTATIONS) -> List[int]:
    """The sampler's permutation used for training: ``skip`` permutations discarded first."""
    import torch

    gen = torch.Generator()
    gen.manual_seed(seed)
    for _ in range(skip):
        torch.randperm(n, generator=gen)
    return torch.randperm(n, generator=gen).tolist()


def batches(order: Sequence[int], batch_size: int) -> List[List[int]]:
    """The epoch's batches (drop_last)."""
    n = len(order) // batch_size
    return [list(order[i * batch_size:(i + 1) * batch_size]) for i in range(n)]


def slice_batches(epoch: List[List[int]], first: int, last: int) -> List[Tuple[int, int]]:
    """(batch number, dataset index) for batches first..last (1-based, inclusive)."""
    if not 1 <= first <= last <= len(epoch):
        raise ValueError(f"batches {first}-{last} outside the epoch's 1-{len(epoch)}")
    return [(b, idx) for b in range(first, last + 1) for idx in epoch[b - 1]]


def strip_instruction(content: str) -> Tuple[str, bool]:
    text = content.rstrip()
    if text.endswith(INSTRUCTION_SUFFIX):
        return text[: -len(INSTRUCTION_SUFFIX)].rstrip(), True
    return text, False


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = _LATEX_SPACING.sub(" ", text).replace("$", " ")
    return " ".join(text.split())


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def ngrams(text: str, n: int = 8) -> set:
    words = normalize(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


class TestIndex:
    """Exact normalised hashes and word n-grams of the test questions."""

    def __init__(self, questions: Iterable[Tuple[str, str]], n: int = 8):
        self.n = n
        self.hashes: Dict[str, str] = {}
        self.grams: Dict[tuple, str] = {}
        for qid, text in questions:
            self.hashes.setdefault(text_hash(text), qid)
            for g in ngrams(text, n):
                self.grams.setdefault(g, qid)

    def match(self, text: str, containment: float) -> Optional[dict]:
        h = text_hash(text)
        if h in self.hashes:
            return {"kind": "exact", "test_id": self.hashes[h], "containment": 1.0}
        grams = ngrams(text, self.n)
        if not grams:
            return None
        hits = [self.grams[g] for g in grams if g in self.grams]
        frac = len(hits) / len(grams)
        if frac >= containment:
            return {"kind": "ngram", "test_id": max(set(hits), key=hits.count),
                    "containment": round(frac, 4)}
        return None


def wandb_check(epoch: List[List[int]], prompt_len: Mapping[int, int],
                history: Iterable[Mapping], tol: float = 1e-3) -> dict:
    """Replayed mean prompt length per step against wandb ``prompt_length/mean``."""
    diffs = {}
    for row in history:
        step, value = row.get("_step"), row.get("prompt_length/mean")
        if step is None or value is None or not 1 <= int(step) <= len(epoch):
            continue
        batch = epoch[int(step) - 1]
        replay = sum(prompt_len[i] for i in batch) / len(batch)
        diffs[int(step)] = replay - float(value)
    worst = max((abs(d) for d in diffs.values()), default=float("nan"))
    bad = sorted(s for s, d in diffs.items() if abs(d) > tol)
    return {"steps_compared": len(diffs), "max_abs_diff": worst, "mismatched_steps": bad[:20],
            "mismatched": len(bad), "ok": bool(diffs) and not bad}


def config_check(data_cfg: Mapping) -> List[str]:
    """Differences between a run's wandb ``data`` config and ``WANDB_DATA_SETTINGS``."""
    return [f"{k}: {data_cfg.get(k)!r} != {v!r}" for k, v in WANDB_DATA_SETTINGS.items()
            if data_cfg.get(k) != v]


def load_questions(spec: str) -> List[Tuple[str, str]]:
    """``PATH`` or ``PATH:KEY`` (jsonl or parquet); the key defaults to the first of
    problem / question / prompt present."""
    path, _, key = spec.rpartition(":") if not Path(spec).exists() else (spec, "", "")
    rows = _read_rows(Path(path))
    out = []
    for i, row in enumerate(rows):
        k = key or next((c for c in QUESTION_KEYS if isinstance(row.get(c), str)), None)
        if k is None or not isinstance(row.get(k), str):
            raise KeyError(f"{path} row {i}: no question field (tried {key or QUESTION_KEYS})")
        qid = row.get("uid", row.get("id", row.get("unique_id", f"{Path(path).stem}:{i}")))
        out.append((str(qid), row[k]))
    return out


def _read_rows(path: Path) -> List[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------- tokenizer and wandb
class PromptTokenizer:
    """The training prompt's token ids: chat template text, then encode without specials."""

    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        try:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True,
                                                     local_files_only=True)
            self.tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                         add_generation_prompt=True)
            self.backend = "transformers"
        except Exception as exc:  # old transformers: render the template directly
            import jinja2
            from tokenizers import Tokenizer

            self.fallback_reason = f"{type(exc).__name__}: {exc}"[:300]
            self.raw = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            self.template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(
                self._template_text())
            self.backend = "tokenizers+jinja2"

    def _template_text(self) -> str:
        path = self.model_dir / "chat_template.jinja"
        if path.is_file():
            return path.read_text()
        return json.loads((self.model_dir / "tokenizer_config.json").read_text())["chat_template"]

    def __call__(self, messages) -> List[int]:
        if self.backend == "transformers":
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                                tokenize=False)
            return list(self.tok.encode(text, add_special_tokens=False))
        text = self.template.render(messages=messages, add_generation_prompt=True)
        return self.raw.encode(text, add_special_tokens=False).ids

    def files_sha256(self) -> Dict[str, str]:
        return {n: sha256_file(self.model_dir / n)
                for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                if (self.model_dir / n).is_file()}


def load_env() -> None:
    from rltt_baseline.config import env_file_path, load_env_file
    from rltt_baseline.paths import SRC_DIR

    load_env_file(env_file_path(os.environ, SRC_DIR), os.environ)  # existing variables win


def wandb_run(run_id: str, entity: Optional[str], project: str):
    import wandb

    load_env()
    api = wandb.Api(timeout=300)
    return api.run(f"{entity or api.default_entity}/{project}/{run_id}")


def wandb_history(run) -> List[dict]:
    return [dict(r) for r in run.scan_history(keys=["_step", "prompt_length/mean"])]


# ----------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True, help="model dir with the training tokenizer")
    parser.add_argument("--wandb-run", action="append", default=[], metavar="ID",
                        help="wandb run id: history and config from the wandb API (repeatable)")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-project", default="looprl-ouro")
    parser.add_argument("--wandb-bundle", type=Path, default=BUNDLE,
                        help="saved histories and data configs ('none' to skip)")
    parser.add_argument("--wandb-history", action="append", default=[], metavar="RUN=PATH")
    parser.add_argument("--wandb-config", action="append", default=[], metavar="RUN=PATH")
    parser.add_argument("--test-questions", action="append", default=[], metavar="PATH[:KEY]")
    parser.add_argument("--containment", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    from rltt_baseline.config import REQUIRED_TRAIN_ROWS, REQUIRED_TRAIN_SHA256

    train_sha = sha256_file(args.train_file)
    rows = _read_rows(args.train_file)
    if train_sha != REQUIRED_TRAIN_SHA256 or len(rows) != REQUIRED_TRAIN_ROWS:
        raise SystemExit(f"{args.train_file}: SHA256 {train_sha} / {len(rows)} rows, AGENTS.md "
                         f"rule 1 requires {REQUIRED_TRAIN_SHA256} / {REQUIRED_TRAIN_ROWS}")
    tok = PromptTokenizer(args.tokenizer)
    s = WANDB_DATA_SETTINGS
    ids_all = [tok([dict(m) for m in r["prompt"]]) for r in rows]
    kept = [i for i, ids in enumerate(ids_all)
            if not s["filter_overlong_prompts"] or len(ids) <= s["max_prompt_length"]]
    order = replay_order(len(kept), s["seed"], SKIP_PERMUTATIONS)
    epoch = batches(order, s["train_batch_size"])

    def info(idx: int) -> dict:
        row = rows[kept[idx]]
        messages = [dict(m) for m in row["prompt"]]
        problem, stripped = strip_instruction(messages[-1]["content"])
        return {"dataset_index": idx, "parquet_row": kept[idx],
                "extra_index": (row.get("extra_info") or {}).get("index"),
                "problem": problem, "instruction_stripped": stripped,
                "answer": (row.get("reward_model") or {}).get("ground_truth"),
                "messages": messages, "prompt_ids": ids_all[kept[idx]],
                "problem_sha256": text_hash(problem)}

    histories, config_diffs = {}, {}
    if str(args.wandb_bundle) != "none":
        bundle = json.loads(Path(args.wandb_bundle).read_text())
        for run_id, entry in bundle["runs"].items():
            histories[run_id] = entry["history"]
            config_diffs[run_id] = config_check(entry["data_config"])
    for run_id in args.wandb_run:
        run = wandb_run(run_id, args.wandb_entity, args.wandb_project)
        histories[run_id] = wandb_history(run)
        config_diffs[run_id] = config_check(run.config.get("data") or {})
    for spec in args.wandb_history:
        run_id, _, path = spec.partition("=")
        histories[run_id] = json.loads(Path(path).read_text())
    for spec in args.wandb_config:
        run_id, _, path = spec.partition("=")
        cfg = json.loads(Path(path).read_text())
        config_diffs[run_id] = config_check(cfg.get("data", cfg))
    lengths = {i: len(ids_all[kept[i]]) for b in epoch[:100] for i in b}
    checks = {run: wandb_check(epoch, lengths, h) for run, h in histories.items()}
    tests = [q for spec in args.test_questions for q in load_questions(spec)]
    index = TestIndex(tests) if tests else None

    slices = {name: slice_batches(epoch, a, b) for name, a, b in DEFAULT_SLICES}
    seen_hashes = {info(i)["problem_sha256"] for _, i in slices["seen"]}
    args.out.mkdir(parents=True)
    report = {}
    for name, members in slices.items():
        out_rows, excluded = [], []
        for b, idx in members:
            item = info(idx)
            why = None
            if name != "seen":
                if item["problem_sha256"] in seen_hashes:
                    why = {"kind": "seen_duplicate"}
                elif index is not None:
                    why = index.match(item["problem"], args.containment)
            if why:
                excluded.append({"dataset_index": idx, "batch": b, **why})
                continue
            row = {"batch": b, **item}
            if name == "seen":
                row = {k: row[k] for k in ("batch", "dataset_index", "parquet_row",
                                           "extra_index", "problem_sha256")}
            out_rows.append(row)
        path = args.out / f"{name}.jsonl"
        with open(path, "w") as fh:
            for row in out_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        first, last = next((a, b) for n, a, b in DEFAULT_SLICES if n == name)
        report[name] = {"batches": [first, last], "problems": len(out_rows),
                        "excluded": len(excluded), "excluded_items": excluded,
                        "instruction_not_stripped": sum(not r.get("instruction_stripped", True)
                                                        for r in out_rows),
                        "ids_sha256": sha256_json([r["dataset_index"] for r in out_rows]),
                        "file_sha256": sha256_file(path)}

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent).stdout.strip()
    manifest = {
        "code": head, "train_file": str(args.train_file), "train_sha256": train_sha,
        "rows": len(rows), "dataset_len": len(kept), "filtered_overlong": len(rows) - len(kept),
        "data_settings": s, "skip_permutations": SKIP_PERMUTATIONS,
        "batches_per_epoch": len(epoch), "order_sha256": sha256_json(order),
        "tokenizer": {"dir": str(args.tokenizer), "backend": tok.backend,
                      "files_sha256": tok.files_sha256(),
                      "fallback_reason": getattr(tok, "fallback_reason", None)},
        "max_prompt_tokens": max(len(x) for x in ids_all),
        "wandb_source": {"bundle": None if str(args.wandb_bundle) == "none"
                         else str(args.wandb_bundle), "api_runs": args.wandb_run,
                         "files": args.wandb_history},
        "wandb_checks": checks, "wandb_config_diffs": config_diffs,
        "test_questions": {"files": args.test_questions, "count": len(tests),
                           "containment": args.containment, "ngram": 8},
        "slices": report,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "slices"}, indent=2))
    print(json.dumps({n: {k: v for k, v in r.items() if k != "excluded_items"}
                      for n, r in report.items()}, indent=2))
    failed = [r for r, c in checks.items() if not c["ok"]]
    bad_cfg = {r: d for r, d in config_diffs.items() if d}
    if not checks or failed or bad_cfg:
        print(f"ORDER CHECK FAILED: no history given={not checks}, wandb mismatch {failed}, "
              f"config differences {bad_cfg}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
