"""Replay the training sampler (seed 42) and write the unseen-problem slices (E0c).

Training draws 64 prompts per step from verl's ``create_rl_sampler`` (``data.seed`` = 42) over the
dataset of ``create_rl_dataset`` (after verl's own filtering), with ``drop_last``. Batch b
(1-based) of the first epoch is ``order[(b - 1) * 64 : b * 64]``; every 1.4B run used steps
1-100, so batches 101-229 are unseen. This script rebuilds that order with verl's own functions
and the run's resolved config, checks it against the runs' wandb ``prompt_length/mean`` (the mean
prompt length of each step's batch), and writes the slices of the plan
(``experiment_method/merged-loop-rl/02_experiment_plan.md``):

    seen 1-100 (ids only), health 131-165, c2extra 166-197, dev 198-229

Problems of the unseen slices whose normalised text equals a seen problem's, or that overlap a
test question (exact normalised match, or >= ``--containment`` of their word 8-grams found in
the test questions), are excluded and listed in the manifest.

    python -m looprl_method.offline.dev_manifest \\
        --resolved <run output>/rltt_baseline_resolved.json \\
        --wandb-run tpw90n1q --wandb-run cf9pywf1 \\
        --test-questions <eval root>/base/data/questions.jsonl --out out/dev_manifest

``--wandb-run ID`` reads the run's ``prompt_length/mean`` history from the wandb API (entity and
project from the resolved config's ``wandb`` section; ``WANDB_API_KEY`` from the environment or
``env.local``, as the launcher). ``--wandb-history RUN=PATH`` reads a saved history instead (a
JSON list of rows with ``_step`` and ``prompt_length/mean``).

``--resolved`` (preferred) is the run's own resolved config, which carries ``native_verl_config``
(verl 0.9.1); ``--config`` instead runs ``rltt_baseline.launch --dry-run`` on that config with
the current environment. Runs on the training machine (verl, the tokenizer of the model
directory). ``--out`` must not exist.

Each slice file ``<name>.jsonl`` has per problem: ``dataset_index`` (position in verl's
dataset), ``extra_index`` (``extra_info.index``), ``batch``, ``problem`` (the user message
without the training instruction suffix; ``rltt_baseline.eval_loopcd --problem-key problem``),
``answer`` (``reward_model.ground_truth``), ``messages`` and ``prompt_ids`` (the training
prompt's token ids: what the policy saw), ``problem_sha256``.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

INSTRUCTION_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
DEFAULT_SLICES = (("seen", 1, 100), ("health", 131, 165), ("c2extra", 166, 197),
                  ("dev", 198, 229))
QUESTION_KEYS = ("problem", "question", "prompt")
_LATEX_SPACING = re.compile(r"\\[,;:!]|\\left|\\right|\\displaystyle|\\quad|\\qquad|~")


# ----------------------------------------------------------------- pure helpers (CPU-tested)
def batches(order: Sequence[int], batch_size: int) -> List[List[int]]:
    """The first epoch's batches (drop_last)."""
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
        qid = str(row.get("id", row.get("unique_id", f"{Path(path).stem}:{i}")))
        out.append((qid, row[k]))
    return out


def _read_rows(path: Path) -> List[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------- training-machine part
def resolved_config(args) -> Tuple[dict, str]:
    if args.resolved:
        data = json.loads(Path(args.resolved).read_text())
        source = str(Path(args.resolved).resolve())
    else:
        cmd = [sys.executable, "-m", "rltt_baseline.launch", "--config", args.config,
               "--dry-run", *args.overrides]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        data = json.loads(out[out.index("{"):])
        source = "dry-run: " + " ".join(cmd[1:])
    native = data.get("native_verl_config")
    if not native:
        raise SystemExit("no native_verl_config (verl 0.9.1 path); give the run's resolved json")
    return native, source, (data.get("config") or {}).get("wandb") or {}


def wandb_history(run_id: str, wandb_cfg: Mapping) -> List[dict]:
    """``_step`` and ``prompt_length/mean`` of a run, from the wandb API."""
    import os

    import wandb

    from rltt_baseline.config import env_file_path, load_env_file
    from rltt_baseline.paths import SRC_DIR

    load_env_file(env_file_path(os.environ, SRC_DIR), os.environ)  # existing variables win
    project, entity = wandb_cfg.get("project") or "looprl-ouro", wandb_cfg.get("entity")
    path = f"{entity}/{project}/{run_id}" if entity else f"{project}/{run_id}"
    run = wandb.Api().run(path)
    return [dict(r) for r in run.scan_history(keys=["_step", "prompt_length/mean"])]


def build_order(native: dict):
    """verl's dataset, the sampler's first-epoch order (two ways) and the tokenizer."""
    from omegaconf import OmegaConf
    from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
    from verl.utils.config import omega_conf_to_dataclass

    cfg = OmegaConf.create(native)
    model = omega_conf_to_dataclass(cfg.actor_rollout_ref.model)
    train = create_rl_dataset(cfg.data.train_files, cfg.data, model.tokenizer, model.processor,
                              is_train=True, max_samples=cfg.data.get("train_max_samples", -1))
    batch_size = int(cfg.data.get("gen_batch_size", cfg.data.train_batch_size))
    by_sampler = [int(i) for i in iter(create_rl_sampler(cfg.data, train))]
    try:  # the trainer's StatefulDataLoader over the same kind of sampler (order only)
        from torchdata.stateful_dataloader import StatefulDataLoader

        loader = StatefulDataLoader(list(range(len(train))), batch_size=batch_size,
                                    sampler=create_rl_sampler(cfg.data, train), drop_last=True,
                                    num_workers=0, collate_fn=list)
        by_loader = [int(i) for batch in loader for i in batch]
    except ImportError:
        by_loader = None
    return cfg, model.tokenizer, train, batch_size, by_sampler, by_loader


def row_of(train, idx: int) -> dict:
    frame = getattr(train, "dataframe", None)
    if frame is None:
        raise AttributeError("verl dataset has no .dataframe; adapt row_of to this verl version")
    return frame[int(idx)]


def prompt_ids(tokenizer, messages, template_kwargs) -> List[int]:
    """verl RLHFDataset's tokenisation: chat template (text), then encode without specials."""
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                         **template_kwargs)
    return tokenizer.encode(text, add_special_tokens=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--resolved", help="<run output>/rltt_baseline_resolved.json")
    src.add_argument("--config", help="configs/*.yaml (runs the launcher's dry-run)")
    parser.add_argument("--wandb-run", action="append", default=[], metavar="ID",
                        help="wandb run id; history read from the wandb API (repeatable)")
    parser.add_argument("--wandb-history", action="append", default=[], metavar="RUN=PATH",
                        help="saved list of rows with _step and prompt_length/mean (repeatable)")
    parser.add_argument("--test-questions", action="append", default=[], metavar="PATH[:KEY]")
    parser.add_argument("--containment", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("overrides", nargs="*", help="dot-list overrides for --config")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    native, source, wandb_cfg = resolved_config(args)
    cfg, tok, train, batch_size, order, order_loader = build_order(native)
    epoch = batches(order, batch_size)
    template_kwargs = dict(cfg.data.get("apply_chat_template_kwargs") or {})

    cache: Dict[int, dict] = {}

    def info(idx: int) -> dict:
        if idx not in cache:
            row = row_of(train, idx)
            messages = [dict(m) for m in row["prompt"]]
            problem, stripped = strip_instruction(messages[-1]["content"])
            ids = prompt_ids(tok, messages, template_kwargs)
            cache[idx] = {"dataset_index": idx,
                          "extra_index": (row.get("extra_info") or {}).get("index"),
                          "problem": problem, "instruction_stripped": stripped,
                          "answer": (row.get("reward_model") or {}).get("ground_truth"),
                          "messages": messages, "prompt_ids": ids,
                          "problem_sha256": text_hash(problem)}
        return cache[idx]

    slices = {name: slice_batches(epoch, a, b) for name, a, b in DEFAULT_SLICES}
    seen_hashes = {info(i)["problem_sha256"] for _, i in slices["seen"]}
    histories = {run: wandb_history(run, wandb_cfg) for run in args.wandb_run}
    for spec in args.wandb_history:
        run, _, path = spec.partition("=")
        histories[run] = json.loads(Path(path).read_text())
    lengths = {i: len(info(i)["prompt_ids"]) for b in epoch[:100] for i in b}
    checks = {run: wandb_check(epoch, lengths, history) for run, history in histories.items()}
    if not checks:
        print("WARNING: no wandb history given; the replayed order is not checked", flush=True)
    tests = [q for spec in args.test_questions for q in load_questions(spec)]
    index = TestIndex(tests) if tests else None

    args.out.mkdir(parents=True)
    report = {}
    for name, members in slices.items():
        rows, excluded = [], []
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
                row = {k: row[k] for k in ("batch", "dataset_index", "extra_index",
                                           "problem_sha256")}
            rows.append(row)
        path = args.out / f"{name}.jsonl"
        with open(path, "w") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        first, last = next((a, b) for n, a, b in DEFAULT_SLICES if n == name)
        report[name] = {"batches": [first, last], "problems": len(rows),
                        "excluded": len(excluded), "excluded_items": excluded,
                        "instruction_not_stripped": sum(not r.get("instruction_stripped", True)
                                                        for r in rows),
                        "ids_sha256": sha256_json([r["dataset_index"] for r in rows]),
                        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    files = cfg.data.train_files
    train_files = [str(files)] if isinstance(files, str) else [str(f) for f in files]
    manifest = {
        "source": source, "code": head.strip(),
        "train_files": train_files, "data_seed": cfg.data.get("seed"),
        "dataset_len": len(train), "batch_size": batch_size, "batches_per_epoch": len(epoch),
        "order_sha256": sha256_json(order),
        "order_sampler_equals_dataloader": None if order_loader is None
        else order_loader == order[: len(epoch) * batch_size],
        "chat_template_kwargs": template_kwargs,
        "wandb_checks": checks,
        "test_questions": {"files": args.test_questions, "count": len(tests),
                           "containment": args.containment, "ngram": 8},
        "slices": report,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "slices"}, indent=2))
    print(json.dumps({n: {k: v for k, v in r.items() if k != "excluded_items"}
                      for n, r in report.items()}, indent=2))
    failed = [r for r, c in checks.items() if not c["ok"]]
    if not checks or failed or manifest["order_sampler_equals_dataloader"] is False:
        print(f"ORDER CHECK FAILED: wandb {failed}, "
              f"sampler==dataloader {manifest['order_sampler_equals_dataloader']}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
