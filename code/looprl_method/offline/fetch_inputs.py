"""Download and verify every input of the offline checks A, R and check 1 (Hugging Face only).

What exists (inventory of 2026-12-05):

- initial model: ``ByteDance/Ouro-1.4B-Thinking`` at 3aaa2224, built into the training model
  dir by ``rltt_baseline.fetch_model`` (that script's SHA256 pins);
- frozen-100 (run tpw90n1q, step 100): ``icemoon28/Ouro-1.4B-Thinking-GRPO-K2-beta005-step100``
  at 81ea0442 (weights SHA256, ``provenance.json`` run id and step);
- GRPO-100 (run cf9pywf1, step 100): ``icemoon28/Ouro-1.4B-Thinking-GRPO-loop4-seqmean-step100``
  at 9790db9b (same checks);
- training data (14,684): ``icemoon28/LoopRL-DeepMath-14684`` at 6e0be984,
  ``data/train.parquet`` (AGENTS.md rule 1 SHA256 and rows);
- test questions (9 benchmarks, 1,637): ``icemoon28/looprl-ouro-1p4b-eval-pass8`` at 9460f8de,
  ``evaluations/base_pass8_16k_seed42/data/questions.jsonl`` (SHA256 of the frozen suite);
- per-step prompt lengths and data configs of the four runs: in the repository
  (``prompt_length_history.json``, saved from wandb).

Not on Hugging Face or wandb: the refresh run's anchors (nlmcfdh5
``opd_refresh/anchor_after_step_*``) and any refresh / online checkpoint; they exist only on the
training machine that ran them (wandb logs no model artifacts). ``scripts/offline_checks.sh``
takes them through ``ANCHOR_DIRS`` when that machine has them.

    python -m looprl_method.offline.fetch_inputs --root <dir> [--model-dir $LOOPRL_MODEL_DIR]

The private repositories need a Hugging Face token (``HF_TOKEN`` in the environment or in
``env.local``, or ``huggingface-cli login``); the script reports only whether one was found.
Writes ``<root>/inputs.json`` with every path, revision and hash; files already downloaded and
verified are not fetched again.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

CHECKPOINTS = {
    "frozen100": {"repo_id": "icemoon28/Ouro-1.4B-Thinking-GRPO-K2-beta005-step100",
                  "revision": "81ea044280b5a283fcffb251a4df526a596f821d", "run_id": "tpw90n1q",
                  "step": 100, "weights_sha256":
                  "8b895ea0083a422a1c0ed435224e4cef44302fa35fd6cbe3c78401f5daffe730"},
    "grpo100": {"repo_id": "icemoon28/Ouro-1.4B-Thinking-GRPO-loop4-seqmean-step100",
                "revision": "9790db9b50c764a5f4f26b828dd5dd0122653b4b", "run_id": "cf9pywf1",
                "step": 100, "weights_sha256":
                "bcebb65f7626406695b98a27e91cf9adbb676d3b288d3482aa0c3b29eda52cb4"},
}
TRAIN = {"repo_id": "icemoon28/LoopRL-DeepMath-14684",
         "revision": "6e0be984159c007d0abd3d717a55617774390907", "file": "data/train.parquet"}
QUESTIONS = {"repo_id": "icemoon28/looprl-ouro-1p4b-eval-pass8",
             "revision": "9460f8defbc0f6a080ec179d88c16f169139e5f0",
             "file": "evaluations/base_pass8_16k_seed42/data/questions.jsonl",
             "sha256": "65f175b98d2b2b284c8706e00d341ecd4462ddfa003ac7a6e65f7cd2f6290a26",
             "rows": 1637}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def require(cond: bool, message: str) -> None:
    if not cond:
        raise SystemExit(f"fetch_inputs: {message}")


def has_loop_hidden_states(model_dir: Path) -> bool:
    path = model_dir / "modeling_ouro.py"
    return path.is_file() and "return_loop_hidden_states" in path.read_text()


def fetch_checkpoint(name: str, spec: dict, root: Path) -> dict:
    from huggingface_hub import snapshot_download

    target = root / "ckpt" / name
    weights = target / "model.safetensors"
    if not (weights.is_file() and sha256_file(weights) == spec["weights_sha256"]):
        snapshot_download(spec["repo_id"], revision=spec["revision"], local_dir=target)
    actual = sha256_file(weights)
    require(actual == spec["weights_sha256"],
            f"{name}: model.safetensors SHA256 {actual} != pinned {spec['weights_sha256']}")
    prov = json.loads((target / "provenance.json").read_text())
    require(prov.get("run_id") == spec["run_id"] and prov.get("step") == spec["step"],
            f"{name}: provenance {prov.get('run_id')} step {prov.get('step')} != "
            f"{spec['run_id']} step {spec['step']}")
    return {**spec, "dir": str(target)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="an existing prepared model dir (LOOPRL_MODEL_DIR); default: build "
                             "one with rltt_baseline.fetch_model under <root>/models")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    from rltt_baseline.config import (
        REQUIRED_TRAIN_ROWS,
        REQUIRED_TRAIN_SHA256,
        env_file_path,
        load_env_file,
    )
    from rltt_baseline.paths import SRC_DIR

    loaded = load_env_file(env_file_path(os.environ, SRC_DIR), os.environ)
    token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if not token:
        try:
            from huggingface_hub import get_token

            token = bool(get_token())
        except ImportError:
            pass
    print(json.dumps({"env_file_loaded_keys": loaded,
                      "hf_token": "found" if token else "missing"}), flush=True)
    require(token, "no Hugging Face token (HF_TOKEN in env.local or huggingface-cli login); the "
                   "checkpoint and data repositories are private")

    # initial model, built exactly as for training
    if args.model_dir is not None:
        model_dir = args.model_dir.resolve()
    else:
        from rltt_baseline import fetch_model

        fetch_model.main(["--out", str(root / "models"), "--model", "1.4B"])
        model_dir = root / "models" / "Ouro-1.4B-Thinking-RLTT"
    require(has_loop_hidden_states(model_dir),
            f"{model_dir}/modeling_ouro.py lacks return_loop_hidden_states; rebuild it with "
            f"rltt_baseline.prepare_model from this commit")

    checkpoints = {name: fetch_checkpoint(name, spec, root) for name, spec in CHECKPOINTS.items()}

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    train = Path(hf_hub_download(TRAIN["repo_id"], TRAIN["file"], repo_type="dataset",
                                 revision=TRAIN["revision"], local_dir=root / "data"))
    train_sha, train_rows = sha256_file(train), pq.read_metadata(train).num_rows
    require(train_sha == REQUIRED_TRAIN_SHA256 and train_rows == REQUIRED_TRAIN_ROWS,
            f"training file {train_sha} / {train_rows} rows != AGENTS.md rule 1")

    questions = Path(hf_hub_download(QUESTIONS["repo_id"], QUESTIONS["file"],
                                     repo_type="dataset", revision=QUESTIONS["revision"],
                                     local_dir=root / "eval"))
    q_sha = sha256_file(questions)
    q_rows = sum(1 for line in open(questions) if line.strip())
    require(q_sha == QUESTIONS["sha256"] and q_rows == QUESTIONS["rows"],
            f"test questions {q_sha} / {q_rows} rows != pinned")

    record = {"model_dir": str(model_dir), "checkpoints": checkpoints,
              "train_file": str(train), "train_sha256": train_sha, "train_rows": train_rows,
              "train_source": TRAIN, "test_questions": str(questions),
              "test_questions_source": QUESTIONS,
              "not_available": "refresh anchors (nlmcfdh5) and refresh / online checkpoints: "
                               "only on the training machine that ran them"}
    (root / "inputs.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
