"""Pinned evaluation inputs. Read local HF cache first, download missing files on the GPU host."""
import hashlib
import json
import os
from pathlib import Path

from rltt_baseline.entropy_control import NUM_QUESTIONS

MODEL = "ByteDance/Ouro-1.4B-Thinking"
REVISION = "3aaa2224253a92ca45cf2e3d427c360e1ef9c93d"
SOURCES = {
    "aime24": ("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103",
               "test-00000-of-00001.parquet",
               "2602156eb2a0ab64393dc46617a3bfee3451ae3c985a7ea6ac2b55436e094a38"),
    "aime25": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", "test.jsonl",
               "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331"),
    "hmmt_feb25": ("MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1",
                   "data/train-00000-of-00001.parquet",
                   "ccca64d248b89dc0765e40b893fe4ebeab242226a4336027d95d256886a3d5f2"),
    "hmmt_nov25": ("MathArena/hmmt_nov_2025", "118dbfb45c4c9467c672268ed55166642897aa46",
                   "data/train-00000-of-00001.parquet",
                   "87ef3faaae0367b51bfa966d948106a507f39058a197e311f74fa5a65c8fe552"),
}


def questions(dataset):
    repo, revision, filename, digest = SOURCES[dataset]
    home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    cache = Path(os.getenv("HF_HUB_CACHE", home / "hub"))
    src = cache / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision / filename
    if not src.exists():
        from huggingface_hub import hf_hub_download

        src = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
    if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{dataset}: unexpected file digest {src}")
    import sys

    from rltt_baseline.eval_loopcd import load_rows
    from rltt_baseline.paths import rltt_source_dir
    sys.path.insert(0, str(rltt_source_dir()))
    from math_utils import rl_get_gold_answer

    rows = load_rows(src)
    result = [{"problem": r["problem"].strip(), "gold": str(rl_get_gold_answer(r)).strip()}
              for r in rows]
    if (len(result) != NUM_QUESTIONS or len({r["problem"] for r in result}) != NUM_QUESTIONS
            or any(not r["problem"] or r["gold"] in ("", "None") for r in result)):
        raise ValueError(f"{dataset}: incomplete or duplicate questions")
    return result


def check_model(directory):
    cfg = json.loads((directory / "config.json").read_text())
    if (cfg.get("model_type"), cfg.get("num_hidden_layers"), cfg.get("total_ut_steps")) != (
            "ouro", 24, 4):
        raise ValueError("Expected 24-layer, 4-loop Ouro-1.4B")
    if not any(directory.glob("*.safetensors")):
        raise FileNotFoundError(f"No model weights in {directory}")
