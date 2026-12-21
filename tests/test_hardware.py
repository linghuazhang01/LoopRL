"""Hardware profiles (rltt_baseline.hardware): H800 memory settings and their launcher wiring."""

import json
import sys
from pathlib import Path

import pytest

from rltt_baseline import config as rcfg
from rltt_baseline import hardware, paths

# Native verl 0.9.1 requires an explicit validation parquet even for config-only dry runs.
VAL_FILE = "verl_overrides.data.val_files=[math500.parquet]"

CONFIG_DIR = paths.config_file("grpo_baseline_1p4b_8gpu.yaml").parent
TRAINING_CONFIGS = sorted(CONFIG_DIR.glob("*_8gpu.yaml")) + [CONFIG_DIR / "rltt_baseline.yaml"]
ENV = {
    "LOOPRL_OURO_DIR": "/models/Ouro-1.4B-Thinking",
    "LOOPRL_MODEL_DIR": "/models/Ouro-1.4B-Thinking-RLTT",
    "LOOPRL_TRAIN_FILE": "/data/deepmath_level6.parquet",
    "LOOPRL_TRAIN_FILE_2P6B": "/data/train_8417.parquet",
    "LOOPRL_MATH500_JSONL": "/data/math500.jsonl",
    "LOOPRL_OUTPUT_DIR": "/out/hw",
    "LOOPRL_ENV_FILE": "/nonexistent/env.local",  # never read a real env.local in tests
}
H800 = {
    "free_cache_engine": True,
    "rltt_logprob_checkpoint": True,
    "ppo_max_token_len": 18432,
    "log_prob_max_token_len": 18432,
    "vllm_gpu_memory_utilization": 0.85,  # user 2026-12-18 (was 0.7)
    "actor_param_offload": True,  # user 2026-12-21
}


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    # set then delete, so monkeypatch restores "unset" even after the launcher's env.local
    # loader writes LOOPRL_HARDWARE straight into os.environ
    monkeypatch.setenv("LOOPRL_HARDWARE", "")
    monkeypatch.delenv("LOOPRL_HARDWARE")
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "PYTHONPATH"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(hardware, "query_gpus", lambda: None)


def _h800_values(cfg):
    ar = cfg.verl_overrides.actor_rollout_ref
    return {
        "free_cache_engine": ar.rollout.free_cache_engine,
        "rltt_logprob_checkpoint": ar.model.override_config.rltt_logprob_checkpoint,
        "ppo_max_token_len": cfg.args.ppo_max_token_len,
        "log_prob_max_token_len": cfg.args.log_prob_max_token_len,
        "vllm_gpu_memory_utilization": cfg.args.vllm_gpu_memory_utilization,
        "actor_param_offload": ar.actor.fsdp_config.param_offload,
    }


def _drop_empty_dicts(d):
    for key in list(d):
        if isinstance(d[key], dict):
            _drop_empty_dicts(d[key])
            if not d[key]:
                del d[key]


def test_default_profile_changes_nothing():
    assert hardware.profile_overrides("default") == []


def test_unknown_profile_is_refused():
    with pytest.raises(SystemExit, match="unknown hardware profile"):
        hardware.profile_overrides("a100")


@pytest.mark.parametrize("config", TRAINING_CONFIGS, ids=lambda p: p.name)
def test_h800_profile_sets_the_memory_settings_and_nothing_else(env, config):
    base = rcfg.load_config(str(config))
    h800 = rcfg.load_config(str(config), hardware.profile_overrides("h800"))
    assert _h800_values(h800) == H800
    # only the six profile keys differ from the config as written
    from omegaconf import OmegaConf

    a = OmegaConf.to_container(base, resolve=True)
    b = OmegaConf.to_container(h800, resolve=True)
    for key in ("ppo_max_token_len", "log_prob_max_token_len", "vllm_gpu_memory_utilization"):
        a["args"].pop(key), b["args"].pop(key)
    b["verl_overrides"]["actor_rollout_ref"]["rollout"].pop("free_cache_engine")
    b["verl_overrides"]["actor_rollout_ref"]["model"]["override_config"].pop(
        "rltt_logprob_checkpoint")
    fsdp = b["verl_overrides"]["actor_rollout_ref"]["actor"].pop("fsdp_config")
    assert fsdp == {"param_offload": True}  # no config writes actor.fsdp_config itself
    _drop_empty_dicts(b)
    _drop_empty_dicts(a)
    assert a == b
    # every row still fits one micro-batch: prompt + completion <= the token budget
    row = h800.args.max_prompt_length + h800.args.max_completion_length
    assert row <= h800.args.ppo_max_token_len and row <= h800.args.log_prob_max_token_len


def test_config_files_keep_vllm_share_0_5(env):
    # the files stay at 0.5: on the default profile vLLM does not sleep during training
    for config in TRAINING_CONFIGS:
        assert rcfg.load_config(str(config)).args.vllm_gpu_memory_utilization == 0.5, config.name


def test_command_line_override_beats_the_profile(env):
    cfg = rcfg.load_config(str(TRAINING_CONFIGS[0]), hardware.profile_overrides("h800")
                           + ["args.vllm_gpu_memory_utilization=0.6"])
    assert cfg.args.vllm_gpu_memory_utilization == 0.6


def test_report_notes_follow_the_resolved_budget_and_warn_on_small_gpus():
    gpus = [{"name": "NVIDIA H800", "driver": "550.54.15", "memory_mib": 81559,
             "compute_cap": "9.0"}]
    report = hardware.hardware_report("default", True, gpus, 32768, 32768)
    assert report["overrides"] == [] and report["notes"] == []
    assert "--hardware h800" in report["warnings"][0]
    # vendor RLTT loss: the budget change is a change of the objective
    report = hardware.hardware_report("h800", False, gpus, 18432, 32768)
    assert report["warnings"] == []
    assert any("re-weights" in n for n in report["notes"])
    assert any("per micro-batch" in n for n in report["notes"])
    # row-normalized loss: only the diagnostics note
    notes = hardware.hardware_report("h800", True, gpus, 18432, 32768)["notes"]
    assert any("per micro-batch" in n for n in notes) and not any("re-weights" in n for n in notes)
    # the profile with the budget set back on the command line: nothing to note for RLTT
    notes = hardware.hardware_report("h800", False, gpus, 32768, 32768)["notes"]
    assert not any("re-weights" in n or "per micro-batch" in n for n in notes)
    # the default profile with a smaller budget from the command line: noted as well
    notes = hardware.hardware_report("default", False, None, 18432, 32768)["notes"]
    assert any("re-weights" in n for n in notes)
    big = [{**gpus[0], "name": "NVIDIA B200", "memory_mib": 183359}]
    assert hardware.hardware_report("default", True, big, 32768, 32768)["warnings"] == []


def test_query_gpus_parses_nvidia_smi(monkeypatch):
    class Done:
        stdout = "NVIDIA H800, 570.124.06, 81559, 9.0\nNVIDIA H800, 570.124.06, 81559, 9.0\n"

    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: Done())
    gpus = hardware.query_gpus()
    assert len(gpus) == 2 and gpus[0] == {"name": "NVIDIA H800", "driver": "570.124.06",
                                          "memory_mib": 81559, "compute_cap": "9.0"}

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(hardware.subprocess, "run", missing)
    assert hardware.query_gpus() is None


@pytest.mark.parametrize("how", ["flag", "env"])
def test_dry_run_reports_the_profile(env, capsys, monkeypatch, how):
    from rltt_baseline import launch

    monkeypatch.setattr(launch, "query_gpus", lambda: None)
    argv = ["--config", str(paths.config_file("grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml")),
            "--dry-run", VAL_FILE]
    if how == "flag":
        argv.insert(2, "--hardware=h800")
    else:
        monkeypatch.setenv("LOOPRL_HARDWARE", "h800")
    assert launch.main(argv) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["hardware"]["profile"] == "h800"
    assert resolved["hardware"]["overrides"] == hardware.PROFILES["h800"]
    assert resolved["cli_overrides"] == [VAL_FILE]
    assert resolved["vendor_args"]["ppo_max_token_len"] == 18432
    assert resolved["vendor_args"]["log_prob_max_token_len"] == 18432
    assert resolved["vendor_args"]["vllm_gpu_memory_utilization"] == 0.85
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["rollout"]["free_cache_engine"] is True
    assert ar["model"]["override_config"] == {"early_exit_threshold": None,
                                              "rltt_logprob_checkpoint": True}


def test_dry_run_default_profile_is_the_config_as_written(env, capsys, monkeypatch):
    from rltt_baseline import launch

    monkeypatch.setattr(launch, "query_gpus", lambda: None)
    assert launch.main(["--config", str(paths.config_file("grpo_baseline_1p4b_8gpu.yaml")),
                        "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["hardware"] == {"profile": "default", "overrides": [], "gpus": None,
                                    "notes": [], "warnings": []}
    assert resolved["vendor_args"]["ppo_max_token_len"] == 32768
    assert "free_cache_engine" not in resolved["verl_overrides"]["actor_rollout_ref"]["rollout"]


def test_dry_run_reads_the_profile_from_env_local(env, capsys, monkeypatch, tmp_path):
    from rltt_baseline import launch

    env_file = tmp_path / "env.local"
    env_file.write_text("LOOPRL_HARDWARE=h800\n")
    monkeypatch.setenv("LOOPRL_ENV_FILE", str(env_file))
    monkeypatch.setattr(launch, "query_gpus", lambda: None)
    assert launch.main(["--config", str(paths.config_file("rltt_baseline_1p4b_8gpu.yaml")),
                        "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["hardware"]["profile"] == "h800"
    assert any("re-weights" in n for n in resolved["hardware"]["notes"])  # vendor RLTT loss


def test_unknown_profile_in_the_environment_is_refused(env, monkeypatch):
    from rltt_baseline import launch

    monkeypatch.setenv("LOOPRL_HARDWARE", "a100")
    with pytest.raises(SystemExit):
        launch.main(["--config", str(TRAINING_CONFIGS[0]), "--dry-run", VAL_FILE])


def test_requirement_files_pin_the_same_versions_except_the_cuda_build():
    def pins(name):
        lines = (CONFIG_DIR / name).read_text().splitlines()
        out = {}
        for line in lines:
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("--"):
                continue
            if " @ " in line:  # vllm @ <url of the +cu129 wheel>
                pkg, url = line.split(" @ ")
                out[pkg] = url.rsplit("/", 1)[1].split("-")[1].replace("%2B", "+")
            else:
                pkg, _, ver = line.partition("==")
                out[pkg] = ver or line
        return out

    cu130, cu129 = pins("b200.requirements.txt"), pins("h800_cu129.requirements.txt")
    assert cu130.keys() == cu129.keys()
    strip = {k: v.split("+", 1)[0] for k, v in cu130.items()}
    assert strip == {k: v.split("+", 1)[0] for k, v in cu129.items()}
    assert cu130["bitsandbytes"] == "0.49.0"  # AdamW8bit, the version of the H200 lock
    assert {cu129[k].split("+", 1)[1] for k in ("torch", "torchaudio", "torchvision", "vllm")} \
        == {"cu129"}


def test_setup_env_reads_both_requirement_files():
    script = (Path(paths.config_file("b200.requirements.txt")).parents[1] / "scripts"
              / "setup_env.sh").read_text()
    assert "configs/b200.requirements.txt" in script
    assert "configs/h800_cu129.requirements.txt" in script
    assert "--no-build-isolation" in script and "bitsandbytes" in script
