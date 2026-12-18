"""Per-token advantage audit (rltt_baseline.advantage_audit): arrays, file, trainer hook, config."""
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rltt_baseline import advantage_audit as aa
from rltt_baseline import config as rcfg
from rltt_baseline import paths

ENV = {"LOOPRL_OURO_DIR": "/models/ouro", "LOOPRL_MODEL_DIR": "/models/rltt",
       "LOOPRL_TRAIN_FILE": "/data/train.parquet",
       "LOOPRL_TRAIN_FILE_2P6B": "/data/train_8417.parquet",
       "LOOPRL_MATH500_JSONL": "/data/math500.jsonl",
       "LOOPRL_OUTPUT_DIR": "/out"}


def _batch(teacher=True, seed=42):
    """Two prompts x 2 rollouts, right-padded responses of lengths 3, 1, 4, 0 (capacity 4)."""
    g = torch.Generator().manual_seed(seed)
    lengths = [3, 1, 4, 0]
    mask = torch.tensor([[1] * n + [0] * (4 - n) for n in lengths], dtype=torch.float32)
    scores = torch.tensor([1.0, 0.0, 1.0, 1.0])
    row_adv = torch.tensor([0.7071, -0.7071, 0.0, 0.0])
    token_scores = torch.zeros(4, 4)
    for i, n in enumerate(lengths):
        token_scores[i, max(n - 1, 0)] = scores[i]
    tensors = {
        "responses": torch.randint(0, 1000, (4, 4), generator=g),
        "response_mask": mask,
        "advantages": row_adv[:, None] * mask,          # verl: scores.unsqueeze(-1) * mask
        "old_log_probs": -torch.rand(4, 4, generator=g) * 3 * mask,
        "token_level_scores": token_scores,
    }
    if teacher:
        tensors["teacher_log_probs"] = -torch.rand(4, 4, generator=g) * 3 * mask
    return tensors, np.array(["u0", "u0", "u1", "u1"], dtype=object)


def test_extract_flattens_rows_in_order_and_combines_the_terms():
    tensors, uids = _batch()
    out = aa.extract(tensors, uids, max_response_length=4, rl_coef=1.0, kd_coef=0.05)
    assert out["offsets"].tolist() == [0, 3, 4, 8, 8]
    assert out["response_length"].tolist() == [3, 1, 4, 0]
    assert out["truncated"].tolist() == [False, False, True, False]
    assert out["correct"].tolist() == [True, False, True, True]
    assert out["uid"].tolist() == ["u0", "u0", "u1", "u1"]
    mask = tensors["response_mask"].bool()
    for name, key in (("token_id", "responses"), ("advantage", "advantages"),
                      ("student_log_prob", "old_log_probs"),
                      ("teacher_log_prob", "teacher_log_probs")):
        expected = np.concatenate([tensors[key][i][mask[i]].numpy() for i in range(4)])
        np.testing.assert_allclose(out[name], expected, rtol=0, atol=1e-6)
    r = out["teacher_log_prob"] - out["student_log_prob"]
    np.testing.assert_allclose(out["r"], r, atol=1e-7)
    np.testing.assert_allclose(out["coef"], out["advantage"] + 0.05 * r, atol=1e-7)
    np.testing.assert_allclose(out["row_advantage"], [0.7071, -0.7071, 0.0, 0.0], atol=1e-6)
    assert out["row_advantage_spread"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert out["token_id"].dtype == np.int32 and out["coef"].dtype == np.float32


def test_extract_coef_follows_the_coefficients():
    tensors, uids = _batch()
    pure = aa.extract(tensors, uids, max_response_length=4, rl_coef=0.0, kd_coef=1.0)
    np.testing.assert_allclose(pure["coef"], pure["r"], atol=1e-7)


def test_extract_without_a_teacher_keeps_the_advantage_only():
    tensors, uids = _batch(teacher=False)
    out = aa.extract(tensors, uids, max_response_length=4)
    assert not set(aa.TEACHER_ARRAYS) & set(out)
    assert set(aa.TOKEN_ARRAYS + aa.ROW_ARRAYS) <= set(out)


def test_extract_records_a_token_level_advantage():
    tensors, uids = _batch()
    tensors["advantages"] = tensors["advantages"].clone()
    tensors["advantages"][0, 1] += 0.5
    out = aa.extract(tensors, uids, max_response_length=4, kd_coef=0.05)
    assert out["row_advantage_spread"][0] == pytest.approx(0.5)


@pytest.mark.parametrize("missing", ["advantages", "teacher_log_probs"])
def test_extract_refuses_missing_tensors(missing):
    tensors, uids = _batch()
    del tensors[missing]
    with pytest.raises(KeyError, match=missing):
        aa.extract(tensors, uids, max_response_length=4, kd_coef=0.05)


def test_extract_refuses_misaligned_tensors():
    tensors, uids = _batch()
    tensors["teacher_log_probs"] = tensors["teacher_log_probs"][:, :3]
    with pytest.raises(ValueError, match="teacher_log_probs"):
        aa.extract(tensors, uids, max_response_length=4, kd_coef=0.05)


def test_write_and_read_round_trip_and_never_overwrite(tmp_path):
    tensors, uids = _batch()
    arrays = aa.extract(tensors, uids, max_response_length=4, kd_coef=0.05)
    meta = {"step": 3, "method": "opd", "has_teacher": True, "rl_coef": 1.0, "kd_coef": 0.05,
            "estimator": "k2", "teacher": "refresh", "omega": 0.5}
    size, stale = aa.write_step(str(tmp_path), 3, arrays, meta)
    assert size > 0 and stale is None
    data = aa.read_step(str(tmp_path / "step_000003.npz"))
    for name, value in arrays.items():
        np.testing.assert_array_equal(data[name], value)
    assert float(data["kd_coef"]) == 0.05 and str(data["teacher"]) == "refresh"
    # a second execution of the step (after a resume) replaces it and keeps the earlier file
    _, stale = aa.write_step(str(tmp_path), 3, {"advantage": np.zeros(1, np.float32)},
                             {**meta, "has_teacher": False})
    assert stale is not None and ".stale-" in stale
    assert aa.read_step(str(tmp_path / "step_000003.npz"))["advantage"].size == 1
    assert aa.read_step(stale)["advantage"].size == 8
    assert not list(tmp_path.glob("*.partial*"))
    line = aa.summary(stale)
    assert '"tokens": 8' in line and "rms_beta_r" in line


def test_summary_of_an_empty_step(tmp_path):
    arrays = {name: np.zeros(0, np.float32) for name in ("advantage", "r", "coef")}
    aa.write_step(str(tmp_path), 1, arrays, {"step": 1, "has_teacher": True, "kd_coef": 0.05})
    assert "NaN" not in aa.summary(str(tmp_path / "step_000001.npz"))


def test_extract_reads_bfloat16_tensors():
    tensors, uids = _batch()
    for name in ("advantages", "old_log_probs", "teacher_log_probs"):
        tensors[name] = tensors[name].to(torch.bfloat16)
    out = aa.extract(tensors, uids, max_response_length=4, kd_coef=0.05)
    assert out["r"].dtype == np.float32 and np.isfinite(out["coef"]).all()


def test_extract_refuses_bad_scores():
    tensors, uids = _batch()
    tensors["token_level_scores"] = tensors["token_level_scores"].sum(-1)
    with pytest.raises(ValueError, match="token_level_scores"):
        aa.extract(tensors, uids, max_response_length=4, kd_coef=0.05)


@pytest.mark.parametrize("estimator,rl_coef,kd_coef", [("k2", 1.0, 0.05), ("k2", 0.0, 0.05),
                                                       ("k2", 0.0, 1.0), ("sampled", 1.0, 0.05),
                                                       ("sampled", 0.0, 1.0)])
def test_coef_is_the_loss_gradient_coefficient(estimator, rl_coef, kd_coef):
    """With one update per step (log P = log P_old, ratio 1) the OPD loss's gradient on each
    response token's log-prob is -w_ij * coef_ij, w_ij the aggregation weight (token-mean: 1/N)."""
    from looprl_method import opd
    tensors, uids = _batch()
    settings = opd.OPDSettings.from_mapping({"enabled": True, "estimator": estimator,
                                             "rl_coef": rl_coef, "kd_coef": kd_coef})
    mask = tensors["response_mask"]
    log_prob = tensors["old_log_probs"].clone().requires_grad_(True)
    loss, _ = opd.opd_loss(settings, log_prob, tensors["old_log_probs"], mask, 0.2,
                           advantages=tensors["advantages"],
                           teacher_log_prob=tensors["teacher_log_probs"],
                           loss_agg_mode="token-mean")
    (grad,) = torch.autograd.grad(loss, log_prob)
    coef = aa.extract(tensors, uids, max_response_length=4, rl_coef=rl_coef,
                      kd_coef=kd_coef)["coef"]
    np.testing.assert_allclose(-grad[mask.bool()].numpy() * mask.sum().item(), coef,
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("step,n,audited", [(1, 1, True), (2, 1, True), (1, 10, True),
                                            (10, 10, False), (11, 10, True), (0, 1, False)])
def test_audited_steps(step, n, audited):
    assert aa.is_audited_step(step, n) is audited


@pytest.mark.parametrize("looprl,expected", [
    ({"method": "opd", "opd": {"enabled": True, "estimator": "k2", "rl_coef": 1.0,
                               "kd_coef": 0.05, "teacher": "refresh",
                               "refresh_threshold": 0.025}},
     {"rl_coef": 1.0, "kd_coef": 0.05, "estimator": "k2", "teacher": "refresh", "omega": 0.5}),
    ({"method": "opd", "opd": {"enabled": True, "estimator": "sampled"}},
     {"rl_coef": 0.0, "kd_coef": 1.0, "estimator": "sampled", "teacher": "frozen",
      "omega": 0.5}),
    ({"method": "opd", "opd": {"enabled": True, "estimator": "full"}}, None),
    ({"method": "grpo"}, None),
    ({"method": "plc", "plc": {"enabled": True}}, None),
])
def test_opd_coefficients(looprl, expected):
    assert aa.opd_coefficients(looprl) == expected


# ---------- the trainer hook (verl09_launcher.LoopRLTrainer) ----------

class _BaseTrainer:
    def __init__(self):
        self.updated = []

    def _update_actor(self, batch):
        self.updated.append(batch)
        return SimpleNamespace(meta_info={"metrics": {"actor/pg_loss": [0.1]}})


class _Trainer(aa.AdvantageAuditTrainerMixin, _BaseTrainer):
    def __init__(self, config):
        super().__init__()
        self.config, self.global_steps = config, 1


def _config(tmp_path, audit=True, every=1, method="opd"):
    looprl = {"method": method,
              "opd": {"enabled": True, "estimator": "k2", "rl_coef": 1.0, "kd_coef": 0.05},
              "advantage_audit": ({"every_n_steps": every, "dir": str(tmp_path / "aa")}
                                  if audit else None)}
    return OmegaConf.create({"actor_rollout_ref": {"looprl": looprl},
                             "data": {"max_response_length": 4}})


def _dataproto(teacher=True):
    tensors, uids = _batch(teacher)
    return SimpleNamespace(batch=tensors, non_tensor_batch={"uid": uids})


def test_trainer_hook_writes_audited_steps_and_reports_metrics(tmp_path):
    trainer = _Trainer(_config(tmp_path, every=2))
    outputs = {}
    for step in (1, 2, 3):
        trainer.global_steps = step
        batch = _dataproto()
        outputs[step] = trainer._update_actor(batch).meta_info["metrics"]
        assert trainer.updated[-1] is batch
    assert sorted(p.name for p in (tmp_path / "aa").iterdir()) == ["step_000001.npz",
                                                                   "step_000003.npz"]
    assert outputs[1]["advantage_audit/tokens"] == [8.0]
    assert outputs[1]["actor/pg_loss"] == [0.1]
    assert outputs[2] == {"actor/pg_loss": [0.1]}
    data = aa.read_step(str(tmp_path / "aa" / "step_000003.npz"))
    assert int(data["step"]) == 3 and bool(data["has_teacher"])
    np.testing.assert_allclose(data["coef"], data["advantage"] + 0.05 * data["r"], atol=1e-7)


def test_trainer_hook_without_a_teacher(tmp_path):
    trainer = _Trainer(_config(tmp_path, method="grpo"))
    trainer._update_actor(_dataproto(teacher=False))
    data = aa.read_step(str(tmp_path / "aa" / "step_000001.npz"))
    assert not bool(data["has_teacher"]) and "r" not in data
    assert np.isnan(float(data["kd_coef"]))


def test_trainer_hook_skips_a_failed_update(tmp_path):
    class _Failing(_BaseTrainer):
        def _update_actor(self, batch):
            raise RuntimeError("update failed")

    class _T(aa.AdvantageAuditTrainerMixin, _Failing):
        def __init__(self, config):
            super().__init__()
            self.config, self.global_steps = config, 1

    with pytest.raises(RuntimeError, match="update failed"):
        _T(_config(tmp_path))._update_actor(_dataproto())
    assert not (tmp_path / "aa").exists()


def test_trainer_hook_survives_a_failing_write(tmp_path, monkeypatch, capsys):
    def no_space(path, **arrays):
        open(path, "w").close()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(aa.np, "savez", no_space)
    trainer = _Trainer(_config(tmp_path))
    out = trainer._update_actor(_dataproto())
    assert out.meta_info["metrics"]["advantage_audit/error"] == [1.0]
    assert not list((tmp_path / "aa").glob("*.partial*"))
    assert "No space" in capsys.readouterr().out


def test_trainer_hook_survives_an_unwritable_directory(tmp_path, capsys):
    blocker = tmp_path / "aa"
    blocker.write_text("a file where the directory should be")
    out = _Trainer(_config(tmp_path))._update_actor(_dataproto())
    assert out.meta_info["metrics"]["advantage_audit/error"] == [1.0]
    assert "advantage_audit: step 1 failed" in capsys.readouterr().out


def test_trainer_hook_survives_a_broken_config(tmp_path, capsys):
    config = _config(tmp_path)
    del config.data["max_response_length"]
    out = _Trainer(config)._update_actor(_dataproto())
    assert out.meta_info["metrics"]["advantage_audit/error"] == [1.0]
    assert out.meta_info["metrics"]["actor/pg_loss"] == [0.1]


def test_trainer_hook_reads_a_struct_config(tmp_path):
    config = _config(tmp_path)
    OmegaConf.set_struct(config, True)
    out = _Trainer(config)._update_actor(_dataproto())
    assert out.meta_info["metrics"]["advantage_audit/tokens"] == [8.0]


def test_trainer_hook_failure_does_not_stop_training(tmp_path, capsys):
    trainer = _Trainer(_config(tmp_path))
    out = trainer._update_actor(_dataproto(teacher=False))   # OPD k2 without teacher log-probs
    assert out.meta_info["metrics"]["advantage_audit/error"] == [1.0]
    assert len(trainer.updated) == 1
    assert "teacher_log_probs" in (tmp_path / "aa" / "error_step_000001.txt").read_text()
    assert "advantage_audit" in capsys.readouterr().out


def test_trainer_hook_off_passes_through(tmp_path):
    trainer = _Trainer(_config(tmp_path, audit=False))
    assert trainer._update_actor(_dataproto()).meta_info["metrics"] == {"actor/pg_loss": [0.1]}
    assert not (tmp_path / "aa").exists()


def test_trainer_hook_chains_with_the_refresh_hook(tmp_path):
    from looprl_method.refresh import RefreshTrainerMixin

    class _Both(aa.AdvantageAuditTrainerMixin, RefreshTrainerMixin, _BaseTrainer):
        def __init__(self, config):
            _BaseTrainer.__init__(self)
            self.config, self.global_steps = config, 1

    config = _config(tmp_path)
    config.trainer = {"default_local_dir": str(tmp_path)}
    trainer = _Both(config)
    trainer._looprl_refresh_metrics = {"opd_refresh/kl_k1": 0.04}
    metrics = trainer._update_actor(_dataproto()).meta_info["metrics"]
    assert metrics["opd_refresh/kl_k1"] == [0.04] and metrics["advantage_audit/tokens"] == [8.0]


# ---------- config ----------

@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


def _args():
    return types.SimpleNamespace(no_lora=True, output_dir="/out/run")


@pytest.mark.parametrize("name", sorted(p.name for p in paths.config_file(
    "grpo_baseline_8gpu.yaml").parent.glob("*.yaml")))
def test_advantage_audit_is_on_in_every_config(env, name):
    cfg = rcfg.load_config(str(paths.config_file(name)))
    assert rcfg.advantage_audit_settings(cfg, _args()) == {
        "every_n_steps": 1, "dir": "/out/run/advantage_audit"}


def test_advantage_audit_off_and_defaults(env):
    path = str(paths.config_file("grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml"))
    off = rcfg.load_config(path, ["audit.advantage_tokens.enabled=false"])
    assert rcfg.advantage_audit_settings(off, _args()) is None
    sparse = rcfg.load_config(path, ["audit.advantage_tokens={enabled: true, every_n_steps: 5}"])
    assert rcfg.advantage_audit_settings(sparse, _args())["every_n_steps"] == 5


def test_native_config_keeps_the_driver_setting(monkeypatch):
    import sys
    from argparse import Namespace
    from contextlib import nullcontext

    from rltt_baseline.verl09_launcher import build_native_config
    monkeypatch.setitem(sys.modules, "hydra", SimpleNamespace(
        initialize_config_dir=lambda **kw: nullcontext(),
        compose=lambda **kw: OmegaConf.create({"trainer": {}, "actor_rollout_ref": {}})))
    setting = {"every_n_steps": 1, "dir": "/out/run/advantage_audit"}
    for value in (setting, None):
        cfg = build_native_config(
            {"data": {"val_files": ["val.parquet"]},
             "actor_rollout_ref": {"looprl": {"method": "opd", "advantage_audit": value}}},
            Namespace(train_file="train.parquet"), "/tmp")
        got = cfg.actor_rollout_ref.looprl.advantage_audit
        assert (OmegaConf.to_container(got) if got is not None else None) == value


@pytest.mark.parametrize("override,error", [
    ("audit.advantage_tokens=false", TypeError),
    ("audit.advantage_tokens.every=1", KeyError),
    ("audit.advantage_tokens.every_n_steps=0", ValueError),
    ("audit.advantage_tokens.enabled=1", TypeError),
])
def test_bad_advantage_audit_settings_are_refused(env, override, error):
    with pytest.raises(error):
        rcfg.load_config(str(paths.config_file("grpo_baseline_8gpu.yaml")), [override])
