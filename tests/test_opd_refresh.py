"""Refreshed OPD anchor and sharpened teacher (CPU): the KL rule, its state and resume, the anchor
directory, the sharpened-teacher formula and the settings (2026-12-02)."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from looprl_method import anchor as opd_anchor
from looprl_method import opd
from looprl_method import refresh as opd_refresh
from rltt_baseline.ouro_rltt.rltt_per_loop import extrap_token_stats

# 5-step block means of actor/opd/reverse_kl_k1 on the frozen-anchor run tpw90n1q (wandb, steps
# 1-100; Record.md 2.2)
TPW90N1Q_BLOCKS = [0.0434, 0.0435, 0.0401, 0.0366, 0.0318, 0.0283, 0.0268, 0.0261, 0.0247, 0.0240,
                   0.0233, 0.0227, 0.0230, 0.0223, 0.0218, 0.0207, 0.0221, 0.0213, 0.0219, 0.0204]


def _steps(blocks, block=5):
    return {i * block + j + 1: v for i, v in enumerate(blocks) for j in range(block)}


# ---------- the rule ----------

def test_rule_on_the_frozen_anchor_run_first_fires_after_step_30():
    ctl = opd_refresh.RefreshController(0.7, 5)
    events = [e for s, v in sorted(_steps(TPW90N1Q_BLOCKS[:6]).items())
              if (e := ctl.observe(s, v)) is not None]
    assert [e.after_step for e in events] == [30]
    assert events[0].reference == pytest.approx(0.0434)
    assert events[0].block_mean == pytest.approx(0.0283)
    assert ctl.phase == 1 and ctl.reference is None
    # c = 0.6 and c = 0.65 sit on a block (0.0260 vs 0.0261, 0.0282 vs 0.0283): later refreshes
    for ratio, first in ((0.65, 35), (0.6, 45)):
        ctl = opd_refresh.RefreshController(ratio, 5)
        hits = [s for s, v in sorted(_steps(TPW90N1Q_BLOCKS).items()) if ctl.observe(s, v)]
        assert hits[0] == first
    # ELGO's absolute 0.02 is never reached by the frozen-anchor run
    assert min(TPW90N1Q_BLOCKS) > 0.02


def test_reference_is_the_first_block_of_each_phase():
    ctl = opd_refresh.RefreshController(0.5, 2)
    seq = [1.0, 1.0,   # phase 0 reference 1.0
           0.6, 0.6,   # 0.6 >= 0.5: no
           0.4, 0.4,   # 0.4 < 0.5: refresh after step 6
           2.0, 2.0,   # phase 1 reference 2.0 (jumps after a refresh)
           0.9, 0.9]   # 0.9 < 1.0: refresh after step 10
    hits = [s for s, v in enumerate(seq, 1) if ctl.observe(s, v)]
    assert hits == [6, 10]
    assert [e.reference for e in ctl.events] == [1.0, 2.0]
    assert [e.phase for e in ctl.events] == [0, 1]
    m = ctl.metrics()
    assert m["opd_refresh/phase"] == 2 and m["opd_refresh/refreshes"] == 2
    assert m["opd_refresh/reference"] != m["opd_refresh/reference"]  # nan: new phase


def test_rule_refusals_and_replay():
    with pytest.raises(ValueError, match="ratio"):
        opd_refresh.RefreshController(1.0, 5)
    with pytest.raises(ValueError, match="block"):
        opd_refresh.RefreshController(0.7, 0)
    ctl = opd_refresh.RefreshController(0.7, 5)
    ctl.observe(1, 0.1)
    with pytest.raises(ValueError, match="consecutive"):
        ctl.observe(3, 0.1)
    with pytest.raises(ValueError, match="finite"):
        ctl.observe(2, float("nan"))
    values = _steps(TPW90N1Q_BLOCKS)
    replayed = opd_refresh.RefreshController.replay(0.7, 5, values, 100)
    live = opd_refresh.RefreshController(0.7, 5)
    for s in range(1, 101):
        live.observe(s, values[s])
    assert [e.after_step for e in replayed.events] == [e.after_step for e in live.events] == [30]
    with pytest.raises(ValueError, match="no KL value"):
        opd_refresh.RefreshController.replay(0.7, 5, {1: 0.1}, 3)


def test_kl_k1_token_mean_uses_the_response_tokens_only():
    old = torch.tensor([[-1.0, -2.0, -9.0], [-0.5, -9.0, -9.0]])
    teacher = torch.tensor([[-1.5, -1.0, 0.0], [-1.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    # (0.5 + (-1.0) + 0.5) / 3
    assert opd_refresh.kl_k1_token_mean(old, teacher, mask) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="no response tokens"):
        opd_refresh.kl_k1_token_mean(old, teacher, torch.zeros_like(mask))


# ---------- the driver: state, refresh, resume ----------

class FakeWorkers:
    """Stands in for the actor worker group: writes / loads anchor directories."""

    def __init__(self):
        self.calls = []

    def refresh_opd_anchor(self, path):
        self.calls.append(("refresh", path))
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, opd_refresh.ANCHOR_COMPLETE), "w") as f:
            json.dump({}, f)

    def load_opd_anchor(self, path):
        self.calls.append(("load", path))


def _batch(value, tokens=4):
    """old - teacher = value on every response token."""
    old = torch.zeros(2, tokens)
    return old, old - value, torch.ones(2, tokens)


def _run(driver, wg, values, first=1):
    metrics = {}
    for step in range(first, first + len(values)):
        driver.before_step(step, wg)
        metrics[step] = driver.after_step(step, *_batch(values[step - first]))
    return metrics


def test_driver_refreshes_at_the_step_after_the_block(tmp_path):
    wg, out = FakeWorkers(), str(tmp_path)
    driver = opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None)
    values = [v for v in _steps(TPW90N1Q_BLOCKS[:8]).values()]
    metrics = _run(driver, wg, values)
    path = os.path.join(out, "opd_refresh", "anchor_after_step_30")
    assert wg.calls == [("refresh", path)]
    assert metrics[30]["opd_refresh/scheduled"] == 1 and metrics[30]["opd_refresh/refreshed"] == 0
    assert metrics[31]["opd_refresh/refreshed"] == 1 and metrics[31]["opd_refresh/phase"] == 1
    assert metrics[30]["opd_refresh/threshold"] == pytest.approx(0.7 * 0.0434)
    assert metrics[1]["opd_refresh/kl_k1"] == pytest.approx(0.0434)
    state = json.loads((tmp_path / "opd_refresh" / "state.json").read_text())
    assert state["ratio"] == 0.7 and state["block"] == 5 and len(state["values"]) == 40
    assert state["events"][0]["after_step"] == 30
    assert state["events"][0]["executed_at_step"] == 31
    assert state["events"][0]["anchor_dir"] == path


def test_resume_loads_the_last_anchor_or_reexecutes_a_pending_refresh(tmp_path):
    values = [v for v in _steps(TPW90N1Q_BLOCKS[:10]).values()]
    out = str(tmp_path)
    _run(opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None), FakeWorkers(), values)
    path = os.path.join(out, "opd_refresh", "anchor_after_step_30")
    # resumed at step 41: the refresh after step 30 was executed at step 31 -> load its anchor
    wg = FakeWorkers()
    resumed = opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None)
    resumed.before_step(41, wg)
    assert wg.calls == [("load", path)]
    assert resumed.controller.phase == 1 and resumed.controller.last_step == 40
    # resumed at step 31 (the checkpoint of step 30): the pending refresh runs from those weights
    wg = FakeWorkers()
    resumed = opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None)
    resumed.before_step(31, wg)
    assert wg.calls == [("refresh", path)]
    # resumed before any refresh: nothing to load
    wg = FakeWorkers()
    opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None).before_step(21, wg)
    assert wg.calls == []


def test_resume_refusals_and_fresh_start(tmp_path):
    out = str(tmp_path)
    with pytest.raises(RuntimeError, match="needs .*state.json"):
        opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None).before_step(7, FakeWorkers())
    _run(opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None), FakeWorkers(), [0.1] * 6)
    with pytest.raises(RuntimeError, match="settings changed"):
        opd_refresh.RefreshDriver(0.6, 5, out, log=lambda s: None).before_step(7, FakeWorkers())
    # a missing anchor directory of an executed refresh stops the resume
    values = [v for v in _steps(TPW90N1Q_BLOCKS[:7]).values()]
    _run(opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None), FakeWorkers(), values)
    os.remove(os.path.join(out, "opd_refresh", "anchor_after_step_30",
                           opd_refresh.ANCHOR_COMPLETE))
    with pytest.raises(RuntimeError, match="missing or incomplete"):
        opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None).before_step(33, FakeWorkers())
    # a fresh start in the same directory moves the old state aside
    driver = opd_refresh.RefreshDriver(0.7, 5, out, log=lambda s: None, clock=lambda: 123)
    driver.before_step(1, FakeWorkers())
    assert (tmp_path / "opd_refresh" / "state.json.stale-123").exists()
    assert json.loads((tmp_path / "opd_refresh" / "state.json").read_text())["values"] == {}


# ---------- the anchor directory ----------

def _source_dir(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    g = torch.Generator().manual_seed(0)
    weights = {"model.embed.weight": torch.randn(4, 3, generator=g),
               "lm_head.weight": torch.randn(5, 3, generator=g)}
    save_file({k: v.to(torch.bfloat16) for k, v in weights.items()}, str(src / "model.safetensors"))
    for name, text in (("config.json", "{}"), ("modeling_ouro.py", "# code"),
                       ("tokenizer.json", "{}"), ("model.safetensors.index.json", "{}"),
                       ("pytorch_model.bin", "x")):
        (src / name).write_text(text)
    return src, weights


def test_write_model_dir_copies_the_code_and_replaces_the_weights(tmp_path):
    src, weights = _source_dir(tmp_path)
    out = tmp_path / "anchor"
    state = {"_fsdp_wrapped_module.model.embed.weight": weights["model.embed.weight"] + 1,
             "_fsdp_wrapped_module.lm_head.weight": weights["lm_head.weight"] + 1}
    record = opd_anchor.write_model_dir(state, str(src), str(out), {"step": 30})
    assert sorted(os.listdir(out)) == sorted(["config.json", "modeling_ouro.py", "tokenizer.json",
                                              "model.safetensors", opd_anchor.ANCHOR_COMPLETE])
    saved = load_file(str(out / "model.safetensors"))
    assert set(saved) == set(weights)
    torch.testing.assert_close(saved["lm_head.weight"], weights["lm_head.weight"] + 1)
    assert saved["lm_head.weight"].dtype == torch.float32  # the actor's own dtype
    assert record["tensors"] == 2 and record["step"] == 30
    assert opd_refresh.anchor_is_complete(str(out))
    # a re-executed refresh replaces the directory
    opd_anchor.write_model_dir({k[len("_fsdp_wrapped_module."):]: v * 0 for k, v in state.items()},
                               str(src), str(out))
    assert float(load_file(str(out / "model.safetensors"))["lm_head.weight"].abs().sum()) == 0
    assert not (tmp_path / "anchor.tmp").exists()


def test_write_model_dir_refuses_a_partial_or_foreign_state(tmp_path):
    src, weights = _source_dir(tmp_path)
    with pytest.raises(ValueError, match="missing"):
        opd_anchor.write_model_dir({"lm_head.weight": weights["lm_head.weight"]}, str(src),
                                   str(tmp_path / "a"))
    with pytest.raises(ValueError, match="unexpected"):
        opd_anchor.write_model_dir({**weights, "value_head.weight": torch.zeros(1)}, str(src),
                                   str(tmp_path / "b"))
    assert opd_anchor.match_keys(
        {"model.layers.0._fsdp_wrapped_module.w": 1}, {"model.layers.0.w"}) == {
        "model.layers.0.w": 1}


# ---------- the sharpened teacher ----------

def test_sharpened_teacher_is_the_last_loop_at_temperature_one_over_one_plus_w():
    g = torch.Generator().manual_seed(1)
    head = torch.nn.Linear(6, 11, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(11, 6, generator=g))
    hiddens = [torch.randn(2, 5, 6, generator=g) for _ in range(4)]
    labels = torch.randint(0, 11, (2, 5), generator=g)
    w = 0.5
    out = extrap_token_stats(hiddens, head, labels, omega=w, ref_loop=1, contrast=False)
    log_p4 = F.log_softmax(head(hiddens[-1]), -1)
    expected = F.log_softmax((1 + w) * log_p4, -1).gather(-1, labels[..., None])[..., 0]
    torch.testing.assert_close(out["log_probs"], expected, atol=1e-5, rtol=1e-5)
    # the same as the last loop at temperature 1 / (1 + w)
    tempered = F.log_softmax(head(hiddens[-1]) * (1 + w), -1).gather(-1, labels[..., None])[..., 0]
    torch.testing.assert_close(out["log_probs"], tempered, atol=1e-5, rtol=1e-5)
    # the reference loop no longer matters; the LoopCD teacher (contrast) does depend on it
    moved = [hiddens[0] * 3] + hiddens[1:]
    torch.testing.assert_close(
        extrap_token_stats(moved, head, labels, omega=w, contrast=False)["log_probs"],
        out["log_probs"])
    assert not torch.allclose(extrap_token_stats(moved, head, labels, omega=w)["log_probs"],
                              extrap_token_stats(hiddens, head, labels, omega=w)["log_probs"])


# ---------- settings ----------

def test_refresh_and_sharpened_settings():
    s = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "k2", "rl_coef": 1.0,
                                      "kd_coef": 0.05, "teacher": "refresh"})
    assert s.refresh_teacher and not s.online_teacher and not s.actor_teacher_log_probs
    assert (s.refresh_ratio, s.refresh_block) == (0.7, 5)
    assert "extrap_contrast" not in s.teacher_model_kwargs()
    assert "refreshed to the current model" in s.describe()
    sharp = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "k2", "rl_coef": 1.0,
                                          "sharpen_only": True})
    assert sharp.teacher_model_kwargs()["extrap_contrast"] is False
    assert "sharpened" in sharp.describe()


@pytest.mark.parametrize("values,error,match", [
    ({"teacher": "refresh", "estimator": "full"}, ValueError, "sampled-token"),
    ({"teacher": "refresh", "omega": 0}, ValueError, "omega=0"),
    ({"refresh_ratio": 1.0}, ValueError, "refresh_ratio"),
    ({"refresh_ratio": 0}, ValueError, "refresh_ratio"),
    ({"refresh_block": 0}, ValueError, "refresh_block"),
    ({"refresh_block": 5.0}, TypeError, "integer"),
    ({"refresh_ratio": "0.7"}, TypeError, "number"),
    ({"sharpen_only": 1}, TypeError, "bool"),
    ({"sharpen_only": True, "omega": 0}, ValueError, "omega=0"),
    ({"sharpen_only": True, "estimator": "full"}, ValueError, "sampled-token"),
])
def test_refresh_and_sharpened_refusals(values, error, match):
    with pytest.raises(error, match=match):
        opd.OPDSettings.from_mapping({"enabled": True, "estimator": "k2", "rl_coef": 1.0,
                                      **values})


# ---------- the trainer hooks (verl09_launcher.LoopRLTrainer) ----------

class _BaseTrainer:
    def _update_actor(self, batch):
        return SimpleNamespace(meta_info={"metrics": {"actor/pg_loss": [0.1]}})


class _Trainer(opd_refresh.RefreshTrainerMixin, _BaseTrainer):
    def __init__(self, config, wg):
        self.config, self.actor_rollout_wg, self.global_steps = config, wg, 1


def _trainer_config(tmp_path, method="opd", **opd_values):
    section = {"enabled": True, "estimator": "k2", "rl_coef": 1.0, "kd_coef": 0.05, **opd_values}
    return OmegaConf.create({"actor_rollout_ref": {"looprl": {"method": method, "opd": section}},
                             "trainer": {"default_local_dir": str(tmp_path)}})


def test_trainer_hooks_refresh_and_report_metrics(tmp_path, capsys):
    wg = FakeWorkers()
    trainer = _Trainer(_trainer_config(tmp_path, teacher="refresh"), wg)
    outputs = {}
    for step, value in sorted(_steps(TPW90N1Q_BLOCKS[:7]).items()):
        trainer.global_steps = step
        refresh = trainer._opd_refresh_before_old_log_prob()
        old, teacher, mask = _batch(value)
        trainer._opd_refresh_after_old_log_prob(
            refresh, {"old_log_probs": old, "teacher_log_probs": teacher}, mask)
        outputs[step] = trainer._update_actor(None).meta_info["metrics"]
    assert wg.calls == [("refresh", str(tmp_path / "opd_refresh" / "anchor_after_step_30"))]
    assert outputs[31]["opd_refresh/refreshed"] == [1.0]
    assert outputs[31]["actor/pg_loss"] == [0.1]
    assert outputs[1]["opd_refresh/kl_k1"] == [pytest.approx(0.0434)]
    assert "opd_refresh" in capsys.readouterr().out


@pytest.mark.parametrize("method,values", [("opd", {}), ("opd", {"teacher": "online"}),
                                           ("grpo", {})])
def test_trainer_hooks_leave_other_runs_alone(tmp_path, method, values):
    wg = FakeWorkers()
    trainer = _Trainer(_trainer_config(tmp_path, method=method, **values), wg)
    assert trainer._opd_refresh_before_old_log_prob() is None
    trainer._opd_refresh_after_old_log_prob(None, {}, None)
    assert trainer._update_actor(None).meta_info["metrics"] == {"actor/pg_loss": [0.1]}
    assert wg.calls == [] and not (tmp_path / "opd_refresh").exists()
