"""Refreshed OPD anchor and sharpened teacher (CPU): the KL rule, its state and resume, the anchor
directory, the sharpened-teacher formula and the settings (2026-12-02; rule 2026-12-03)."""

import json
import os
from dataclasses import FrozenInstanceError, dataclass, replace
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from looprl_method import anchor as opd_anchor
from looprl_method import opd
from looprl_method import refresh as opd_refresh
from rltt_baseline.ouro_rltt.rltt_per_loop import extrap_token_stats

# actor/opd/reverse_kl_k1 of the frozen-anchor run tpw90n1q (wandb), steps 1-100 (Record.md 2.2)
TPW90N1Q = [
    0.04092, 0.04128, 0.04437, 0.04691, 0.04348, 0.04401, 0.04700, 0.04179, 0.04219, 0.04236,
    0.03869, 0.04078, 0.04094, 0.04082, 0.03920, 0.03701, 0.03545, 0.03852, 0.03902, 0.03281,
    0.03292, 0.03346, 0.03038, 0.03180, 0.03044, 0.02970, 0.02570, 0.02942, 0.02904, 0.02760,
    0.02731, 0.02848, 0.02628, 0.02571, 0.02626, 0.02460, 0.02737, 0.02643, 0.02633, 0.02600,
    0.02631, 0.02550, 0.02395, 0.02569, 0.02216, 0.02492, 0.02507, 0.02224, 0.02447, 0.02339,
    0.02407, 0.02372, 0.02299, 0.02332, 0.02256, 0.02447, 0.02238, 0.02255, 0.02149, 0.02279,
    0.02240, 0.02294, 0.02364, 0.02355, 0.02225, 0.02301, 0.02185, 0.02173, 0.02214, 0.02289,
    0.02239, 0.02232, 0.02111, 0.02102, 0.02214, 0.02026, 0.02138, 0.02013, 0.02060, 0.02133,
    0.02180, 0.02113, 0.02312, 0.02273, 0.02163, 0.02199, 0.02132, 0.02116, 0.02068, 0.02120,
    0.02181, 0.02173, 0.02012, 0.02315, 0.02256, 0.02032, 0.02062, 0.02050, 0.02044, 0.02035,
]
KL = dict(enumerate(TPW90N1Q, 1))
FIXED = opd_refresh.RefreshRule(window=5, threshold=0.03)   # the kl003 configs
RATIO = opd_refresh.RefreshRule(window=5, ratio=0.7)        # the init07 configs
# the online-anchor run's KL (the current model to its own LoopCD policy) stays near 0.042: where a
# phase starts after a refresh
POST_REFRESH = 0.042


def _first_refresh(rule, values=KL):
    ctl = opd_refresh.RefreshController(rule)
    for step in sorted(values):
        event = ctl.observe(step, values[step])
        if event is not None:
            return ctl, event
    return ctl, None


def _mean(a, b):
    return sum(KL[s] for s in range(a, b + 1)) / (b - a + 1)


# ---------- the rule ----------

def test_both_thresholds_first_fire_after_step_27_on_the_frozen_anchor_run():
    ctl, event = _first_refresh(FIXED)
    assert event.after_step == 27 and event.phase == 0 and event.threshold == 0.03
    assert event.window_mean == pytest.approx(_mean(23, 27))  # 0.0296
    ctl, event = _first_refresh(RATIO)
    assert ctl.initial == pytest.approx(_mean(1, 5))  # 0.0434
    assert event.after_step == 27 and event.threshold == pytest.approx(0.7 * _mean(1, 5))  # 0.0304
    assert ctl.phase == 1 and ctl.phase_start == 28 and ctl.window_fill == 0
    # other thresholds on the same run: the timing moves smoothly with kappa
    for kappa, first in ((0.025, 45), (0.022, 74), (0.02, None)):  # ELGO's 0.02: never
        event = _first_refresh(opd_refresh.RefreshRule(5, threshold=kappa))[1]
        assert (event and event.after_step) == first, kappa
    for ratio, first in ((0.75, 24), (0.65, 31), (0.6, 43)):
        assert _first_refresh(opd_refresh.RefreshRule(5, ratio=ratio))[1].after_step == first


def test_window_stays_inside_the_phase_and_the_threshold_stays_fixed():
    ctl = opd_refresh.RefreshController(opd_refresh.RefreshRule(2, threshold=1.0))
    seq = [2.0, 2.0, 0.9, 0.9,   # step 4: mean 0.9 < 1: refresh after step 4
           0.1,                  # step 5: phase 1 has one step, no check (0.9, 0.1 would be 0.5)
           3.0, 3.0, 0.5, 0.5]   # step 9: mean 0.5 < 1: refresh after step 9
    assert [s for s, v in enumerate(seq, 1) if ctl.observe(s, v)] == [4, 9]
    assert [e.phase for e in ctl.events] == [0, 1]
    # ratio: kappa = 0.5 x the first window's mean (1.0), kept after a refresh raises the KL
    ctl = opd_refresh.RefreshController(opd_refresh.RefreshRule(2, ratio=0.5))
    seq = [1.0, 1.0, 0.6, 0.6, 0.4, 0.4,   # step 6: mean 0.4 < 0.5
           2.0, 2.0, 0.45, 0.45]           # step 10: 0.45 < 0.5 (not 0.5 x the new level 2.0)
    assert [s for s, v in enumerate(seq, 1) if ctl.observe(s, v)] == [6, 10]
    assert [e.threshold for e in ctl.events] == [0.5, 0.5]
    m = ctl.metrics()
    assert (m["opd_refresh/phase"], m["opd_refresh/refreshes"]) == (2, 2)
    assert (m["opd_refresh/threshold"], m["opd_refresh/initial"]) == (0.5, 1.0)
    assert m["opd_refresh/window_mean"] == 0.45 and m["opd_refresh/window_fill"] == 0


def test_rule_refusals_and_replay():
    for kwargs, match in (({"window": 0, "threshold": 0.03}, "window"),
                          ({"window": 5}, "exactly one"),
                          ({"window": 5, "threshold": 0.03, "ratio": 0.7}, "exactly one"),
                          ({"window": 5, "threshold": 0.0}, "threshold"),
                          ({"window": 5, "threshold": float("inf")}, "threshold"),
                          ({"window": 5, "ratio": 1.0}, "ratio")):
        with pytest.raises(ValueError, match=match):
            opd_refresh.RefreshRule(**kwargs)
    ctl = opd_refresh.RefreshController(FIXED)
    ctl.observe(1, 0.1)
    with pytest.raises(ValueError, match="consecutive"):
        ctl.observe(3, 0.1)
    with pytest.raises(ValueError, match="finite"):
        ctl.observe(2, float("nan"))
    values = {**{s: KL[s] for s in range(1, 28)}, **{s: POST_REFRESH for s in range(28, 41)}}
    replayed = opd_refresh.RefreshController.replay(RATIO, values, 40)
    live = opd_refresh.RefreshController(RATIO)
    for s in range(1, 41):
        live.observe(s, values[s])
    assert [e.after_step for e in replayed.events] == [e.after_step for e in live.events] == [27]
    assert replayed.threshold == live.threshold
    with pytest.raises(ValueError, match="no KL value"):
        opd_refresh.RefreshController.replay(FIXED, {1: 0.1}, 3)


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


def _refresh_run(steps=35):
    """tpw90n1q up to the first refresh (after step 27), then the post-refresh level."""
    return TPW90N1Q[:27] + [POST_REFRESH] * (steps - 27)


def _driver(out, rule=FIXED, **kwargs):
    return opd_refresh.RefreshDriver(rule, out, log=kwargs.pop("log", lambda s: None), **kwargs)


def test_driver_refreshes_at_the_step_after_the_window(tmp_path):
    wg, out = FakeWorkers(), str(tmp_path)
    metrics = _run(_driver(out), wg, _refresh_run())
    path = os.path.join(out, "opd_refresh", "anchor_after_step_27")
    assert wg.calls == [("refresh", path)]  # 0.042 stays above 0.03: no second refresh
    assert metrics[27]["opd_refresh/scheduled"] == 1 and metrics[27]["opd_refresh/refreshed"] == 0
    assert metrics[27]["opd_refresh/threshold"] == 0.03
    assert metrics[27]["opd_refresh/window_mean"] == pytest.approx(_mean(23, 27))
    assert metrics[28]["opd_refresh/refreshed"] == 1 and metrics[28]["opd_refresh/phase"] == 1
    assert metrics[28]["opd_refresh/window_fill"] == 1
    assert metrics[28]["opd_refresh/window_mean"] != metrics[28]["opd_refresh/window_mean"]  # nan
    assert metrics[32]["opd_refresh/window_mean"] == pytest.approx(POST_REFRESH)
    assert metrics[1]["opd_refresh/kl_k1"] == pytest.approx(KL[1])
    state = json.loads((tmp_path / "opd_refresh" / "state.json").read_text())
    assert state["rule"] == {"window": 5, "threshold": 0.03, "ratio": None}
    assert len(state["values"]) == 35
    assert state["events"][0]["after_step"] == 27
    assert state["events"][0]["executed_at_step"] == 28
    assert state["events"][0]["anchor_dir"] == path


def test_driver_ratio_rule_sets_the_threshold_at_step_5(tmp_path):
    logs = []
    metrics = _run(_driver(str(tmp_path), RATIO, log=logs.append), FakeWorkers(), _refresh_run())
    assert metrics[4]["opd_refresh/threshold"] != metrics[4]["opd_refresh/threshold"]  # nan
    assert metrics[5]["opd_refresh/threshold"] == pytest.approx(0.7 * _mean(1, 5))
    assert metrics[35]["opd_refresh/threshold"] == pytest.approx(0.7 * _mean(1, 5))
    assert metrics[5]["opd_refresh/initial"] == pytest.approx(_mean(1, 5))
    assert any("mean KL of steps 1-5" in line for line in logs)
    assert metrics[28]["opd_refresh/refreshed"] == 1


def test_driver_warns_when_a_phase_starts_below_the_threshold(tmp_path):
    logs, wg = [], FakeWorkers()
    _run(_driver(str(tmp_path), log=logs.append), wg, [0.02] * 10)
    assert [c[1][-2:] for c in wg.calls] == ["_5"]  # after step 5; the second runs at step 11
    warnings = [line for line in logs if "warning" in line]
    assert len(warnings) == 1 and "every 5 steps" in warnings[0]


def test_resume_loads_the_last_anchor_or_reexecutes_a_pending_refresh(tmp_path):
    out = str(tmp_path)
    _run(_driver(out), FakeWorkers(), _refresh_run(40))
    path = os.path.join(out, "opd_refresh", "anchor_after_step_27")
    # resumed at step 41: the refresh after step 27 was executed at step 28 -> load its anchor
    wg = FakeWorkers()
    resumed = _driver(out)
    resumed.before_step(41, wg)
    assert wg.calls == [("load", path)]
    assert resumed.controller.phase == 1 and resumed.controller.last_step == 40
    # resumed at step 28 (the checkpoint of step 27): the pending refresh runs from those weights
    wg = FakeWorkers()
    _driver(out).before_step(28, wg)
    assert wg.calls == [("refresh", path)]
    # resumed before any refresh: nothing to load
    wg = FakeWorkers()
    _driver(out).before_step(21, wg)
    assert wg.calls == []


def test_resume_refusals_and_fresh_start(tmp_path):
    out = str(tmp_path)
    with pytest.raises(RuntimeError, match="needs .*state.json"):
        _driver(out).before_step(7, FakeWorkers())
    _run(_driver(out), FakeWorkers(), [0.1] * 6)
    with pytest.raises(RuntimeError, match="settings changed"):
        _driver(out, RATIO).before_step(7, FakeWorkers())
    # a state file of the earlier block rule (2026-12-02) is refused, not reinterpreted
    state_path = tmp_path / "opd_refresh" / "state.json"
    state_path.write_text(json.dumps({"ratio": 0.7, "block": 5, "values": {}, "events": []}))
    with pytest.raises(RuntimeError, match="settings changed.*'block': 5"):
        _driver(out).before_step(7, FakeWorkers())
    # a missing anchor directory of an executed refresh stops the resume
    _run(_driver(out), FakeWorkers(), _refresh_run(32))
    os.remove(os.path.join(out, "opd_refresh", "anchor_after_step_27",
                           opd_refresh.ANCHOR_COMPLETE))
    with pytest.raises(RuntimeError, match="missing or incomplete"):
        _driver(out).before_step(33, FakeWorkers())
    # a fresh start in the same directory moves the old state aside
    driver = _driver(out, clock=lambda: 123)
    driver.before_step(1, FakeWorkers())
    assert (tmp_path / "opd_refresh" / "state.json.stale-123").exists()
    assert json.loads(state_path.read_text())["values"] == {}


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


# ---------- the teacher engine's worker config (verl 0.9.1 frozen config fields) ----------

@dataclass
class _VerlConfig:
    """Mimics verl 0.9.1 ``BaseConfig``: a field is frozen once set, unless listed as mutable."""

    _mutable_fields = frozenset()

    def __setattr__(self, name, value):
        if name in self.__dict__ and name not in type(self)._mutable_fields:
            raise FrozenInstanceError(f"Field '{name}' is frozen and cannot be modified")
        super().__setattr__(name, value)


@dataclass
class _HFModelConfig(_VerlConfig):
    _mutable_fields = frozenset({"model_type", "local_path", "hf_config_path"})
    path: str = ""
    model_type: str = "language_model"
    local_path: Optional[str] = None
    hf_config_path: Optional[str] = None

    def __post_init__(self):
        if self.hf_config_path is None:
            self.hf_config_path = self.path
        self.local_path = self.path  # verl: copy_to_local(self.path), unconditionally


@dataclass
class _EngineConfig(_VerlConfig):
    _mutable_fields = frozenset({"forward_only", "param_offload"})
    forward_only: bool = False
    param_offload: bool = False
    model_dtype: str = "fp32"


@dataclass
class _TrainingWorkerConfig(_VerlConfig):  # no mutable fields
    model_type: Optional[str] = None
    model_config: Optional[_HFModelConfig] = None
    engine_config: Optional[_EngineConfig] = None
    optimizer_config: Optional[dict] = None


def _actor_config():
    return _TrainingWorkerConfig(model_type="language_model",
                                 model_config=_HFModelConfig(path="/models/base"),
                                 engine_config=_EngineConfig(), optimizer_config={"lr": 1e-6})


def test_anchor_worker_config_survives_frozen_fields_and_the_model_rebuild():
    actor = _actor_config()
    # the 2026-12-02 in-place edits fail on verl 0.9.1's frozen fields ...
    with pytest.raises(FrozenInstanceError):
        actor.engine_config.model_dtype = "float32"
    with pytest.raises(FrozenInstanceError):
        actor.optimizer_config = None
    # ... and a refreshed anchor set through local_path alone is lost when OuroFSDPEngine.
    # _build_module replaces the model config (HFModelConfig.__post_init__ runs again)
    lost = replace(actor.model_config)
    lost.local_path = "/out/opd_refresh/anchor_after_step_27"
    assert replace(lost, model_type="language_model").local_path == "/models/base"

    frozen = opd_anchor.anchor_worker_config(actor)
    assert (frozen.engine_config.forward_only, frozen.engine_config.param_offload,
            frozen.engine_config.model_dtype) == (True, True, "float32")
    assert frozen.optimizer_config is None and frozen.model_config.local_path == "/models/base"
    refreshed = opd_anchor.anchor_worker_config(actor, "/out/opd_refresh/anchor_after_step_27")
    built = replace(refreshed.model_config, model_type="language_model")  # as _build_module does
    assert built.local_path == "/out/opd_refresh/anchor_after_step_27"
    assert built.hf_config_path == "/models/base"  # config / tokenizer resolution unchanged
    # the actor's own config is untouched
    assert actor.optimizer_config == {"lr": 1e-6} and actor.engine_config.model_dtype == "fp32"
    assert actor.model_config.local_path == "/models/base"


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
    base = {"enabled": True, "estimator": "k2", "rl_coef": 1.0, "kd_coef": 0.05,
            "teacher": "refresh"}
    s = opd.OPDSettings.from_mapping({**base, "refresh_threshold": 0.03})
    assert s.refresh_teacher and not s.online_teacher and not s.actor_teacher_log_probs
    assert s.refresh_rule() == FIXED
    assert "extrap_contrast" not in s.teacher_model_kwargs()
    assert "refreshed to the current model when the latest 5-step mean of KL k1 < 0.03" in (
        s.describe())
    r = opd.OPDSettings.from_mapping({**base, "refresh_ratio": 0.7})
    assert r.refresh_rule() == RATIO
    assert "< 0.7 x the mean of steps 1-5" in r.describe()
    sharp = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "k2", "rl_coef": 1.0,
                                          "sharpen_only": True})
    assert sharp.teacher_model_kwargs()["extrap_contrast"] is False
    assert "sharpened" in sharp.describe()


@pytest.mark.parametrize("values,error,match", [
    ({"teacher": "refresh", "estimator": "full", "refresh_threshold": 0.03}, ValueError,
     "sampled-token"),
    ({"teacher": "refresh", "omega": 0, "refresh_threshold": 0.03}, ValueError, "omega=0"),
    ({"teacher": "refresh"}, ValueError, "exactly one"),
    ({"teacher": "refresh", "refresh_threshold": 0.03, "refresh_ratio": 0.7}, ValueError,
     "exactly one"),
    ({"teacher": "refresh", "refresh_ratio": 1.0}, ValueError, "refresh_ratio"),
    ({"teacher": "refresh", "refresh_threshold": 0}, ValueError, "refresh_threshold"),
    ({"refresh_threshold": 0.03}, ValueError, "only apply"),
    ({"teacher": "online", "refresh_ratio": 0.7}, ValueError, "only apply"),
    ({"refresh_window": 0}, ValueError, "refresh_window"),
    ({"refresh_window": 5.0}, TypeError, "integer"),
    ({"refresh_threshold": "0.03"}, TypeError, "number"),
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
    trainer = _Trainer(_trainer_config(tmp_path, teacher="refresh", refresh_threshold=0.03), wg)
    outputs = {}
    for step, value in enumerate(_refresh_run(30), 1):
        trainer.global_steps = step
        refresh = trainer._opd_refresh_before_old_log_prob()
        old, teacher, mask = _batch(value)
        trainer._opd_refresh_after_old_log_prob(
            refresh, {"old_log_probs": old, "teacher_log_probs": teacher}, mask)
        outputs[step] = trainer._update_actor(None).meta_info["metrics"]
    assert wg.calls == [("refresh", str(tmp_path / "opd_refresh" / "anchor_after_step_27"))]
    assert outputs[28]["opd_refresh/refreshed"] == [1.0]
    assert outputs[28]["actor/pg_loss"] == [0.1]
    assert outputs[1]["opd_refresh/kl_k1"] == [pytest.approx(KL[1])]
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
