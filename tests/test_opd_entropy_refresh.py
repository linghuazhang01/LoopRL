"""Refreshed anchor with a per-phase threshold and the entropy-scaled w (user 2026-12-19; CPU).

``opd.refresh_phase_ratio`` c: kappa of a phase = c * D at the phase's first step.
``opd.omega_entropy_scaled``: w of the phase after a refresh = omega * min(1, H_m / H_0).
The rule, its state and resume (``looprl_method.refresh``), the settings (``looprl_method.opd``)
and the config. The worker call that sets w on every rank (``verl09_workers.set_opd_omega``) and
the teacher forward with the new w need verl and a GPU: training environment only.
"""

import json
import os

import pytest
import torch
from omegaconf import OmegaConf
from test_opd import COEF_DEFAULTS, ENV, SAMPLED_SECTION, _clean_launch_env, _naming_free

from looprl_method import opd
from looprl_method import refresh as opd_refresh
from rltt_baseline import config as rcfg
from rltt_baseline import paths

# Native verl 0.9.1 requires an explicit validation parquet even for config-only dry runs.
VAL_FILE = "verl_overrides.data.val_files=[math500.parquet]"

PHASE = opd_refresh.RefreshRule(window=5, phase_ratio=0.5)
SCALED = opd_refresh.RefreshRule(window=5, phase_ratio=0.5, omega=0.3)
# the two configs (user 2026-12-20): w_0 0.3, ratio 0.3; sampled tokens | the teacher's top-32
CONFIG = "opd_sampled_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml"
TOPK_CONFIG = "opd_topk32_rkl_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml"
# ... with 32 prompts x 8 rollouts per step (user 2026-12-20, to check the mechanism first)
SMALL = {CONFIG: "opd_sampled_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml",
         TOPK_CONFIG: "opd_topk32_rkl_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml"}
CONFIG_RULE = opd_refresh.RefreshRule(window=5, phase_ratio=0.3, omega=0.3)
# the top-32 config with w_0 0.5 and ratio 0.5 (user 2026-12-20)
TOPK_W05 = "opd_topk32_rkl_refresh_entw05_ratio05_loopcd_1p4b_8gpu.yaml"
W05_RULE = opd_refresh.RefreshRule(window=5, phase_ratio=0.5, omega=0.5)
TOPK_W05_SMALL = "opd_topk32_rkl_refresh_entw05_ratio05_32x8_loopcd_1p4b_8gpu.yaml"   # ... with 32 prompts x 8 rollouts (user 2026-12-20)
BASE = "opd_sampled_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml"


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


# D: a phase starts at 0.016 and falls by about 0.002 a step (no 5-step mean sits exactly on the
# threshold 0.008); H falls by 0.01 a step from 0.50
FALL = [0.016, 0.0142, 0.0122, 0.0102, 0.0082, 0.0062, 0.0042, 0.0022]


def _observe(ctl, values, entropies=None, first=1):
    events = {}
    for i, value in enumerate(values):
        entropy = None if entropies is None else entropies[i]
        event = ctl.observe(first + i, value, entropy)
        if event is not None:
            events[first + i] = event
    return events


# ---------- the rule ----------

def test_phase_threshold_is_the_ratio_times_the_kl_at_the_phase_start():
    ctl = opd_refresh.RefreshController(PHASE)
    events = _observe(ctl, FALL)
    # threshold 0.5 * 0.016 = 0.008; 5-step means: 0.01216 (step 5), 0.0102, 0.0082, 0.0062 (8)
    assert list(events) == [8]
    event = events[8]
    assert event.threshold == pytest.approx(0.008) and event.window_mean == pytest.approx(0.0062)
    assert event.phase == 0 and event.omega is None and event.entropy_ratio is None
    assert ctl.phase == 1 and ctl.phase_start == 9
    # the next phase takes its own first step as the reference, whatever the level
    assert ctl.observe(9, 0.004) is None
    assert ctl.threshold == pytest.approx(0.002) and ctl.phase_start_value == 0.004
    assert ctl.metrics()["opd_refresh/phase_start_kl"] == 0.004
    events = _observe(ctl, [0.004, 0.003, 0.002, 0.001, 0.001, 0.001], first=10)
    # means over the phase's own steps only: step 13 (0.004, 0.004, 0.003, 0.002, 0.001) = 0.0028,
    # step 14 = 0.0022, step 15 = 0.0016 < 0.002
    assert list(events) == [15] and events[15].threshold == pytest.approx(0.002)


def test_a_phase_that_stalls_above_the_ratio_never_ends():
    ctl = opd_refresh.RefreshController(PHASE)
    assert _observe(ctl, [0.016] + [0.009] * 40) == {}   # 0.009 > 0.5 * 0.016
    assert ctl.phase == 0 and ctl.window_mean == pytest.approx(0.009)


def test_w_follows_the_entropy_ratio_and_never_exceeds_w0():
    ctl = opd_refresh.RefreshController(SCALED)
    assert ctl.omega == 0.3 and ctl.metrics()["opd_refresh/omega"] == 0.3
    entropies = [0.50 - 0.01 * i for i in range(8)]   # H_0 = mean(0.50 .. 0.46) = 0.48
    events = _observe(ctl, FALL, entropies)
    event = events[8]
    assert ctl.entropy_initial == pytest.approx(0.48)
    # H_m = mean of steps 4-8 = mean(0.47, 0.46, 0.45, 0.44, 0.43) = 0.45
    assert event.entropy_ratio == pytest.approx(0.45 / 0.48)
    assert event.omega == pytest.approx(0.3 * 0.45 / 0.48)
    metrics = ctl.metrics()
    assert metrics["opd_refresh/omega"] == pytest.approx(0.28125)
    assert metrics["opd_refresh/entropy_ratio"] == pytest.approx(0.9375)
    assert metrics["opd_refresh/entropy"] == pytest.approx(0.43)
    assert metrics["opd_refresh/entropy_initial"] == pytest.approx(0.48)
    # an entropy above H_0 (a position type whose entropy the extrapolation raises) keeps w_0
    events = _observe(ctl, FALL, [0.60] * 8, first=9)
    assert events[16].entropy_ratio == 1.0 and events[16].omega == 0.3


def test_the_other_rules_report_no_w_and_no_phase_start():
    ctl = opd_refresh.RefreshController(opd_refresh.RefreshRule(window=5, threshold=0.03))
    ctl.observe(1, 0.04)
    assert not {"opd_refresh/omega", "opd_refresh/phase_start_kl", "opd_refresh/entropy",
                "opd_refresh/entropy_ratio"} & set(ctl.metrics())


@pytest.mark.parametrize("kwargs,match", [
    ({"threshold": 0.03, "phase_ratio": 0.5}, "exactly one"),
    ({"ratio": 0.7, "phase_ratio": 0.5}, "exactly one"),
    ({}, "exactly one"),
    ({"phase_ratio": 1.0}, "phase ratio"),
    ({"phase_ratio": 0.0}, "phase ratio"),
    ({"threshold": 0.03, "omega": 0.3}, "needs the phase ratio"),
    ({"ratio": 0.7, "omega": 0.3}, "needs the phase ratio"),
    ({"phase_ratio": 0.5, "omega": 0.0}, "initial w"),
])
def test_rule_refusals(kwargs, match):
    with pytest.raises(ValueError, match=match):
        opd_refresh.RefreshRule(window=5, **kwargs)


def test_entropy_is_required_and_checked_only_with_the_scaled_w():
    ctl = opd_refresh.RefreshController(SCALED)
    with pytest.raises(ValueError, match="needs the entropy"):
        ctl.observe(1, 0.016)
    for bad in (0.0, float("nan"), -0.1):
        with pytest.raises(ValueError, match="finite and > 0"):
            opd_refresh.RefreshController(SCALED).observe(1, 0.016, bad)
    assert opd_refresh.RefreshController(PHASE).observe(1, 0.016) is None
    with pytest.raises(ValueError, match="no entropy for steps"):
        opd_refresh.RefreshController.replay(SCALED, {1: 0.016, 2: 0.014}, 2, {1: 0.5})


def test_entropy_token_mean_uses_the_response_tokens_only():
    entropy = torch.tensor([[0.2, 0.4, 9.0], [0.6, 9.0, 9.0]])
    mask = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
    assert opd_refresh.entropy_token_mean(entropy, mask) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="shapes differ"):
        opd_refresh.entropy_token_mean(entropy, mask[:, :2])
    with pytest.raises(ValueError, match="no response tokens"):
        opd_refresh.entropy_token_mean(entropy, torch.zeros_like(mask))


def test_describe_names_the_phase_ratio_and_the_scaled_w():
    assert PHASE.describe() == ("the latest 5-step mean of KL k1 < 0.5 x its value at the "
                                "phase's first step")
    text = SCALED.describe()
    assert text.startswith(PHASE.describe() + "; w of the phase after a refresh = 0.3 x min(1, ")


# ---------- the driver: w reaches the workers, state, resume ----------

class FakeWorkers:
    def __init__(self):
        self.calls = []

    def refresh_opd_anchor(self, path):
        self.calls.append(("refresh", path))
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, opd_refresh.ANCHOR_COMPLETE), "w") as f:
            json.dump({}, f)

    def load_opd_anchor(self, path):
        self.calls.append(("load", path))

    def set_opd_omega(self, omega):
        self.calls.append(("omega", omega))


def _batch(value, entropy, tokens=4):
    old = torch.zeros(2, tokens)
    return old, old - value, torch.ones(2, tokens), torch.full((2, tokens), entropy)


def _run(driver, wg, values, entropies, first=1):
    metrics = {}
    for i, (value, entropy) in enumerate(zip(values, entropies)):
        driver.before_step(first + i, wg)
        metrics[first + i] = driver.after_step(first + i, *_batch(value, entropy))
    return metrics


def _driver(out, rule=SCALED, **kwargs):
    logs = kwargs.pop("logs", [])
    return opd_refresh.RefreshDriver(rule, out, log=logs.append, **kwargs)


ENTROPIES = [0.50 - 0.01 * i for i in range(8)] + [0.42] * 4
VALUES = FALL + [0.014, 0.012, 0.011, 0.010]


def test_driver_sets_w_right_after_the_anchor_moves(tmp_path):
    out, wg, logs = str(tmp_path), FakeWorkers(), []
    metrics = _run(_driver(out, logs=logs), wg, VALUES, ENTROPIES)
    path = os.path.join(out, "opd_refresh", "anchor_after_step_8")
    w1 = 0.3 * 0.45 / 0.48
    assert wg.calls == [("refresh", path), ("omega", pytest.approx(w1))]
    assert metrics[8]["opd_refresh/scheduled"] == 1 and metrics[9]["opd_refresh/refreshed"] == 1
    assert metrics[7]["opd_refresh/omega"] == 0.3
    assert metrics[9]["opd_refresh/omega"] == pytest.approx(w1)
    assert metrics[9]["opd_refresh/threshold"] == pytest.approx(0.007)   # 0.5 * 0.014
    assert metrics[9]["opd_refresh/phase_start_kl"] == pytest.approx(0.014)
    state = json.loads((tmp_path / "opd_refresh" / "state.json").read_text())
    assert state["rule"] == {"window": 5, "threshold": None, "ratio": None, "phase_ratio": 0.5,
                             "omega": 0.3}
    assert state["entropies"]["8"] == pytest.approx(0.43) and len(state["entropies"]) == 12
    assert state["events"][0]["omega"] == pytest.approx(w1)
    assert state["events"][0]["entropy_ratio"] == pytest.approx(0.9375)
    assert any("w = 0.281" in line and "(entropy ratio 0.93" in line for line in logs)
    assert any("phase 1 starts at KL 0.01400; threshold 0.00700" in line for line in logs)


def test_resume_restores_the_anchor_and_its_w(tmp_path):
    out = str(tmp_path)
    _run(_driver(out), FakeWorkers(), VALUES, ENTROPIES)
    path = os.path.join(out, "opd_refresh", "anchor_after_step_8")
    w1 = pytest.approx(0.3 * 0.45 / 0.48)
    # resumed at step 13: the refresh after step 8 was executed -> its anchor and its w
    wg, resumed = FakeWorkers(), _driver(out)
    resumed.before_step(13, wg)
    assert wg.calls == [("load", path), ("omega", w1)]
    assert resumed.controller.omega == w1 and resumed.controller.phase == 1
    assert resumed.controller.threshold == pytest.approx(0.007)
    # resumed at step 9 (the checkpoint of step 8): the pending refresh runs, then its w
    wg = FakeWorkers()
    _driver(out).before_step(9, wg)
    assert wg.calls == [("refresh", path), ("omega", w1)]
    # resumed before the refresh: the initial anchor and w_0, nothing to send
    wg = FakeWorkers()
    _driver(out).before_step(6, wg)
    assert wg.calls == []


def test_resume_refuses_a_changed_rule_and_accepts_older_state_files(tmp_path):
    out = str(tmp_path)
    _run(_driver(out), FakeWorkers(), VALUES[:6], ENTROPIES[:6])
    for other in (PHASE, opd_refresh.RefreshRule(window=5, phase_ratio=0.5, omega=0.5),
                  opd_refresh.RefreshRule(window=5, phase_ratio=0.6, omega=0.3),
                  opd_refresh.RefreshRule(window=5, threshold=0.01)):
        with pytest.raises(RuntimeError, match="settings changed"):
            _driver(out, other).before_step(7, FakeWorkers())
    # a state file written before the two keys existed resumes as the rule it was written with,
    # and the state file of such a rule still has the earlier format
    older = str(tmp_path / "older")
    fixed = opd_refresh.RefreshRule(window=5, threshold=0.03)
    driver = _driver(older, fixed)
    for step in range(1, 7):
        driver.before_step(step, FakeWorkers())
        driver.after_step(step, *_batch(0.04, 0.5)[:3])
    state = json.loads((tmp_path / "older" / "opd_refresh" / "state.json").read_text())
    assert state["rule"] == {"window": 5, "threshold": 0.03, "ratio": None}
    assert "entropies" not in state
    _driver(older, fixed).before_step(7, FakeWorkers())
    with pytest.raises(RuntimeError, match="settings changed"):
        _driver(older, PHASE).before_step(7, FakeWorkers())


def test_the_scaled_w_needs_the_entropy_from_compute_log_prob(tmp_path):
    driver = _driver(str(tmp_path))
    driver.before_step(1, FakeWorkers())
    with pytest.raises(RuntimeError, match="needs the last loop's entropy"):
        driver.after_step(1, *_batch(0.016, 0.5)[:3])
    assert _driver(str(tmp_path / "b"), PHASE).step_entropy(None, None) is None


# ---------- the trainer hooks ----------

class _BaseTrainer:
    def _update_actor(self, batch):
        return type("Out", (), {"meta_info": {"metrics": dict(self.update_metrics)}})()


class _Trainer(opd_refresh.RefreshTrainerMixin, _BaseTrainer):
    def __init__(self, config, wg, update_metrics=None):
        self.config, self.actor_rollout_wg, self.global_steps = config, wg, 1
        self.update_metrics = update_metrics or {}


def _trainer_config(tmp_path, **opd_values):
    section = {"enabled": True, "estimator": "sampled", "omega": 0.3, "teacher": "refresh",
               "refresh_phase_ratio": 0.5, "omega_entropy_scaled": True, **opd_values}
    return OmegaConf.create({"actor_rollout_ref": {"looprl": {"method": "opd", "opd": section}},
                             "trainer": {"default_local_dir": str(tmp_path)}})


def test_trainer_hooks_pass_the_entropy_and_report_w(tmp_path):
    wg = FakeWorkers()
    trainer = _Trainer(_trainer_config(tmp_path), wg)
    outputs = {}
    for step, (value, entropy) in enumerate(zip(VALUES, ENTROPIES), 1):
        trainer.global_steps = step
        refresh = trainer._opd_refresh_before_old_log_prob()
        old, teacher, mask, entropys = _batch(value, entropy)
        trainer._opd_refresh_after_old_log_prob(
            refresh, {"old_log_probs": old, "teacher_log_probs": teacher, "entropys": entropys},
            mask)
        outputs[step] = trainer._update_actor(None).meta_info["metrics"]
    assert [c[0] for c in wg.calls] == ["refresh", "omega"]
    assert outputs[9]["opd_refresh/omega"] == [pytest.approx(0.28125)]
    assert outputs[3]["opd_refresh/entropy"] == [pytest.approx(0.48)]


def test_trainer_hooks_keep_the_entropy_for_the_full_vocabulary_statistic(tmp_path):
    wg = FakeWorkers()
    sums = {opd_refresh.KD_SUM_METRIC: [0.0], opd_refresh.KD_TOKENS_METRIC: [8.0]}
    trainer = _Trainer(_trainer_config(tmp_path, estimator="full"), wg, sums)
    for step, (value, entropy) in enumerate(zip(VALUES, ENTROPIES), 1):
        trainer.global_steps = step
        trainer.update_metrics = {opd_refresh.KD_SUM_METRIC: [value * 8.0],
                                  opd_refresh.KD_TOKENS_METRIC: [8.0]}
        refresh = trainer._opd_refresh_before_old_log_prob()
        _, _, mask, entropys = _batch(value, entropy)
        trainer._opd_refresh_after_old_log_prob(refresh, {"entropys": entropys}, mask)
        metrics = trainer._update_actor(None).meta_info["metrics"]
        assert metrics["opd_refresh/kl_full"] == [pytest.approx(value)]
        assert metrics["opd_refresh/entropy"] == [pytest.approx(entropy)]
    assert [c[0] for c in wg.calls] == ["refresh", "omega"]


# ---------- settings ----------

def test_settings_build_the_rule():
    base = {"enabled": True, "estimator": "sampled", "omega": 0.3, "teacher": "refresh"}
    s = opd.OPDSettings.from_mapping({**base, "refresh_phase_ratio": 0.5})
    assert s.refresh_rule() == PHASE and not s.omega_entropy_scaled
    s = opd.OPDSettings.from_mapping({**base, "refresh_phase_ratio": 0.5,
                                      "omega_entropy_scaled": True})
    assert s.refresh_rule() == SCALED
    assert "0.5 x its value at the phase's first step; w of the phase after" in s.describe()
    # the teacher forward takes whatever w the settings dict holds at that moment
    assert s.teacher_model_kwargs()["extrap_omega"] == 0.3
    later = opd.OPDSettings.from_mapping({**base, "refresh_phase_ratio": 0.5,
                                          "omega_entropy_scaled": True, "omega": 0.21})
    assert later.teacher_model_kwargs()["extrap_omega"] == 0.21


@pytest.mark.parametrize("values,error,match", [
    ({"teacher": "refresh", "refresh_threshold": 0.01, "refresh_phase_ratio": 0.5}, ValueError,
     "exactly one"),
    ({"teacher": "refresh", "refresh_ratio": 0.7, "refresh_phase_ratio": 0.5}, ValueError,
     "exactly one"),
    ({"teacher": "refresh", "refresh_phase_ratio": 1.5}, ValueError, "refresh_phase_ratio"),
    ({"teacher": "refresh", "refresh_threshold": 0.01, "omega_entropy_scaled": True}, ValueError,
     "needs opd.refresh_phase_ratio"),
    ({"teacher": "refresh", "refresh_ratio": 0.7, "omega_entropy_scaled": True}, ValueError,
     "needs opd.refresh_phase_ratio"),
    ({"refresh_phase_ratio": 0.5}, ValueError, "only apply"),
    ({"omega_entropy_scaled": True}, ValueError, "only apply"),
    ({"teacher": "online", "omega_entropy_scaled": True}, ValueError, "only apply"),
    ({"teacher": "refresh", "refresh_phase_ratio": 0.5, "omega_entropy_scaled": "yes"}, TypeError,
     "bool"),
    ({"teacher": "refresh", "refresh_phase_ratio": "0.5"}, TypeError, "number"),
])
def test_settings_refusals(values, error, match):
    with pytest.raises(error, match=match):
        opd.OPDSettings.from_mapping({"enabled": True, "estimator": "sampled", "omega": 0.3,
                                      **values})


# ---------- the configs ----------

def test_config_is_the_w03_refresh_config_with_the_two_rules(env):
    new, base = _naming_free(CONFIG), _naming_free(BASE)
    assert base["opd"].pop("refresh_threshold") == 0.01
    assert new["opd"].pop("refresh_phase_ratio") == 0.3
    assert new["opd"].pop("omega_entropy_scaled") is True
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(CONFIG)))
    s = rcfg.opd_settings(cfg)
    assert s.pure_distillation and s.refresh_teacher and s.boost_cap is None
    assert (s.omega, s.estimator, s.refresh_window) == (0.3, "sampled", 5)
    assert s.refresh_rule() == CONFIG_RULE and s.refresh_statistic == "kl_k1_token_mean"
    assert cfg.wandb.run_name == "opd-sampled-refresh-ratio0.3-entw0.3-loopcd-1p4b"


def test_topk_config_is_the_sampled_config_with_the_top32_estimator(env):
    new, base = _naming_free(TOPK_CONFIG), _naming_free(CONFIG)
    assert new["opd"].pop("estimator") == "topk" and base["opd"].pop("estimator") == "sampled"
    assert new["opd"].pop("topk") == 32
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(TOPK_CONFIG)))
    s = rcfg.opd_settings(cfg)
    assert s.pure_distillation and s.refresh_teacher and s.boost_cap is None
    assert (s.omega, s.divergence, s.topk) == (0.3, "reverse", 32)
    # the threshold is on the loss's own renormalised top-32 KL
    assert s.refresh_rule() == CONFIG_RULE and s.refresh_statistic == "kl_topk_token_mean"
    assert s.refresh_rule().describe(s.refresh_statistic).startswith(
        "the latest 5-step mean of top-k renormalised KL < 0.3 x its value at the phase's first")
    assert cfg.wandb.run_name == "opd-topk32-rkl-refresh-ratio0.3-entw0.3-loopcd-1p4b"


def test_topk_w05_config_is_the_topk_config_with_w_and_ratio_05(env):
    new, base = _naming_free(TOPK_W05), _naming_free(TOPK_CONFIG)
    assert new["opd"].pop("omega") == 0.5 and base["opd"].pop("omega") == 0.3
    assert new["opd"].pop("refresh_phase_ratio") == 0.5
    assert base["opd"].pop("refresh_phase_ratio") == 0.3
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(TOPK_W05)))
    s = rcfg.opd_settings(cfg)
    assert s.pure_distillation and s.refresh_teacher and s.boost_cap is None
    assert s.omega_entropy_scaled is True
    assert (s.omega, s.estimator, s.divergence, s.topk) == (0.5, "topk", "reverse", 32)
    assert s.refresh_rule() == W05_RULE and s.refresh_statistic == "kl_topk_token_mean"
    assert cfg.wandb.run_name == "opd-topk32-rkl-refresh-ratio0.5-entw0.5-loopcd-1p4b"


def test_topk_w05_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(TOPK_W05)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**COEF_DEFAULTS, **SAMPLED_SECTION, "estimator": "topk",
                                  "topk": 32, "omega": 0.5, "teacher": "refresh",
                                  "refresh_phase_ratio": 0.5, "refresh_window": 5,
                                  "omega_entropy_scaled": True}
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    assert resolved["verl_overrides"]["data"]["train_batch_size"] == 64
    policy = resolved["reference_policy"]
    assert policy.startswith(
        "opd teacher (refreshed anchor, KL on the teacher's top-32 tokens, renormalised): "), policy
    assert "0.5 x its value at the phase's first step" in policy
    assert "w of the phase after a refresh = 0.5 x min(1, H / H_0)" in policy


@pytest.mark.parametrize("config,section,policy_start,run_name", [
    (CONFIG, SAMPLED_SECTION, "opd teacher (refreshed anchor): ",
     "opd-sampled-refresh-ratio0.3-entw0.3-loopcd-1p4b"),
    (TOPK_CONFIG, {**SAMPLED_SECTION, "estimator": "topk", "topk": 32},
     "opd teacher (refreshed anchor, KL on the teacher's top-32 tokens, renormalised): ",
     "opd-topk32-rkl-refresh-ratio0.3-entw0.3-loopcd-1p4b"),
])
def test_dry_run(env, capsys, monkeypatch, config, section, policy_start, run_name):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(config)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**COEF_DEFAULTS, **section, "omega": 0.3, "teacher": "refresh",
                                  "refresh_phase_ratio": 0.3, "refresh_window": 5,
                                  "omega_entropy_scaled": True}
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    policy = resolved["reference_policy"]
    assert policy.startswith(policy_start), policy
    assert "0.3 x its value at the phase's first step" in policy
    assert "w of the phase after a refresh = 0.3 x min(1, H / H_0)" in policy
    assert resolved["config"]["wandb"]["run_name"] == run_name


@pytest.mark.parametrize("config", [CONFIG, TOPK_CONFIG])
def test_32x8_configs_change_only_the_batch(env, config):
    small, base = _naming_free(SMALL[config]), _naming_free(config)
    assert base["args"].pop("num_prompts_per_batch") == 64
    assert small["args"].pop("num_prompts_per_batch") == 32
    for cfg, prompts in ((base, 64), (small, 32)):
        data = cfg["verl_overrides"]["data"]
        actor = cfg["verl_overrides"]["actor_rollout_ref"]["actor"]
        assert data.pop("train_batch_size") == prompts
        assert actor.pop("ppo_mini_batch_size") == prompts
        assert cfg["args"]["num_generations"] == 8
        assert cfg["args"]["gradient_accumulation_steps"] == 1
    assert small == base
    cfg = rcfg.load_config(str(paths.config_file(SMALL[config])))
    assert rcfg.opd_settings(cfg).refresh_rule() == CONFIG_RULE
    assert cfg.wandb.run_name.endswith("-refresh-ratio0.3-entw0.3-32x8-loopcd-1p4b")


@pytest.mark.parametrize("config", sorted(SMALL.values()))
def test_32x8_dry_run(env, capsys, monkeypatch, config):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(config)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["verl_overrides"]["data"]["train_batch_size"] == 32
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["ppo_mini_batch_size"] == 32
    assert resolved["vendor_args"]["num_prompts_per_batch"] == 32
    assert resolved["vendor_args"]["num_generations"] == 8
    assert ar["actor"]["opd"]["refresh_phase_ratio"] == 0.3
    assert ar["actor"]["opd"]["omega_entropy_scaled"] is True


def test_topk_w05_32x8_config_changes_only_the_batch(env):
    small, base = _naming_free(TOPK_W05_SMALL), _naming_free(TOPK_W05)
    assert base["args"].pop("num_prompts_per_batch") == 64
    assert small["args"].pop("num_prompts_per_batch") == 32
    for cfg, prompts in ((base, 64), (small, 32)):
        assert cfg["verl_overrides"]["data"].pop("train_batch_size") == prompts
        actor = cfg["verl_overrides"]["actor_rollout_ref"]["actor"]
        assert actor.pop("ppo_mini_batch_size") == prompts
        assert cfg["args"]["num_generations"] == 8
        assert cfg["args"]["gradient_accumulation_steps"] == 1
    assert small == base
    cfg = rcfg.load_config(str(paths.config_file(TOPK_W05_SMALL)))
    assert rcfg.opd_settings(cfg).refresh_rule() == W05_RULE
    assert cfg.wandb.run_name == "opd-topk32-rkl-refresh-ratio0.5-entw0.5-32x8-loopcd-1p4b"


def test_topk_w05_32x8_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(TOPK_W05_SMALL)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["verl_overrides"]["data"]["train_batch_size"] == 32
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["ppo_mini_batch_size"] == 32
    assert resolved["vendor_args"]["num_prompts_per_batch"] == 32
    assert resolved["vendor_args"]["num_generations"] == 8
    opd_section = ar["actor"]["opd"]
    assert (opd_section["omega"], opd_section["refresh_phase_ratio"]) == (0.5, 0.5)
    assert opd_section["omega_entropy_scaled"] is True and opd_section["topk"] == 32
