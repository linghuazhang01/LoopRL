"""OPD (looprl_method.opd): teacher, gradient, loss, settings and config wiring (CPU)."""

import argparse
import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from looprl_method import opd
from rltt_baseline import config as rcfg
from rltt_baseline import loop_cd, paths, plc
from rltt_baseline.ouro_rltt.rltt_per_loop import extrap_token_stats, per_loop_token_stats

# Native verl 0.9.1 requires an explicit validation parquet even for config-only dry runs.
VAL_FILE = "verl_overrides.data.val_files=[math500.parquet]"

CONFIG = paths.config_file("opd_loopcd_1p4b_8gpu.yaml")
ENV = {
    "LOOPRL_OURO_DIR": "/models/Ouro-1.4B-Thinking",
    "LOOPRL_MODEL_DIR": "/models/Ouro-1.4B-Thinking-RLTT",
    "LOOPRL_TRAIN_FILE": "/data/deepmath_level6.parquet",
    "LOOPRL_TRAIN_FILE_2P6B": "/data/train_8417.parquet",
    "LOOPRL_MATH500_JSONL": "/data/math500.jsonl",
    "LOOPRL_OUTPUT_DIR": "/out/opd",
    "LOOPRL_ENV_FILE": "/nonexistent/env.local",  # never read a real env.local in tests
}
V, H, B, S, T = 11, 6, 2, 5, 4
SAMPLED_SECTION = {"enabled": True, "omega": 0.5, "ref_loop": 1, "estimator": "sampled",
                   "divergence": "reverse"}
# filled in by the launcher (pure OPD, frozen teacher); the refresh / sharpened-teacher keys
# (2026-12-02, refresh rule 2026-12-03) are present with their defaults in every resolved opd
# section
EXTRA_DEFAULTS = {"refresh_threshold": None, "refresh_ratio": None, "refresh_window": 5,
                  "sharpen_only": False, "student_loop": None, "topk": None,
                  "boost_cap": None, "refresh_phase_ratio": None,
                  "omega_entropy_scaled": False, "reward_baseline": True}
COEF_DEFAULTS = {"rl_coef": 0.0, "kd_coef": 1.0, "teacher": "frozen", **EXTRA_DEFAULTS}


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


def _close(a, b, **kw):
    torch.testing.assert_close(a, b, atol=kw.get("atol", 1e-5), rtol=kw.get("rtol", 1e-5))


def _loops():
    g = torch.Generator().manual_seed(42)
    head = torch.nn.Linear(H, V, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(V, H, generator=g))
    hiddens = [torch.randn(B, S, H, generator=g) for _ in range(T)]
    labels = torch.randint(0, V, (B, S), generator=g)
    return head, hiddens, labels


def _teacher(hiddens, head, labels, settings):
    """What the frozen teacher engine computes: the per-loop forward with teacher_model_kwargs."""
    kw = settings.teacher_model_kwargs()
    assert kw["return_extrap_log_probs"] is True
    with torch.no_grad():
        return extrap_token_stats(hiddens, head, labels, omega=kw["extrap_omega"],
                                  ref_loop=kw["extrap_ref_loop"], adaptive=kw["extrap_adaptive"],
                                  delta_cap=kw["extrap_delta_cap"],
                                  ref_grad=kw["extrap_ref_grad"])["log_probs"]


# ---------- teacher ----------

@pytest.mark.parametrize("omega,ref_loop", [(0.5, 1), (0.3, 1), (1.0, 2)])
def test_teacher_is_distribution_4_plus_w_times_4_minus_1_in_log_space(omega, ref_loop):
    head, hiddens, labels = _loops()
    settings = opd.OPDSettings(enabled=True, omega=omega, ref_loop=ref_loop)
    got = _teacher(hiddens, head, labels, settings)
    log4 = F.log_softmax(head(hiddens[-1]), -1)
    log_r = F.log_softmax(head(hiddens[ref_loop - 1]), -1)
    expected = F.log_softmax(log4 + omega * (log4 - log_r), -1)
    _close(got, expected.gather(-1, labels.unsqueeze(-1)).squeeze(-1))
    # the same distribution LoopCD decodes with (fixed strength, logit form, no clip)
    cd = loop_cd.guided_logprobs(head(hiddens[-1]), head(hiddens[ref_loop - 1]),
                                 loop_cd.LoopCDConfig(ref_loop=ref_loop, omega=omega))
    _close(got, cd.gather(-1, labels.unsqueeze(-1)).squeeze(-1))


def test_omega_zero_teacher_is_the_base_last_loop():
    head, hiddens, labels = _loops()
    got = _teacher(hiddens, head, labels, opd.OPDSettings(enabled=True, omega=0.0))
    log_probs, _ = per_loop_token_stats(hiddens, head, labels)
    _close(got, log_probs[-1])


# ---------- gradient: per-token reverse KL ----------

def test_expected_gradient_is_the_reverse_kl_gradient():
    """sum_y p(y) * grad loss(y) = grad KL(p || t) on the student logits (y ~ p, on-policy)."""
    g = torch.Generator().manual_seed(42)
    z = torch.randn(V, generator=g, requires_grad=True)
    log_t = F.log_softmax(torch.randn(V, generator=g), -1)
    log_p = F.log_softmax(z, -1)
    expected = torch.zeros(V)
    for y in range(V):
        lp = log_p[y].reshape(1, 1)
        loss, _ = opd.opd_policy_loss(lp, lp.detach(), log_t[y].reshape(1, 1),
                                      torch.ones(1, 1), 0.2)
        grad, = torch.autograd.grad(loss, z, retain_graph=True)
        expected += log_p[y].detach().exp() * grad
    kl = (log_p.exp() * (log_p - log_t)).sum()
    kl_grad, = torch.autograd.grad(kl, z)
    _close(expected, kl_grad, atol=1e-6)


def test_teacher_equal_to_student_gives_no_step():
    log_prob = (torch.rand(B, S) * -2).requires_grad_()
    loss, _ = opd.opd_policy_loss(log_prob, log_prob.detach(), log_prob.detach(),
                                  torch.ones(B, S), 0.2)
    grad, = torch.autograd.grad(loss, log_prob)
    _close(grad, torch.zeros(B, S))


# ---------- loss ----------

def _batch():
    torch.manual_seed(42)
    log_prob = (torch.rand(B, S) * -2).requires_grad_()
    old = log_prob.detach() - 0.01
    teacher = old + torch.randn(B, S) * 0.5
    mask = torch.ones(B, S)
    mask[1, -2:] = 0
    return log_prob, old, teacher, mask


@pytest.mark.parametrize("row_div", [None, torch.tensor([3.0, 2.0])])
def test_loss_is_ppo_with_the_token_advantage_teacher_minus_old(row_div):
    log_prob, old, teacher, mask = _batch()
    ours, _ = opd.opd_policy_loss(log_prob, old, teacher, mask, 0.2, row_div=row_div)
    ref, _ = plc.grpo_policy_loss(log_prob, old, teacher - old, mask, 0.2, row_div=row_div)
    _close(ours, ref)
    _close(opd.opd_advantages(teacher, old), teacher - old)


def test_shape_mismatch_is_refused():
    log_prob, old, teacher, mask = _batch()
    with pytest.raises(ValueError, match="do not match"):
        opd.opd_policy_loss(log_prob, old, teacher[:, :-1], mask, 0.2)


def test_stats():
    teacher = torch.tensor([[-1.0, -2.0, -0.5]])
    old = torch.tensor([[-1.5, -1.0, -0.5]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    stats = opd.opd_stats(teacher, old, mask)
    assert stats["opd/reverse_kl_k1"] == pytest.approx(((-1.5 + 1.0) + (-1.0 + 2.0)) / 2)
    r = torch.tensor([0.5, -1.0])
    assert stats["opd/reverse_kl_k3"] == pytest.approx(float((r.exp() - 1 - r).mean()))
    assert stats["opd/teacher_prefers_frac"] == pytest.approx(0.5)
    assert stats["opd/teacher_log_prob"] == pytest.approx(-1.5)
    assert stats["opd/student_log_prob"] == pytest.approx(-1.25)
    assert "opd/teacher_entropy" not in stats  # sampled / k2 without the engine's entropy


def test_stats_teacher_entropy():
    """sampled / k2: the teacher engine's per-position entropy of pi_T, token mean over the
    response; the other statistics are unchanged."""
    teacher = torch.tensor([[-1.0, -2.0, -0.5]])
    old = torch.tensor([[-1.5, -1.0, -0.5]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    entropy = torch.tensor([[0.3, 0.5, 9.0]])  # the masked position must not count
    stats = opd.opd_stats(teacher, old, mask, teacher_entropy=entropy)
    assert stats["opd/teacher_entropy"] == pytest.approx(0.4)
    base = opd.opd_stats(teacher, old, mask)
    assert {k: v for k, v in stats.items() if k != "opd/teacher_entropy"} == base
    with pytest.raises(ValueError, match="teacher entropy"):
        opd.opd_stats(teacher, old, mask, teacher_entropy=entropy[:, :2])


def test_teacher_engine_entropy_is_the_teacher_distribution_entropy():
    """The entropy the teacher forward returns (``extrap_token_stats``, which the engine now
    forwards as ``teacher_entropy``) is -sum q log q of the teacher it scores, with the bound."""
    from rltt_baseline.ouro_rltt.rltt_per_loop import extrap_token_stats, opd_teacher_log_probs

    g = torch.Generator().manual_seed(42)
    vocab, hidden = 11, 6
    head = torch.nn.Linear(hidden, vocab, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(vocab, hidden, generator=g))
    loops = [torch.randn(2, 5, hidden, generator=g) for _ in range(4)]
    labels = torch.randint(0, vocab, (2, 5), generator=g)
    for cap in (None, 1.5):
        out = extrap_token_stats(loops, head, labels, omega=0.5, ref_loop=1, boost_cap=cap)
        log_q = opd_teacher_log_probs(head(loops[0]), head(loops[-1]), 0.5, boost_cap=cap)
        _close(out["entropy"], -(log_q.exp() * log_q).sum(-1))
        _close(out["log_probs"], log_q.gather(-1, labels.unsqueeze(-1)).squeeze(-1))


# ---------- settings ----------

def test_settings_defaults_and_conversions():
    s = opd.OPDSettings.from_mapping({"enabled": True, "omega": 1})
    assert s.omega == 1.0 and s.ref_loop == 1
    assert opd.OPDSettings() == opd.OPDSettings(enabled=False, omega=0.5, ref_loop=1)
    kw = s.teacher_model_kwargs()
    assert kw == {"return_extrap_log_probs": True, "extrap_omega": 1.0, "extrap_ref_loop": 1,
                  "extrap_adaptive": False, "extrap_delta_cap": None, "extrap_ref_grad": False}


@pytest.mark.parametrize("values,error,match", [
    ({"omega": -0.1}, ValueError, "omega"),
    ({"ref_loop": 0}, ValueError, "ref_loop"),
    ({"ref_loop": 1.5}, TypeError, "integer"),
    ({"enabled": 1}, TypeError, "bool"),
    ({"omega": "0.5"}, TypeError, "number"),
    ({"adaptive": True}, KeyError, "unknown opd keys"),
    ({"estimator": "topk"}, ValueError, "estimator"),
    ({"estimator": "full", "divergence": "js"}, ValueError, "divergence"),
    ({"divergence": "forward"}, ValueError, "reverse KL only"),
    ({"estimator": 1}, TypeError, "string"),
    ({"estimator": "k2", "divergence": "forward"}, ValueError, "reverse KL only"),
    ({"rl_coef": -1.0}, ValueError, "rl_coef"),
    ({"kd_coef": float("nan")}, ValueError, "kd_coef"),
    ({"kd_coef": float("inf")}, ValueError, "kd_coef"),
    ({"rl_coef": "1"}, TypeError, "number"),
    ({"rl_coef": True}, TypeError, "number"),
    ({"rl_coef": 0, "kd_coef": 0}, ValueError, "both 0"),
])
def test_settings_validation(values, error, match):
    with pytest.raises(error, match=match):
        opd.OPDSettings.from_mapping(values)


def test_ref_loop_is_checked_against_the_depth():
    with pytest.raises(ValueError, match="< the 4 loops"):
        opd.OPDSettings(ref_loop=4).validate(4)


# ---------- config and launcher ----------

def test_config_is_opd_with_omega_half(env):
    cfg = rcfg.load_config(str(CONFIG))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(enabled=True, omega=0.5, ref_loop=1)
    assert cfg.trainer == "rltt" and cfg.rollout.kv_layout == "full"
    assert not rcfg.plc_settings(cfg).enabled and not rcfg.extrap_settings(cfg).enabled
    assert rcfg.looprl_method(cfg) == "opd"
    for name, method in (("grpo_baseline_1p4b_8gpu.yaml", "grpo"),
                         ("rltt_baseline_1p4b_8gpu.yaml", "rltt"),
                         ("plc_grpo_loopaux_1p4b_8gpu.yaml", "plc"),
                         ("extrap_grpo_loopcd_1p4b_8gpu.yaml", "extrap"),
                         ("grpo_baseline_8gpu.yaml", "grpo")):
        other = rcfg.load_config(str(paths.config_file(name)))
        assert not rcfg.opd_settings(other).enabled, name
        assert rcfg.looprl_method(other) == method, name


def test_config_sections_are_documented():
    assert "opd" in rcfg.SECTIONS and "opd" in rcfg.DICT_SECTIONS
    assert "``opd``" in rcfg.__doc__


def _args(**kw):
    values = {"use_rltt_model": True, "loop_weighting": "uniform", "total_ut_steps": 4, **kw}
    return SimpleNamespace(**values)


def test_overrides_pass_the_section_and_leave_the_rollout_alone(env):
    cfg = rcfg.load_config(str(CONFIG))
    base = rcfg.verl_overrides(cfg)
    overrides = rcfg.add_opd_overrides(cfg, base, _args())
    ar = overrides["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**SAMPLED_SECTION, **COEF_DEFAULTS}
    # the rollout is the ordinary last loop: same rollout and model settings as without OPD
    assert ar["rollout"] == base["actor_rollout_ref"]["rollout"]
    assert "external_lib" not in ar["model"]
    assert rcfg.reference_policy_status("rltt", overrides).startswith("opd teacher")
    off = rcfg.load_config(str(CONFIG), ["opd.enabled=false"])
    assert rcfg.add_opd_overrides(off, rcfg.verl_overrides(off), _args()) == \
        rcfg.verl_overrides(off)


@pytest.mark.parametrize("cli,args,match", [
    (["plc.enabled=true"], {}, "different methods"),
    (["extrap.enabled=true"], {}, "different methods"),
    (["trainer=grpo"], {}, "trainer=rltt"),
    (["opd.ref_loop=4"], {}, "< the 4 loops"),
    ([], {"use_rltt_model": False}, "use_rltt_model"),
    ([], {"loop_weighting": "learned"}, "learned"),
])
def test_conflicting_settings_are_refused(env, cli, args, match):
    cfg = rcfg.load_config(str(CONFIG), cli)
    with pytest.raises(ValueError, match=match):
        rcfg.add_opd_overrides(cfg, rcfg.verl_overrides(cfg), _args(**args))


def _clean_launch_env(monkeypatch):
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "PYTHONPATH"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(sys, "path", list(sys.path))


def test_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(CONFIG), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**SAMPLED_SECTION, **COEF_DEFAULTS}
    # user 2026-12-20 (drgrpo before)
    assert ar["loss_agg"] == {"mode": "global-token-mean", "norm_len": None}
    assert "plc" not in ar["actor"] and "extrap" not in ar["actor"]
    assert "engine_kwargs" not in ar["rollout"]  # no LoopCD rollout
    assert resolved["config"]["opd"]["enabled"] is True
    assert resolved["reference_policy"].startswith("opd teacher")


def test_verl_061_training_launch_is_refused(env, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    monkeypatch.setattr(launch, "policy_violations", lambda *a, **k: [])
    monkeypatch.setattr(launch, "wandb_key_problem", lambda *a, **k: None)
    monkeypatch.setattr(launch, "runtime_status",
                        lambda: {"installed": {"verl": "0.6.1"}, "target_versions_match": False})
    with pytest.raises(SystemExit, match="verl 0.9.1"):
        launch.main(["--config", str(CONFIG)])


# ---------- verl 0.9 objective ----------

def test_native_objective_matches_the_loss_and_ignores_the_reward():
    from rltt_baseline.verl09_losses import objective

    log_prob, old, teacher, mask = _batch()
    ell = torch.cat([(torch.rand(B, S, T - 1) * -2), log_prob.detach().unsqueeze(-1)], -1)
    ell.requires_grad_()
    output = dict(log_probs=ell[..., -1], entropy=torch.zeros(B, S), per_loop_log_probs=ell,
                  per_loop_entropies=torch.zeros(B, S, T))
    batch = dict(old_log_probs=old, response_mask=mask, teacher_log_probs=teacher,
                 advantages=torch.tensor([[1.0] * S, [-0.5] * S]))
    settings = dict(method="opd", opd=dict(enabled=True, omega=0.5),
                    loss_agg=dict(mode="drgrpo", norm_len=16))
    actual, metrics = objective(dict(clip_ratio=0.2), settings, output, batch)
    from rltt_baseline import loss_agg
    row_div = loss_agg.row_divisors(loss_agg.LossAggSettings(mode="drgrpo", norm_len=16), mask)
    expected, _ = opd.opd_policy_loss(ell[..., -1], old, teacher, mask, 0.2, row_div=row_div)
    _close(actual, expected)
    _close(torch.autograd.grad(actual, ell, retain_graph=True)[0],
           torch.autograd.grad(expected, ell)[0])
    assert metrics["opd/reverse_kl_k1"] == pytest.approx(
        float(((old - teacher) * mask).sum() / mask.sum()))
    # the GRPO advantages of the batch do not enter the loss
    batch["advantages"] = -batch["advantages"]
    again, _ = objective(dict(clip_ratio=0.2), settings, output, batch)
    _close(again, actual)


def test_native_objective_requires_the_teacher():
    from rltt_baseline.verl09_losses import objective

    log_prob, old, _, mask = _batch()
    ell = log_prob.unsqueeze(-1).expand(B, S, T)
    output = dict(log_probs=log_prob, entropy=torch.zeros(B, S), per_loop_log_probs=ell,
                  per_loop_entropies=torch.zeros(B, S, T))
    batch = dict(old_log_probs=old, response_mask=mask, advantages=torch.zeros(B, S))
    with pytest.raises(ValueError, match="teacher_log_probs"):
        objective({}, dict(method="opd", opd=dict(enabled=True)), output, batch)


def test_config_differs_from_extrap_only_in_the_method(env):
    ext = OmegaConf.to_container(rcfg.load_config(str(paths.config_file(
        "extrap_grpo_loopcd_1p4b_8gpu.yaml"))))
    cfg = OmegaConf.to_container(rcfg.load_config(str(CONFIG)))
    assert cfg.pop("opd") == SAMPLED_SECTION
    assert ext.pop("extrap")["enabled"] is True
    assert cfg.pop("extrap") == {} and ext.pop("opd") == {}  # load_config fills empty sections
    assert cfg.pop("loss_agg") == {"mode": "global-token-mean"}
    assert ext.pop("loss_agg") == {"mode": "seq-mean-token-mean"}
    for key in ("run_name", "tags"):
        cfg["wandb"].pop(key)
        ext["wandb"].pop(key)
    assert cfg == ext


# ---------- full-vocabulary estimator ----------

FULL_CONFIGS = {"reverse": paths.config_file("opd_full_rkl_loopcd_1p4b_8gpu.yaml"),
                "forward": paths.config_file("opd_full_fkl_loopcd_1p4b_8gpu.yaml")}
ELPO_CONFIG = paths.config_file("elpo_online_rkl_loopcd_1p4b_8gpu.yaml")


def _student_teacher(requires_grad=True):
    g = torch.Generator().manual_seed(42)
    s_head = torch.nn.Linear(H, V, bias=False)
    t_head = torch.nn.Linear(H, V, bias=False)
    with torch.no_grad():
        s_head.weight.copy_(torch.randn(V, H, generator=g))
        t_head.weight.copy_(torch.randn(V, H, generator=g))
    student = torch.randn(B, S, H, generator=g, requires_grad=requires_grad)
    t_ref, t_last = (torch.randn(B, S, H, generator=g) for _ in range(2))
    return s_head, t_head, student, t_ref, t_last


def _manual_kl(s_head, t_head, student, t_ref, t_last, omega, divergence, temperature=1.0):
    from rltt_baseline.ouro_rltt.rltt_per_loop import kd_divergence

    log4 = F.log_softmax(t_head(t_last).float(), -1)
    log1 = F.log_softmax(t_head(t_ref).float(), -1)
    log_q = F.log_softmax((log4 + omega * (log4 - log1)) / temperature, -1).detach()
    log_p = F.log_softmax(s_head(student).float() / temperature, -1)
    return kd_divergence(log_p, log_q, divergence), log_p, log_q


def test_full_teacher_is_loop_cd_over_the_whole_vocabulary():
    from rltt_baseline.ouro_rltt.rltt_per_loop import opd_teacher_log_probs

    z1, z4 = torch.randn(B, S, V), torch.randn(B, S, V)
    got = opd_teacher_log_probs(z1, z4, 0.5)
    _close(got, loop_cd.guided_logprobs(z4, z1, loop_cd.LoopCDConfig(omega=0.5)))
    _close(got.exp().sum(-1), torch.ones(B, S))


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_full_kd_values_and_stats(divergence, temperature):
    from rltt_baseline.ouro_rltt.rltt_per_loop import kd_divergence, opd_full_kd

    s_head, t_head, student, t_ref, t_last = _student_teacher(requires_grad=False)
    out = opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, divergence,
                      temperature=temperature, chunk_size=2)
    kd, log_p, log_q = _manual_kl(s_head, t_head, student, t_ref, t_last, 0.5, divergence,
                                  temperature)
    other = "forward" if divergence == "reverse" else "reverse"
    _close(out["kd"], kd)
    _close(out["kl_other"], kd_divergence(log_p, log_q, other))
    _close(out["teacher_entropy"], -(log_q.exp() * log_q).sum(-1))
    _close(out["top1_agree"], (log_p.argmax(-1) == log_q.argmax(-1)).float())
    assert torch.all(out["kd"] >= -1e-6)


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
def test_full_kd_gradient_reaches_the_student_only(divergence):
    from rltt_baseline.ouro_rltt.rltt_per_loop import opd_full_kd

    s_head, t_head, student, t_ref, t_last = _student_teacher()
    t_ref.requires_grad_()
    results = []
    for chunk in (None, 2):  # chunking and checkpointing change neither values nor gradients
        out = opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, divergence,
                          chunk_size=chunk)
        grads = torch.autograd.grad(out["kd"].sum(), [student, s_head.weight, t_ref,
                                                      t_head.weight], allow_unused=True)
        results.append((out["kd"].detach(), grads))
    kd, _, _ = _manual_kl(s_head, t_head, student, t_ref, t_last, 0.5, divergence)
    ref_grads = torch.autograd.grad(kd.sum(), [student, s_head.weight])
    for value, grads in results:
        _close(value, kd.detach())
        _close(grads[0], ref_grads[0])
        _close(grads[1], ref_grads[1])
        assert grads[2] is None and grads[3] is None  # the teacher gets no gradient


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
def test_full_kd_logit_step(divergence):
    """Minus the gradient on the student logits: forward q - p, reverse -p (log p - log q - KL)."""
    from rltt_baseline.ouro_rltt.rltt_per_loop import kd_logit_step, opd_full_kd

    z = torch.randn(1, 1, V, requires_grad=True)
    z1, z4 = torch.randn(1, 1, V), torch.randn(1, 1, V)
    out = opd_full_kd(z, z1, z4, torch.nn.Identity(), torch.nn.Identity(), 0.5, divergence)
    grad, = torch.autograd.grad(out["kd"].sum(), z)
    log_q = F.log_softmax(1.5 * F.log_softmax(z4, -1) - 0.5 * F.log_softmax(z1, -1), -1)
    _close(-grad, kd_logit_step(F.log_softmax(z, -1).detach(), log_q, divergence))


def test_full_kd_refuses_mismatched_positions():
    from rltt_baseline.ouro_rltt.rltt_per_loop import opd_full_kd

    s_head, t_head, student, t_ref, t_last = _student_teacher(requires_grad=False)
    with pytest.raises(ValueError, match="same positions"):
        opd_full_kd(student, t_ref[:, :-1], t_last, s_head, t_head, 0.5)


def test_full_settings_and_student_kwargs():
    s = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "full",
                                      "divergence": "forward"})
    assert s.full_vocab and s.omega == 0.5
    assert s.student_model_kwargs() == {"return_opd_kd": True, "opd_omega": 0.5,
                                        "opd_divergence": "forward"}
    assert not opd.OPDSettings().full_vocab


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
def test_full_configs(env, divergence):
    cfg = rcfg.load_config(str(FULL_CONFIGS[divergence]))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(enabled=True, omega=0.5, ref_loop=1,
                                                     estimator="full", divergence=divergence)
    assert rcfg.looprl_method(cfg) == "opd" and cfg.trainer == "rltt"
    # every response token the same weight (user 2026-12-20; LoopOPD's per-response mean before)
    assert rcfg.loss_agg_settings(cfg).mode == "global-token-mean"
    assert "norm_len" not in cfg.loss_agg
    # the user's settings (2026-11-22): 100 steps, 512 rollouts per step, top-p 1, temperature 1
    assert cfg.args.max_steps == 100
    assert cfg.args.num_prompts_per_batch * cfg.args.num_generations == 512
    assert cfg.args.temperature == 1.0
    assert cfg.verl_overrides.actor_rollout_ref.rollout.top_p == 1.0
    assert cfg.args.train_file == ENV["LOOPRL_TRAIN_FILE"]
    overrides = rcfg.add_opd_overrides(cfg, rcfg.verl_overrides(cfg), _args())
    assert overrides["actor_rollout_ref"]["actor"]["opd"]["estimator"] == "full"
    assert rcfg.reference_policy_status("rltt", overrides).startswith(
        "opd teacher (full vocabulary)")


def test_full_configs_differ_only_in_the_divergence(env):
    rkl = OmegaConf.to_container(rcfg.load_config(str(FULL_CONFIGS["reverse"])))
    fkl = OmegaConf.to_container(rcfg.load_config(str(FULL_CONFIGS["forward"])))
    assert rkl["opd"].pop("divergence") == "reverse" and fkl["opd"].pop("divergence") == "forward"
    for cfg in (rkl, fkl):
        cfg["wandb"].pop("run_name")
        cfg["wandb"].pop("tags")
    assert rkl == fkl
    sampled = OmegaConf.to_container(rcfg.load_config(str(CONFIG)))
    assert sampled["opd"].pop("estimator") == "sampled" and rkl["opd"].pop("estimator") == "full"
    sampled["opd"].pop("divergence")
    # every pure-OPD config: global-token-mean (user 2026-12-20)
    assert sampled.pop("loss_agg") == rkl.pop("loss_agg") == {"mode": "global-token-mean"}
    for cfg in (sampled,):
        cfg["wandb"].pop("run_name")
        cfg["wandb"].pop("tags")
    assert sampled == rkl


def test_full_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(FULL_CONFIGS["forward"]), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {"enabled": True, "omega": 0.5, "ref_loop": 1,
                                  "estimator": "full", "divergence": "forward", **COEF_DEFAULTS}
    assert ar["loss_agg"] == {"mode": "global-token-mean", "norm_len": None}
    assert resolved["reference_policy"].startswith("opd teacher (full vocabulary)")
    assert resolved["policy_violations"] is not None


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
def test_native_objective_full(divergence):
    from rltt_baseline import loss_agg
    from rltt_baseline.verl09_losses import objective

    _, old, _, mask = _batch()
    kd = (torch.rand(B, S) + 0.1).requires_grad_()
    other = torch.rand(B, S)
    ell = torch.rand(B, S, T) * -2
    output = dict(log_probs=ell[..., -1], entropy=torch.zeros(B, S), per_loop_log_probs=ell,
                  per_loop_entropies=torch.zeros(B, S, T), opd_kd=kd, opd_kl_other=other,
                  opd_teacher_entropy=torch.ones(B, S), opd_top1_agree=torch.ones(B, S))
    batch = dict(old_log_probs=old, response_mask=mask, advantages=torch.ones(B, S))
    settings = dict(method="opd", opd=dict(enabled=True, estimator="full", divergence=divergence),
                    loss_agg=dict(mode="drgrpo", norm_len=16))
    actual, metrics = objective(dict(clip_ratio=0.2), settings, output, batch)
    row_div = loss_agg.row_divisors(loss_agg.LossAggSettings(mode="drgrpo", norm_len=16), mask)
    _close(actual, plc.agg_term(kd, mask, "token-mean", row_div))
    _close(torch.autograd.grad(actual, kd)[0], mask / (B * 16))
    mean = lambda x: float((x * mask).sum() / mask.sum())  # noqa: E731
    used, unused = ("opd/reverse_kl", "opd/forward_kl")
    if divergence == "forward":
        used, unused = unused, used
    assert metrics[used] == pytest.approx(mean(kd.detach()))
    assert metrics[unused] == pytest.approx(mean(other))
    assert metrics["opd/top1_agree"] == pytest.approx(1.0)
    del output["opd_kd"]
    with pytest.raises(ValueError, match="opd_kd"):
        objective({}, settings, output, batch)


# ---------- k2 estimator and the GRPO term (KDRL, arXiv 2506.02208) ----------

K2_SECTION = dict(enabled=True, omega=0.5, estimator="k2", rl_coef=1.0, kd_coef=0.01)


def test_k2_value_and_per_sample_gradient():
    log_prob, _, teacher, mask = _batch()
    loss, metrics = opd.opd_k2_loss(log_prob, teacher, mask)
    r = teacher - log_prob.detach()
    _close(loss, (0.5 * r.square() * mask).sum() / mask.sum())
    # d(R^2 / 2) / d log p = -R: the REINFORCE step with the per-token reward R
    _close(torch.autograd.grad(loss, log_prob)[0], -r * mask / mask.sum())
    assert metrics == {"loss_term/kd": pytest.approx(loss.item()), "loss_term/pg": 0.0}


def test_k2_expected_gradient_is_the_reverse_kl_gradient():
    """sum_y p(y) * grad k2(y) = grad KL(p || t) on the student logits (y ~ p, on-policy)."""
    g = torch.Generator().manual_seed(42)
    z = torch.randn(V, generator=g, requires_grad=True)
    log_t = F.log_softmax(torch.randn(V, generator=g), -1)
    log_p = F.log_softmax(z, -1)
    expected = torch.zeros(V)
    for y in range(V):
        loss, _ = opd.opd_k2_loss(log_p[y].reshape(1, 1), log_t[y].reshape(1, 1),
                                  torch.ones(1, 1))
        grad, = torch.autograd.grad(loss, z, retain_graph=True)
        expected += log_p[y].detach().exp() * grad
    kl = (log_p.exp() * (log_p - log_t)).sum()
    kl_grad, = torch.autograd.grad(kl, z)
    _close(expected, kl_grad, atol=1e-6)


def test_k2_and_sampled_take_the_same_on_policy_step():
    log_prob, _, teacher, mask = _batch()
    k2, _ = opd.opd_k2_loss(log_prob, teacher, mask)
    ppo, _ = opd.opd_policy_loss(log_prob, log_prob.detach(), teacher, mask, 0.2)
    _close(torch.autograd.grad(k2, log_prob)[0], torch.autograd.grad(ppo, log_prob)[0])


def test_k2_teacher_equal_to_student_gives_no_step_and_shapes_are_checked():
    log_prob = (torch.rand(B, S) * -2).requires_grad_()
    loss, _ = opd.opd_k2_loss(log_prob, log_prob.detach(), torch.ones(B, S))
    _close(torch.autograd.grad(loss, log_prob)[0], torch.zeros(B, S))
    with pytest.raises(ValueError, match="do not match"):
        opd.opd_k2_loss(log_prob, log_prob.detach()[:, :-1], torch.ones(B, S))


def test_k2_settings():
    s = opd.OPDSettings.from_mapping(K2_SECTION)
    assert s.sampled_teacher and not s.full_vocab and not s.pure_distillation
    assert (s.rl_coef, s.kd_coef) == (1.0, 0.01)
    assert s.teacher_model_kwargs() == opd.OPDSettings().teacher_model_kwargs()
    assert opd.OPDSettings().pure_distillation and opd.OPDSettings().sampled_teacher
    assert not opd.OPDSettings(estimator="full").sampled_teacher
    assert "rl_coef=1.0 kd_coef=0.01" in s.describe()


@pytest.mark.parametrize("estimator", ["sampled", "k2", "full"])
@pytest.mark.parametrize("rl_coef,kd_coef", [(1.0, 0.01), (0.0, 0.5), (2.0, 1.0), (1.0, 0.0)])
def test_joint_loss_is_rl_coef_grpo_plus_kd_coef_divergence(estimator, rl_coef, kd_coef):
    log_prob, old, teacher, mask = _batch()
    adv = torch.tensor([[1.0] * S, [-0.5] * S])
    kd = torch.rand(B, S) + 0.1
    row_div = torch.tensor([3.0, 2.0])
    s = opd.OPDSettings(enabled=True, estimator=estimator, rl_coef=rl_coef, kd_coef=kd_coef)
    loss, metrics = opd.opd_loss(s, log_prob, old, mask, 0.2, advantages=adv,
                                 teacher_log_prob=teacher, kd=kd, row_div=row_div)
    if estimator == "sampled":
        div, _ = opd.opd_policy_loss(log_prob, old, teacher, mask, 0.2, row_div=row_div)
    elif estimator == "k2":
        div, _ = opd.opd_k2_loss(log_prob, teacher, mask, row_div=row_div)
    else:
        div, _ = opd.opd_full_loss(kd, mask, row_div=row_div)
    grpo, _ = plc.grpo_policy_loss(log_prob, old, adv, mask, 0.2, row_div=row_div)
    _close(loss, rl_coef * grpo + kd_coef * div)
    assert metrics["loss_term/pg"] == pytest.approx(rl_coef * grpo.item())
    assert metrics["loss_term/kd"] == pytest.approx(kd_coef * div.item())
    assert ("actor/pg_clipfrac" in metrics) == (rl_coef > 0)


@pytest.mark.parametrize("estimator", ["sampled", "k2"])
def test_default_coefficients_leave_the_estimator_alone(estimator):
    log_prob, old, teacher, mask = _batch()
    s = opd.OPDSettings(enabled=True, estimator=estimator)
    loss, metrics = opd.opd_loss(s, log_prob, old, mask, 0.2, teacher_log_prob=teacher)
    if estimator == "sampled":
        ref, ref_metrics = opd.opd_policy_loss(log_prob, old, teacher, mask, 0.2)
    else:
        ref, ref_metrics = opd.opd_k2_loss(log_prob, teacher, mask)
    assert torch.equal(loss, ref) and metrics == ref_metrics


def test_joint_loss_needs_its_inputs():
    log_prob, old, teacher, mask = _batch()
    s = opd.OPDSettings(enabled=True, estimator="k2", rl_coef=1.0, kd_coef=0.01)
    with pytest.raises(ValueError, match="advantages"):
        opd.opd_loss(s, log_prob, old, mask, 0.2, teacher_log_prob=teacher)
    with pytest.raises(ValueError, match="teacher_log_probs"):
        opd.opd_loss(s, log_prob, old, mask, 0.2, advantages=torch.ones(B, S))
    with pytest.raises(ValueError, match="opd_kd"):
        opd.opd_loss(opd.OPDSettings(enabled=True, estimator="full"), log_prob, old, mask, 0.2)


def test_native_objective_k2_uses_the_reward():
    from rltt_baseline import loss_agg
    from rltt_baseline.verl09_losses import objective

    log_prob, old, teacher, mask = _batch()
    ell = torch.cat([(torch.rand(B, S, T - 1) * -2), log_prob.detach().unsqueeze(-1)], -1)
    ell.requires_grad_()
    output = dict(log_probs=ell[..., -1], entropy=torch.zeros(B, S), per_loop_log_probs=ell,
                  per_loop_entropies=torch.zeros(B, S, T))
    adv = torch.tensor([[1.0] * S, [-0.5] * S])
    batch = dict(old_log_probs=old, response_mask=mask, teacher_log_probs=teacher, advantages=adv)
    settings = dict(method="opd", opd=K2_SECTION, loss_agg=dict(mode="seq-mean-token-mean"))
    actual, metrics = objective(dict(clip_ratio=0.2), settings, output, batch)
    row_div = loss_agg.row_divisors(loss_agg.LossAggSettings(mode="seq-mean-token-mean"), mask)
    grpo, _ = plc.grpo_policy_loss(ell[..., -1], old, adv, mask, 0.2, row_div=row_div)
    k2, _ = opd.opd_k2_loss(ell[..., -1], teacher, mask, row_div=row_div)
    expected = grpo + 0.01 * k2
    _close(actual, expected)
    _close(torch.autograd.grad(actual, ell, retain_graph=True)[0],
           torch.autograd.grad(expected, ell)[0])
    assert metrics["loss_term/kd"] == pytest.approx(0.01 * k2.item())
    assert metrics["loss_term/pg"] == pytest.approx(grpo.item())
    assert "actor/pg_clipfrac" in metrics
    assert metrics["opd/reverse_kl_k1"] == pytest.approx(
        float(((old - teacher) * mask).sum() / mask.sum()))
    # the reward enters the objective: flipping the advantages changes the loss
    batch["advantages"] = -adv
    again, _ = objective(dict(clip_ratio=0.2), settings, output, batch)
    assert not torch.allclose(again, actual)
    del batch["teacher_log_probs"]
    with pytest.raises(ValueError, match="teacher_log_probs"):
        objective({}, settings, output, batch)


def test_k2_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(CONFIG), "--dry-run", VAL_FILE, "opd.estimator=k2",
                        "opd.rl_coef=1", "opd.kd_coef=0.002"]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**SAMPLED_SECTION, "estimator": "k2", "rl_coef": 1.0,
                                  "kd_coef": 0.002, "teacher": "frozen", **EXTRA_DEFAULTS}
    assert resolved["reference_policy"].startswith("opd teacher: ")


# ---------- GRPO + k2 under seq-mean-token-mean: both terms are per-response means ----------

SEQ_MEAN = dict(mode="seq-mean-token-mean")


def _ragged_batch(lengths=(5, 3, 1, 4, 2, 5)):
    """Responses of different lengths: the per-response mean differs from the token mean."""
    g = torch.Generator().manual_seed(42)
    rows, width = len(lengths), max(lengths)
    mask = (torch.arange(width)[None] < torch.tensor(lengths)[:, None]).float()
    ell = (torch.rand(rows, width, T, generator=g) * -2).requires_grad_()
    old = ell.detach()[..., -1] - 0.05 * torch.rand(rows, width, generator=g)
    teacher = old + torch.randn(rows, width, generator=g) * 0.5
    adv = torch.randn(rows, generator=g)[:, None].expand(rows, width).contiguous()
    output = dict(log_probs=ell[..., -1], entropy=torch.zeros(rows, width),
                  per_loop_log_probs=ell, per_loop_entropies=torch.zeros(rows, width, T))
    batch = dict(old_log_probs=old, response_mask=mask, teacher_log_probs=teacher,
                 advantages=adv)
    return ell, output, batch


def _rows(output, batch, idx):
    pick = lambda d: {k: v[idx] for k, v in d.items()}  # noqa: E731
    return pick(output), pick(batch)


def test_joint_k2_seq_mean_is_the_per_response_mean_of_both_terms():
    """loss = (1/N) sum_i (1/L_i) sum_t [ -rl_coef PPO_it(A_i) + kd_coef (R_it^2 / 2) ]."""
    from rltt_baseline.verl09_losses import objective

    ell, output, batch = _ragged_batch()
    settings = dict(method="opd", opd=K2_SECTION, loss_agg=SEQ_MEAN)
    actual, _ = objective(dict(clip_ratio=0.2), settings, output, batch)
    logp, old, mask = ell[..., -1], batch["old_log_probs"], batch["response_mask"]
    ppo, _ = plc.ppo_objective(logp, old, batch["advantages"], 0.2)
    k2 = 0.5 * (batch["teacher_log_probs"] - logp).square()
    per_token = -K2_SECTION["rl_coef"] * ppo + K2_SECTION["kd_coef"] * k2
    lengths = mask.sum(-1)
    expected = sum((per_token[i] * mask[i]).sum() / lengths[i] for i in range(len(lengths)))
    expected = expected / len(lengths)
    _close(actual, expected)
    # every response weighs 1/N in total, whatever its length, in both terms
    grad, = torch.autograd.grad(actual, ell)
    per_token_grad = grad[..., -1]
    assert torch.equal(per_token_grad[mask == 0], torch.zeros_like(per_token_grad[mask == 0]))


def test_joint_kd_coef_zero_is_the_grpo_objective():
    """With kd_coef = 0 the joint loss is exactly the GRPO objective (same aggregation)."""
    from rltt_baseline.verl09_losses import objective

    _, output, batch = _ragged_batch()
    joint = dict(method="opd", opd={**K2_SECTION, "kd_coef": 0.0}, loss_agg=SEQ_MEAN)
    grpo = dict(method="grpo", loss_agg=SEQ_MEAN)
    a, _ = objective(dict(clip_ratio=0.2), joint, output, batch)
    b, _ = objective(dict(clip_ratio=0.2), grpo, output, batch)
    assert torch.equal(a, b)


def test_joint_k2_seq_mean_does_not_depend_on_the_micro_batch_split():
    """Micro-batches scaled by B_micro / B (as looprl_loss does) give the whole-batch loss and
    gradient: each micro-batch takes both terms' divisors L_i from its own rows."""
    from rltt_baseline.verl09_losses import objective

    ell, output, batch = _ragged_batch()
    settings = dict(method="opd", opd=K2_SECTION, loss_agg=SEQ_MEAN)
    whole, _ = objective(dict(clip_ratio=0.2), settings, output, batch)
    whole_grad, = torch.autograd.grad(whole, ell)
    rows = batch["response_mask"].shape[0]
    for split in ([0, 1, 2, 3, 4, 5], [[4, 0], [2, 5, 1], [3]], [[1], [0, 2, 3, 4, 5]]):
        groups = [[i] for i in split] if isinstance(split[0], int) else split
        total = 0.0
        for idx in groups:
            out, bat = _rows(output, batch, torch.tensor(idx))
            micro, _ = objective(dict(clip_ratio=0.2), settings, out, bat)
            total = total + micro * len(idx) / rows
        _close(total, whole)
        _close(torch.autograd.grad(total, ell)[0], whole_grad)


# ---------- the GRPO + k2 config (user, 2026-11-23) ----------

GRPO_K2_CONFIG = paths.config_file("grpo_k2_loopcd_1p4b_8gpu.yaml")
GRPO_K2_SECTION = {**SAMPLED_SECTION, "estimator": "k2", "rl_coef": 1.0, "kd_coef": 0.01}


def test_grpo_k2_config(env):
    cfg = rcfg.load_config(str(GRPO_K2_CONFIG))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(**GRPO_K2_SECTION)
    assert rcfg.looprl_method(cfg) == "opd" and cfg.trainer == "rltt"
    assert rcfg.loss_agg_settings(cfg).mode == "seq-mean-token-mean"
    assert cfg.args.max_steps == 100
    assert cfg.args.num_prompts_per_batch * cfg.args.num_generations == 512
    assert cfg.args.seed == 42 and cfg.args.train_file == ENV["LOOPRL_TRAIN_FILE"]
    overrides = rcfg.add_opd_overrides(cfg, rcfg.verl_overrides(cfg), _args())
    assert overrides["actor_rollout_ref"]["actor"]["opd"] == {**GRPO_K2_SECTION,
                                                             "teacher": "frozen",
                                                             **EXTRA_DEFAULTS}
    assert rcfg.reference_policy_status("rltt", overrides).startswith("opd teacher: ")


def test_grpo_k2_config_differs_from_opd_only_in_the_method(env):
    """Same as opd_loopcd_1p4b_8gpu.yaml except the opd estimator / coefficients, loss_agg and the
    wandb naming."""
    k2 = OmegaConf.to_container(rcfg.load_config(str(GRPO_K2_CONFIG)))
    base = OmegaConf.to_container(rcfg.load_config(str(CONFIG)))
    assert k2.pop("opd") == GRPO_K2_SECTION and base.pop("opd") == SAMPLED_SECTION
    assert k2.pop("loss_agg") == {"mode": "seq-mean-token-mean"}
    assert base.pop("loss_agg") == {"mode": "global-token-mean"}
    for cfg in (k2, base):
        cfg["wandb"].pop("run_name")
        cfg["wandb"].pop("tags")
    assert k2 == base


def test_grpo_k2_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(GRPO_K2_CONFIG), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**GRPO_K2_SECTION, "teacher": "frozen", **EXTRA_DEFAULTS}
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    assert "engine_kwargs" not in ar["rollout"]  # ordinary last-loop rollout
    assert resolved["reference_policy"].startswith("opd teacher: ")
    assert resolved["config"]["wandb"]["run_name"] == "grpo-k2-loopcd-w0.5-beta0.01-1p4b"


# ---------- ELPO: the online teacher (the current model's LoopCD policy, stop-gradient) ----------

def test_online_teacher_settings():
    s = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "full", "teacher": "online"})
    assert s.online_teacher and s.full_vocab and not s.frozen_teacher_model
    assert s.student_model_kwargs() == {"return_opd_kd": True, "opd_omega": 0.5,
                                        "opd_divergence": "reverse", "opd_online_teacher": True,
                                        "opd_ref_loop": 1}
    assert "teacher=online" in s.describe()
    frozen = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "full"})
    assert frozen.teacher == "frozen" and frozen.frozen_teacher_model
    assert "opd_online_teacher" not in frozen.student_model_kwargs()


@pytest.mark.parametrize("estimator", ["sampled", "k2"])
def test_online_teacher_sampled_estimators_use_the_actor_pass(estimator):
    s = opd.OPDSettings.from_mapping({"enabled": True, "estimator": estimator,
                                      "teacher": "online"})
    assert s.actor_teacher_log_probs and s.sampled_teacher and not s.frozen_teacher_model
    # the actor's compute_log_prob pass gets the frozen engine's LoopCD switches
    assert s.teacher_model_kwargs()["return_extrap_log_probs"] is True
    assert not opd.OPDSettings.from_mapping({"enabled": True,
                                             "estimator": estimator}).actor_teacher_log_probs
    assert not opd.OPDSettings.from_mapping({"enabled": True, "estimator": "full",
                                             "teacher": "online"}).actor_teacher_log_probs


@pytest.mark.parametrize("values, match", [
    ({"estimator": "full", "teacher": "online", "omega": 0}, "omega=0"),
    ({"estimator": "k2", "teacher": "online", "omega": 0, "rl_coef": 1.0}, "omega=0"),
    ({"estimator": "full", "teacher": "current"}, "opd.teacher must be one of"),
])
def test_online_teacher_refusals(values, match):
    with pytest.raises(ValueError, match=match):
        opd.OPDSettings.from_mapping({"enabled": True, **values})


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
def test_online_teacher_kd_gradient_skips_the_teacher(divergence):
    """With the teacher read from the student's own loops (same lm_head, same hidden tensors) the
    gradient is that of KL against the detached LoopCD distribution: nothing flows through the
    teacher's loop-1 / loop-4 hidden states or its lm_head call."""
    from rltt_baseline.ouro_rltt.rltt_per_loop import opd_full_kd

    s_head, _, _, _, _ = _student_teacher(requires_grad=False)
    g = torch.Generator().manual_seed(7)
    h1 = torch.randn(B, S, H, generator=g, requires_grad=True)
    h4 = torch.randn(B, S, H, generator=g, requires_grad=True)
    out = opd_full_kd(h4, h1, h4, s_head, s_head, 0.5, divergence, chunk_size=2)
    grads = torch.autograd.grad(out["kd"].sum(), [h4, h1, s_head.weight], allow_unused=True)
    kd, _, _ = _manual_kl(s_head, s_head, h4, h1.detach(), h4.detach(), 0.5, divergence)
    ref = torch.autograd.grad(kd.sum(), [h4, s_head.weight])
    _close(out["kd"].detach(), kd.detach())
    _close(grads[0], ref[0])
    assert grads[1] is None  # loop 1 only enters the teacher
    _close(grads[2], ref[1])
    # the student starts away from its own extrapolation: the loss is not zero at w > 0
    assert float(out["kd"].mean()) > 0


def test_elpo_config_is_the_full_rkl_config_with_the_online_teacher(env):
    # saved at the user's request (2026-11-26): opd_full_rkl + opd.teacher online, new wandb naming
    elpo = OmegaConf.to_container(rcfg.load_config(str(ELPO_CONFIG)))
    rkl = OmegaConf.to_container(rcfg.load_config(str(FULL_CONFIGS["reverse"])))
    assert elpo["opd"].pop("teacher") == "online" and "teacher" not in rkl["opd"]
    assert elpo["wandb"].pop("run_name") == "elpo-online-rkl-loopcd-w0.5-1p4b"
    assert "online-teacher" in elpo["wandb"].pop("tags")
    rkl["wandb"].pop("run_name")
    rkl["wandb"].pop("tags")
    assert elpo == rkl
    cfg = rcfg.load_config(str(ELPO_CONFIG))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(enabled=True, omega=0.5, ref_loop=1,
                                                     estimator="full", divergence="reverse",
                                                     teacher="online")
    assert rcfg.looprl_method(cfg) == "opd" and cfg.trainer == "rltt"


def test_elpo_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(ELPO_CONFIG), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {"enabled": True, "omega": 0.5, "ref_loop": 1,
                                  "estimator": "full", "divergence": "reverse",
                                  **COEF_DEFAULTS, "teacher": "online"}
    assert ar["loss_agg"] == {"mode": "global-token-mean", "norm_len": None}
    assert resolved["reference_policy"].startswith("opd teacher (online, full vocabulary)")
    assert resolved["config"]["wandb"]["mode"] == "online"


# ---------- LoopOPD / D-LoopOPD baselines (arXiv 2610.10623; user 2026-12-12) ----------

LOOPOPD_CONFIG = paths.config_file("loopopd_1p4b_8gpu.yaml")
D_LOOPOPD_CONFIG = paths.config_file("d_loopopd_1p4b_8gpu.yaml")
LOOPOPD_SECTION = {"enabled": True, "omega": 0.0, "ref_loop": 1, "estimator": "full",
                   "divergence": "reverse", "teacher": "frozen", "student_loop": 2}


def test_student_loop_settings():
    base = dict(enabled=True, omega=0.0, estimator="full")
    frozen = opd.OPDSettings.from_mapping({**base, "student_loop": 2})
    online = opd.OPDSettings.from_mapping({**base, "student_loop": 2, "teacher": "online"})
    frozen.validate(4)
    online.validate(4)  # omega 0 is allowed: the teacher (loop 4) is not the student (loop 2)
    assert frozen.frozen_teacher_model and not online.frozen_teacher_model
    assert frozen.student_model_kwargs()["opd_student_loop"] == 2
    assert online.student_model_kwargs() == {
        "return_opd_kd": True, "opd_omega": 0.0, "opd_divergence": "reverse",
        "opd_online_teacher": True, "opd_ref_loop": 1, "opd_student_loop": 2}
    # the default student is the last loop: no new keyword reaches older model directories
    assert "opd_student_loop" not in opd.OPDSettings(
        enabled=True, estimator="full").student_model_kwargs()
    assert "student_loop=2" in frozen.describe()
    with pytest.raises(ValueError, match="student itself"):  # unchanged without student_loop
        opd.OPDSettings.from_mapping({**base, "teacher": "online"})
    with pytest.raises(ValueError, match="< the 4 loops"):
        opd.OPDSettings.from_mapping({**base, "student_loop": 4}).validate(4)
    with pytest.raises(ValueError, match=">= 1"):
        opd.OPDSettings.from_mapping({**base, "student_loop": 0})
    with pytest.raises(ValueError, match="estimator=full"):
        opd.OPDSettings.from_mapping({"enabled": True, "estimator": "k2", "student_loop": 2})
    with pytest.raises(ValueError, match="pure distillation"):
        opd.OPDSettings.from_mapping({**base, "student_loop": 2, "rl_coef": 1.0})
    with pytest.raises(TypeError, match="integer"):
        opd.OPDSettings.from_mapping({**base, "student_loop": 2.0})


def test_loopopd_config_is_the_full_rkl_config_with_the_loop_2_student(env):
    # shared settings are our 1.4B group's (user 2026-12-12), only the opd section differs
    new, rkl = _naming_free(LOOPOPD_CONFIG.name), _naming_free(FULL_CONFIGS["reverse"].name)
    assert new.pop("opd") == LOOPOPD_SECTION
    assert rkl.pop("opd") == {"enabled": True, "omega": 0.5, "ref_loop": 1, "estimator": "full",
                              "divergence": "reverse"}
    assert new == rkl
    cfg = rcfg.load_config(str(LOOPOPD_CONFIG))
    s = rcfg.opd_settings(cfg)
    assert s == opd.OPDSettings(**LOOPOPD_SECTION) and s.pure_distillation
    # user 2026-12-20: every token the same weight (the paper's Eq. 9 is the per-response mean)
    assert rcfg.loss_agg_settings(cfg).mode == "global-token-mean"
    assert cfg.wandb.run_name == "loopopd-l2-1p4b"


def test_d_loopopd_config_is_loopopd_with_the_online_teacher(env):
    dyn, frozen = _naming_free(D_LOOPOPD_CONFIG.name), _naming_free(LOOPOPD_CONFIG.name)
    assert dyn["opd"].pop("teacher") == "online" and frozen["opd"].pop("teacher") == "frozen"
    assert dyn == frozen
    cfg = rcfg.load_config(str(D_LOOPOPD_CONFIG))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(**{**LOOPOPD_SECTION, "teacher": "online"})
    assert cfg.wandb.run_name == "d-loopopd-l2-1p4b"


LOOPOPD_2P6B_CONFIG = paths.config_file("loopopd_2p6b_8gpu.yaml")
D_LOOPOPD_2P6B_CONFIG = paths.config_file("d_loopopd_2p6b_8gpu.yaml")


@pytest.mark.parametrize("stem", ["loopopd", "d_loopopd"])
def test_2p6b_loopopd_is_the_1p4b_config_at_2p6b_with_the_papers_loss(env, stem):
    # user 2026-12-21: our 2.6B group's size settings (48 layers, 32 prompts x 8, the 8,417-row
    # set) and the paper's per-response loss (Eq. 9 / 13); every other setting is the 1.4B copy's
    small, large = _naming_free(f"{stem}_1p4b_8gpu.yaml"), _naming_free(f"{stem}_2p6b_8gpu.yaml")
    assert small.pop("model") == {"num_hidden_layers": 24}
    assert large.pop("model") == {"num_hidden_layers": 48}
    for cfg, prompts in ((small, 64), (large, 32)):
        assert cfg["args"].pop("num_prompts_per_batch") == prompts
        assert cfg["verl_overrides"]["data"].pop("train_batch_size") == prompts
        actor = cfg["verl_overrides"]["actor_rollout_ref"]["actor"]
        assert actor.pop("ppo_mini_batch_size") == prompts
    assert small["args"].pop("train_file") == ENV["LOOPRL_TRAIN_FILE"]
    assert large["args"].pop("train_file") == ENV["LOOPRL_TRAIN_FILE_2P6B"]
    assert small.pop("loss_agg") == {"mode": "global-token-mean"}
    assert large.pop("loss_agg") == {"mode": "seq-mean-token-mean"}
    assert small == large
    run_name = rcfg.load_config(str(paths.config_file(f"{stem}_2p6b_8gpu.yaml"))).wandb.run_name
    assert run_name == f"{stem.replace('_', '-')}-l2-2p6b"


def test_2p6b_d_loopopd_is_2p6b_loopopd_with_the_online_teacher(env):
    dyn, frozen = _naming_free(D_LOOPOPD_2P6B_CONFIG.name), _naming_free(LOOPOPD_2P6B_CONFIG.name)
    assert dyn["opd"].pop("teacher") == "online" and frozen["opd"].pop("teacher") == "frozen"
    assert dyn == frozen


@pytest.mark.parametrize("config,teacher,status,loss_mode", [
    (LOOPOPD_2P6B_CONFIG, "frozen", "opd teacher (full vocabulary; student loop 2): LoopOPD",
     "seq-mean-token-mean"),
    (D_LOOPOPD_2P6B_CONFIG, "online",
     "opd teacher (online, full vocabulary; student loop 2): D-LoopOPD", "seq-mean-token-mean"),
])
def test_2p6b_loopopd_dry_run(env, capsys, monkeypatch, config, teacher, status, loss_mode):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(config), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**COEF_DEFAULTS, **LOOPOPD_SECTION, "teacher": teacher}
    assert ar["loss_agg"] == {"mode": loss_mode, "norm_len": None}
    assert ar["rollout"]["engine_kwargs"] == {"vllm": {"hf_overrides": {"total_ut_steps": 2}}}
    assert ar["actor"]["ppo_mini_batch_size"] == 32
    assert resolved["vendor_args"]["num_prompts_per_batch"] == 32
    assert resolved["vendor_args"]["train_file"] == ENV["LOOPRL_TRAIN_FILE_2P6B"]
    assert resolved["reference_policy"].startswith(status)


@pytest.mark.parametrize("config,teacher,status", [
    (LOOPOPD_CONFIG, "frozen", "opd teacher (full vocabulary; student loop 2): LoopOPD"),
    (D_LOOPOPD_CONFIG, "online",
     "opd teacher (online, full vocabulary; student loop 2): D-LoopOPD"),
])
def test_loopopd_dry_run(env, capsys, monkeypatch, config, teacher, status):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(config), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**COEF_DEFAULTS, **LOOPOPD_SECTION, "teacher": teacher}
    assert ar["loss_agg"] == {"mode": "global-token-mean", "norm_len": None}
    # the rollout engine runs 2 loops: the stock vLLM Ouro model decodes from loop 2
    assert ar["rollout"]["engine_kwargs"] == {"vllm": {"hf_overrides": {"total_ut_steps": 2}}}
    assert resolved["vendor_args"]["total_ut_steps"] == 4  # the trained model keeps 4 loops
    assert resolved["reference_policy"].startswith(status)


def test_student_loop_refuses_a_clashing_rollout(env):
    cfg = rcfg.load_config(str(LOOPOPD_CONFIG), ["rollout.kv_layout=decode_last"])
    args = argparse.Namespace(**OmegaConf.to_container(cfg.args, resolve=True))
    with pytest.raises(ValueError, match="kv_layout=full"):
        rcfg.add_opd_overrides(cfg, {}, args)


GRPO_K2_ONLINE_CONFIG = paths.config_file("grpo_k2_online_loopcd_1p4b_8gpu.yaml")


def test_grpo_k2_online_config_is_grpo_k2_with_the_online_teacher(env):
    # saved at the user's request (2026-11-26): grpo_k2 with the online teacher and beta 0.05
    online = OmegaConf.to_container(rcfg.load_config(str(GRPO_K2_ONLINE_CONFIG)))
    frozen = OmegaConf.to_container(rcfg.load_config(str(GRPO_K2_CONFIG)))
    assert online["opd"].pop("teacher") == "online" and "teacher" not in frozen["opd"]
    assert online["opd"].pop("kd_coef") == 0.05 and frozen["opd"].pop("kd_coef") == 0.01
    assert online["wandb"].pop("run_name") == "grpo-k2-online-loopcd-w0.5-beta0.05-1p4b"
    assert "online-teacher" in online["wandb"].pop("tags")
    frozen["wandb"].pop("run_name")
    frozen["wandb"].pop("tags")
    assert online == frozen
    cfg = rcfg.load_config(str(GRPO_K2_ONLINE_CONFIG))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(
        **{**GRPO_K2_SECTION, "kd_coef": 0.05, "teacher": "online"})
    assert rcfg.loss_agg_settings(cfg).mode == "seq-mean-token-mean"


def test_grpo_k2_online_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(GRPO_K2_ONLINE_CONFIG), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**GRPO_K2_SECTION, "kd_coef": 0.05, "teacher": "online",
                                  **EXTRA_DEFAULTS}
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    assert "engine_kwargs" not in ar["rollout"]  # ordinary last-loop rollout
    assert resolved["reference_policy"].startswith("opd teacher (online): ")
    assert resolved["config"]["wandb"]["mode"] == "online"


GRPO_SAMPLED_ONLINE_W025_CONFIG = paths.config_file(
    "grpo_sampled_online_w025_loopcd_1p4b_8gpu.yaml")
# GRPO + sampled-token OPD towards the online teacher, w 0.25, beta 0.05 (user 2026-12-21)
GRPO_SAMPLED_ONLINE_W025_SECTION = {**SAMPLED_SECTION, "omega": 0.25, "rl_coef": 1.0,
                                    "kd_coef": 0.05, "teacher": "online"}


def test_grpo_sampled_online_w025_config_is_the_online_config_with_w_and_estimator(env):
    # user 2026-12-21: the online-teacher config of kx15po3a with w 0.5 -> 0.25 and the reward the
    # sampled token's log-prob gap (estimator sampled) instead of k2; beta stays 0.05
    new = OmegaConf.to_container(rcfg.load_config(str(GRPO_SAMPLED_ONLINE_W025_CONFIG)))
    base = OmegaConf.to_container(rcfg.load_config(str(GRPO_K2_ONLINE_CONFIG)))
    assert new["opd"].pop("omega") == 0.25 and base["opd"].pop("omega") == 0.5
    assert new["opd"].pop("estimator") == "sampled" and base["opd"].pop("estimator") == "k2"
    assert new["wandb"].pop("run_name") == "grpo-sampled-online-loopcd-w0.25-beta0.05-1p4b"
    tags = new["wandb"].pop("tags")
    assert "online-teacher" in tags and "omega-0.25" in tags
    base["wandb"].pop("run_name")
    base["wandb"].pop("tags")
    assert new == base
    cfg = rcfg.load_config(str(GRPO_SAMPLED_ONLINE_W025_CONFIG))
    s = rcfg.opd_settings(cfg)
    assert s == opd.OPDSettings(**GRPO_SAMPLED_ONLINE_W025_SECTION)
    assert s.sampled_teacher and not s.pure_distillation
    assert rcfg.loss_agg_settings(cfg).mode == "seq-mean-token-mean"


def test_grpo_sampled_online_w025_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(GRPO_SAMPLED_ONLINE_W025_CONFIG), "--dry-run",
                        VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**GRPO_SAMPLED_ONLINE_W025_SECTION, **EXTRA_DEFAULTS}
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    assert resolved["reference_policy"].startswith("opd teacher (online): ")
    assert resolved["config"]["wandb"]["run_name"] == (
        "grpo-sampled-online-loopcd-w0.25-beta0.05-1p4b")


GRPO_SAMPLED_ONLINE_W025_32X8 = "grpo_sampled_online_w025_32x8_loopcd_1p4b_8gpu.yaml"


def test_grpo_sampled_online_w025_32x8_config_changes_only_the_batch(env):
    # user 2026-12-21: the quick check at 32 prompts x 8 (not in MATCHED_GROUPS)
    new = _naming_free(GRPO_SAMPLED_ONLINE_W025_32X8)
    base = _naming_free("grpo_sampled_online_w025_loopcd_1p4b_8gpu.yaml")
    assert new["args"].pop("num_prompts_per_batch") == 32
    assert base["args"].pop("num_prompts_per_batch") == 64
    for cfg, prompts in ((new, 32), (base, 64)):
        assert cfg["verl_overrides"]["data"].pop("train_batch_size") == prompts
        assert cfg["verl_overrides"]["actor_rollout_ref"]["actor"].pop(
            "ppo_mini_batch_size") == prompts
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(GRPO_SAMPLED_ONLINE_W025_32X8)))
    assert cfg.args.num_generations == 8 and cfg.args.gradient_accumulation_steps == 1
    assert cfg.wandb.run_name == "grpo-sampled-online-32x8-loopcd-w0.25-beta0.05-1p4b"
    assert "32x8" in cfg.wandb.tags


def test_grpo_sampled_online_w025_32x8_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    path = str(paths.config_file(GRPO_SAMPLED_ONLINE_W025_32X8))
    assert launch.main(["--config", path, "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**GRPO_SAMPLED_ONLINE_W025_SECTION, **EXTRA_DEFAULTS}
    assert ar["actor"]["ppo_mini_batch_size"] == 32
    assert resolved["verl_overrides"]["data"]["train_batch_size"] == 32
    assert resolved["reference_policy"].startswith("opd teacher (online): ")


# GRPO + w * implicit reward (LogDiff), one coefficient (user 2026-12-24)
GRPO_LOGDIFF = "grpo_logdiff_1p4b_8gpu.yaml"
GRPO_LOGDIFF_SECTION = {**GRPO_SAMPLED_ONLINE_W025_SECTION, "omega": 0.0125, "kd_coef": 1.0}


def test_grpo_logdiff_config_is_the_online_config_with_one_coefficient(env):
    new = _naming_free(GRPO_LOGDIFF)
    base = _naming_free("grpo_sampled_online_w025_loopcd_1p4b_8gpu.yaml")
    w, beta = new["opd"].pop("omega"), new["opd"].pop("kd_coef")
    w_base, beta_base = base["opd"].pop("omega"), base["opd"].pop("kd_coef")
    assert (w, beta) == (0.0125, 1.0) and (w_base, beta_base) == (0.25, 0.05)
    assert w * beta == pytest.approx(w_base * beta_base)  # the same expected-gradient dose
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(GRPO_LOGDIFF)))
    s = rcfg.opd_settings(cfg)
    assert s == opd.OPDSettings(**GRPO_LOGDIFF_SECTION)
    assert s.sampled_teacher and not s.pure_distillation
    assert rcfg.loss_agg_settings(cfg).mode == "seq-mean-token-mean"
    assert cfg.wandb.run_name == "grpo-logdiff-w0.0125-1p4b"


def test_grpo_logdiff_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    path = str(paths.config_file(GRPO_LOGDIFF))
    assert launch.main(["--config", path, "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**GRPO_LOGDIFF_SECTION, **EXTRA_DEFAULTS}
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    assert "engine_kwargs" not in ar["rollout"]  # ordinary last-loop rollout
    assert resolved["reference_policy"].startswith("opd teacher (online): ")


def test_logdiff_reward_is_the_centred_loop_gap_with_the_same_expected_gradient():
    # the statements in the header of grpo_logdiff_1p4b_8gpu.yaml, on exact expectations
    gen = torch.Generator().manual_seed(42)
    z4 = torch.randn(6, 50, generator=gen, dtype=torch.float64)
    z1 = torch.randn(6, 50, generator=gen, dtype=torch.float64)
    log_p, log_b = z4.log_softmax(-1), z1.log_softmax(-1)
    p, gap = log_p.exp(), log_p - log_b

    def reward(w):
        return ((1 + w) * log_p - w * log_b).log_softmax(-1) - log_p

    centred = gap - (p * gap).sum(-1, keepdim=True)
    small = reward(1e-6) / 1e-6
    assert torch.allclose(small, centred, atol=1e-4)
    assert (p * centred).sum(-1).abs().max() < 1e-12

    def expected_gradient(w, beta):  # of E_{y ~ p}[beta r_w(y) log pi(y)] at pi = p
        logits = z4.clone().requires_grad_()
        (p * beta * reward(w) * logits.log_softmax(-1)).sum().backward()
        return logits.grad

    one, two = expected_gradient(0.0125, 1.0), expected_gradient(0.25, 0.05)
    assert one.abs().max() > 1e-6
    assert torch.allclose(one, two, atol=1e-12)


# the same with the raw LogDiff, opd.reward_baseline false (user 2026-12-24)
GRPO_LOGDIFF_RAW = "grpo_logdiff_nobaseline_1p4b_8gpu.yaml"
GRPO_LOGDIFF_RAW_SECTION = {**GRPO_LOGDIFF_SECTION, "reward_baseline": False}


def test_grpo_logdiff_nobaseline_config_drops_only_the_baseline(env):
    new, base = _naming_free(GRPO_LOGDIFF_RAW), _naming_free(GRPO_LOGDIFF)
    assert new["opd"].pop("reward_baseline") is False and "reward_baseline" not in base["opd"]
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(GRPO_LOGDIFF_RAW)))
    s = rcfg.opd_settings(cfg)
    assert s == opd.OPDSettings(**GRPO_LOGDIFF_RAW_SECTION)
    assert "raw loop gap" in s.describe()
    assert rcfg.loss_agg_settings(cfg).mode == "seq-mean-token-mean"
    assert cfg.wandb.run_name == "grpo-logdiff-nobaseline-w0.0125-1p4b"


def test_grpo_logdiff_nobaseline_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    path = str(paths.config_file(GRPO_LOGDIFF_RAW))
    assert launch.main(["--config", path, "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**EXTRA_DEFAULTS, **GRPO_LOGDIFF_RAW_SECTION}
    assert "engine_kwargs" not in ar["rollout"]
    assert resolved["reference_policy"].startswith("opd raw loop gap (online): ")


@pytest.mark.parametrize("values, match", [
    ({"estimator": "k2"}, "estimator=sampled"),
    ({"estimator": "full"}, "estimator=sampled"),
    ({"teacher": "frozen"}, "teacher=online"),
    ({"boost_cap": 1.5}, "boost_cap"),
    ({"sharpen_only": True}, "sharpen_only"),
])
def test_reward_baseline_off_refusals(values, match):
    with pytest.raises(ValueError, match=match):
        opd.OPDSettings.from_mapping({**GRPO_LOGDIFF_RAW_SECTION, **values})


def test_reward_baseline_must_be_a_bool():
    with pytest.raises(TypeError, match="reward_baseline"):
        opd.OPDSettings.from_mapping({"reward_baseline": 0})


def test_raw_logdiff_objective_has_the_formula_gradient():
    # the per-token gradient of the loss is -(A_GRPO + lambda * (log P4 - log P1)) / (B L_i)
    from rltt_baseline.verl09_losses import objective

    log_prob, old, _, mask = _batch()
    old_loops = torch.cat([torch.rand(B, S, T - 1) * -2, old.unsqueeze(-1)], -1)
    s = opd.OPDSettings.from_mapping(GRPO_LOGDIFF_RAW_SECTION)
    target = opd.raw_gap_targets(old_loops, s)
    gap = old_loops[..., -1] - old_loops[..., 0]
    torch.testing.assert_close(opd.opd_advantages(target, old), 0.0125 * gap, atol=1e-6, rtol=0)

    ell = old_loops.clone().requires_grad_()  # theta = theta_old: ratio 1
    output = dict(log_probs=ell[..., -1], entropy=torch.zeros(B, S), per_loop_log_probs=ell,
                  per_loop_entropies=torch.zeros(B, S, T))
    adv = torch.tensor([[1.0] * S, [-0.5] * S])
    batch = dict(old_log_probs=old, response_mask=mask, teacher_log_probs=target, advantages=adv)
    settings = dict(method="opd", opd=GRPO_LOGDIFF_RAW_SECTION,
                    loss_agg=dict(mode="seq-mean-token-mean"))
    loss, metrics = objective(dict(clip_ratio=0.2), settings, output, batch)
    grad = torch.autograd.grad(loss, ell)[0]
    m = mask.float()
    expected = -(adv + 0.0125 * gap) * m / m.sum(-1, keepdim=True) / B
    torch.testing.assert_close(grad[..., -1], expected, atol=1e-6, rtol=1e-4)
    assert grad[..., :-1].abs().max() == 0  # loop 1 gets no gradient
    assert metrics["opd/logdiff_mean"] == pytest.approx(float((gap * m).sum() / m.sum()), abs=1e-4)
    assert not any(k.startswith("opd/reverse_kl") for k in metrics)


def test_raw_logdiff_differs_from_the_baseline_version_by_a_prefix_constant():
    gen = torch.Generator().manual_seed(42)
    log_p = torch.randn(5, 40, generator=gen, dtype=torch.float64).log_softmax(-1)
    log_b = torch.randn(5, 40, generator=gen, dtype=torch.float64).log_softmax(-1)
    w = 0.0125
    with_baseline = ((1 + w) * log_p - w * log_b).log_softmax(-1) - log_p
    offset = w * (log_p - log_b) - with_baseline
    torch.testing.assert_close(offset, offset[:, :1].expand_as(offset))
    kl = (log_p.exp() * (log_p - log_b)).sum(-1)
    torch.testing.assert_close(offset[:, 0] / w, kl, atol=0.05, rtol=0)


# ---------- the merged paper's configs (user, 2026-12-02): K2, beta = 0.05, w = 0.5 ----------

BETA005_CONFIG = paths.config_file("grpo_k2_loopcd_beta005_1p4b_8gpu.yaml")
BETA005_SECTION = {**GRPO_K2_SECTION, "kd_coef": 0.05}
# method keys each config adds to the frozen-anchor config (its derived opd section)
FAMILY = {
    "grpo_k2_refresh_kl003_loopcd_1p4b_8gpu.yaml": {"teacher": "refresh",
                                                    "refresh_threshold": 0.03,
                                                    "refresh_window": 5},
    "grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml": {"teacher": "refresh",
                                                     "refresh_threshold": 0.025,
                                                     "refresh_window": 5},
    "grpo_k2_refresh_init07_loopcd_1p4b_8gpu.yaml": {"teacher": "refresh",
                                                     "refresh_ratio": 0.7,
                                                     "refresh_window": 5},
    "grpo_k2_sharpened_1p4b_8gpu.yaml": {"sharpen_only": True},
    "grpo_k2_w0_1p4b_8gpu.yaml": {"omega": 0.0},
}


def _naming_free(name):
    cfg = OmegaConf.to_container(rcfg.load_config(str(paths.config_file(name))))
    cfg["wandb"].pop("run_name")
    cfg["wandb"].pop("tags")
    return cfg


def test_beta005_config_is_grpo_k2_with_beta_0_05(env):
    # the frozen-anchor run tpw90n1q = grpo_k2_loopcd_1p4b_8gpu.yaml + opd.kd_coef=0.05
    new, old = _naming_free(BETA005_CONFIG.name), _naming_free(GRPO_K2_CONFIG.name)
    assert new["opd"].pop("kd_coef") == 0.05 and old["opd"].pop("kd_coef") == 0.01
    assert new == old
    cfg = rcfg.load_config(str(BETA005_CONFIG))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(**BETA005_SECTION)
    assert cfg.wandb.run_name == "grpo-k2-loopcd-w0.5-beta0.05-1p4b"  # tpw90n1q's run name


PURE_SAMPLED = "opd_sampled_loopcd_1p4b_8gpu.yaml"
REFRESH_KL0025 = "grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml"


def test_pure_opd_sampled_config_is_the_frozen_anchor_config_as_pure_sampled_opd(env):
    # user 2026-12-18: pure OPD (no reward, no beta) with the sampled-token estimator replaces the
    # pure-k2 configs; it is the frozen-anchor GRPO + k2 config with estimator sampled, rl_coef 0
    # and kd_coef 1
    new, base = _naming_free(PURE_SAMPLED), _naming_free(BETA005_CONFIG.name)
    assert new["opd"].pop("estimator") == "sampled" and base["opd"].pop("estimator") == "k2"
    assert new["opd"].pop("rl_coef") == 0.0 and base["opd"].pop("rl_coef") == 1.0
    assert new["opd"].pop("kd_coef") == 1.0 and base["opd"].pop("kd_coef") == 0.05
    # pure OPD: global-token-mean (user 2026-12-20); GRPO + k2 keeps seq-mean-token-mean
    assert new.pop("loss_agg") == {"mode": "global-token-mean"}
    assert base.pop("loss_agg") == {"mode": "seq-mean-token-mean"}
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(PURE_SAMPLED)))
    s = rcfg.opd_settings(cfg)
    assert s == opd.OPDSettings(**{**SAMPLED_SECTION, "rl_coef": 0.0, "kd_coef": 1.0})
    assert s.pure_distillation and s.sampled_teacher and s.teacher == "frozen"
    assert rcfg.loss_agg_settings(cfg).mode == "global-token-mean"
    assert cfg.wandb.run_name == "opd-sampled-loopcd-w0.5-1p4b"


def test_pure_opd_sampled_config_is_opd_loopcd(env):
    # since 2026-12-20 both use global-token-mean (before: seq-mean-token-mean here, drgrpo
    # there), so the two configs are the same method under two wandb names
    new, base = _naming_free(PURE_SAMPLED), _naming_free("opd_loopcd_1p4b_8gpu.yaml")
    for key in ("rl_coef", "kd_coef"):  # written out here, defaults there
        new["opd"].pop(key)
    assert new == base


PURE_SAMPLED_W1 = "opd_sampled_w1_loopcd_1p4b_8gpu.yaml"


def test_pure_opd_w1_config_is_pure_opd_with_w_1(env):
    # user 2026-12-20: pure OPD (no reward, no beta), frozen anchor, 64 x 8, w 1.0; the w = 0.5
    # version is opd_sampled_loopcd_1p4b_8gpu.yaml itself
    new, base = _naming_free(PURE_SAMPLED_W1), _naming_free(PURE_SAMPLED)
    assert new["opd"].pop("omega") == 1.0 and base["opd"].pop("omega") == 0.5
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(PURE_SAMPLED_W1)))
    s = rcfg.opd_settings(cfg)
    assert s == opd.OPDSettings(**{**SAMPLED_SECTION, "omega": 1.0, "rl_coef": 0.0,
                                   "kd_coef": 1.0})
    assert s.pure_distillation and s.sampled_teacher and s.teacher == "frozen"
    assert s.boost_cap is None and not s.sharpen_only
    assert rcfg.loss_agg_settings(cfg).mode == "global-token-mean"
    assert cfg.verl_overrides.data.train_batch_size == 64 and cfg.args.num_generations == 8
    assert cfg.wandb.run_name == "opd-sampled-loopcd-w1.0-1p4b"


@pytest.mark.parametrize("big, small, w", [
    (PURE_SAMPLED, "opd_sampled_32x8_loopcd_1p4b_8gpu.yaml", "0.5"),
    (PURE_SAMPLED_W1, "opd_sampled_w1_32x8_loopcd_1p4b_8gpu.yaml", "1.0")])
def test_pure_opd_32x8_configs_change_only_the_batch(env, big, small, w):
    # user 2026-12-20: a quick check at 32 prompts x 8 (not in MATCHED_GROUPS: the batch is shared)
    new, base = _naming_free(small), _naming_free(big)
    assert new["args"].pop("num_prompts_per_batch") == 32
    assert base["args"].pop("num_prompts_per_batch") == 64
    for cfg, prompts in ((new, 32), (base, 64)):
        data = cfg["verl_overrides"]["data"]
        actor = cfg["verl_overrides"]["actor_rollout_ref"]["actor"]
        assert data.pop("train_batch_size") == prompts
        assert actor.pop("ppo_mini_batch_size") == prompts
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(small)))
    assert cfg.args.num_generations == 8 and cfg.args.gradient_accumulation_steps == 1
    assert cfg.wandb.run_name == f"opd-sampled-32x8-loopcd-w{w}-1p4b"


@pytest.mark.parametrize("agg", ["seq-mean-token-mean", "token-mean"])
def test_pure_sampled_opd_has_the_pure_k2_gradient_at_ratio_one(agg):
    # why the pure-k2 configs were removed (user 2026-12-18): one update per step, so the PPO
    # ratio is 1 and -A grad log P (sampled) equals -R grad log P (k2); losses differ, not grads
    torch.manual_seed(0)
    logits = torch.randn(3, 5, requires_grad=True)
    log_prob = -F.softplus(logits)
    teacher, mask = torch.randn(3, 5), torch.tensor([[1.0] * 5, [1.0] * 3 + [0.0] * 2, [1.0] * 5])
    grads = {}
    for estimator in ("sampled", "k2"):
        s = opd.OPDSettings.from_mapping({"enabled": True, "estimator": estimator,
                                          "rl_coef": 0.0, "kd_coef": 1.0})
        loss, _ = opd.opd_loss(s, log_prob, log_prob.detach(), mask, 0.2,
                               teacher_log_prob=teacher, loss_agg_mode=agg)
        grads[estimator] = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    torch.testing.assert_close(grads["sampled"], grads["k2"], rtol=1e-5, atol=1e-7)


def test_pure_opd_loss_is_20_times_the_beta_0_05_loss():
    # the same k2 term, coefficient 1 instead of 0.05: loss and gradient scale by exactly 20
    torch.manual_seed(0)
    logits = torch.randn(3, 5, requires_grad=True)
    log_prob = -F.softplus(logits)
    teacher, old = torch.randn(3, 5), torch.randn(3, 5)
    mask = torch.ones(3, 5)
    base = dict(enabled=True, estimator="k2", rl_coef=0.0)
    grads = {}
    for coef in (1.0, 0.05):
        s = opd.OPDSettings.from_mapping({**base, "kd_coef": coef})
        loss, metrics = opd.opd_loss(s, log_prob, old, mask, 0.2, teacher_log_prob=teacher,
                                     advantages=torch.zeros(3, 5),
                                     loss_agg_mode="seq-mean-token-mean")
        assert metrics["loss_term/pg"] == 0.0
        assert metrics["loss_term/kd"] == pytest.approx(loss.item())
        grads[coef] = (loss.item(), torch.autograd.grad(loss, logits, retain_graph=True)[0])
    assert grads[1.0][0] == pytest.approx(20 * grads[0.05][0], rel=1e-5)
    torch.testing.assert_close(grads[1.0][1], 20 * grads[0.05][1], rtol=1e-5, atol=1e-8)


def test_pure_opd_sampled_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(PURE_SAMPLED)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**SAMPLED_SECTION, **COEF_DEFAULTS}
    assert ar["loss_agg"] == {"mode": "global-token-mean", "norm_len": None}
    assert "engine_kwargs" not in ar["rollout"]  # ordinary last-loop rollout
    assert resolved["reference_policy"].startswith("opd teacher: ")
    assert resolved["config"]["wandb"]["run_name"] == "opd-sampled-loopcd-w0.5-1p4b"


@pytest.mark.parametrize("name", sorted(FAMILY))
def test_family_configs_add_only_their_method_keys(env, name):
    new, base = _naming_free(name), _naming_free(BETA005_CONFIG.name)
    for key, value in FAMILY[name].items():
        assert new["opd"].pop(key) == value, key
    base["opd"].pop("omega")
    new["opd"].pop("omega", None)
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(name)))
    assert rcfg.opd_settings(cfg) == opd.OPDSettings(**{**BETA005_SECTION, **FAMILY[name]})
    assert rcfg.loss_agg_settings(cfg).mode == "seq-mean-token-mean"


def test_refresh_kl0025_config_is_the_kl003_config_with_threshold_0_025(env):
    # user 2026-12-06: a lower threshold instead of a refresh cap (fewer refreshes, no third
    # parameter); everything but the threshold and the wandb naming is the kl003 config
    new = _naming_free("grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml")
    old = _naming_free("grpo_k2_refresh_kl003_loopcd_1p4b_8gpu.yaml")
    assert new["opd"].pop("refresh_threshold") == 0.025
    assert old["opd"].pop("refresh_threshold") == 0.03
    assert new == old


REFRESH_W03 = "grpo_k2_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml"


def test_refresh_w03_config_is_the_kl0025_config_with_w_0_3_and_threshold_0_01(env):
    # user 2026-12-18: a smaller extrapolation on the refreshed anchor; kappa scaled with about
    # w^2 (the KL at the start of a phase); everything else is the kappa = 0.025 config
    new, base = _naming_free(REFRESH_W03), _naming_free(REFRESH_KL0025)
    assert new["opd"].pop("omega") == 0.3 and base["opd"].pop("omega") == 0.5
    assert new["opd"].pop("refresh_threshold") == 0.01
    assert base["opd"].pop("refresh_threshold") == 0.025
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(REFRESH_W03)))
    s = rcfg.opd_settings(cfg)
    assert s == opd.OPDSettings(**{**BETA005_SECTION, **FAMILY[REFRESH_KL0025], "omega": 0.3,
                                   "refresh_threshold": 0.01})
    assert s.refresh_teacher and s.boost_cap is None  # the LoopCD form, no bound
    assert cfg.wandb.run_name == "grpo-k2-refresh-kl0.01-loopcd-w0.3-beta0.05-1p4b"


def test_refresh_w03_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(REFRESH_W03)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**BETA005_SECTION, "teacher": "frozen", **EXTRA_DEFAULTS,
                                  **FAMILY[REFRESH_KL0025], "omega": 0.3,
                                  "refresh_threshold": 0.01}
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    assert "engine_kwargs" not in ar["rollout"]  # ordinary last-loop rollout
    assert resolved["reference_policy"].startswith("opd teacher (refreshed anchor): ")
    assert resolved["config"]["wandb"]["run_name"] == (
        "grpo-k2-refresh-kl0.01-loopcd-w0.3-beta0.05-1p4b")


OPD_REFRESH_W03 = "opd_sampled_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml"


def test_opd_refresh_w03_config_is_the_w03_config_as_pure_sampled_opd(env):
    # user 2026-12-18: pure OPD (sampled, no reward, no beta), refreshed anchor, w 0.3, KL 0.01
    new, base = _naming_free(OPD_REFRESH_W03), _naming_free(REFRESH_W03)
    assert new["opd"].pop("estimator") == "sampled" and base["opd"].pop("estimator") == "k2"
    assert new["opd"].pop("rl_coef") == 0.0 and base["opd"].pop("rl_coef") == 1.0
    assert new["opd"].pop("kd_coef") == 1.0 and base["opd"].pop("kd_coef") == 0.05
    # pure OPD: global-token-mean (user 2026-12-20); GRPO + k2 keeps seq-mean-token-mean
    assert new.pop("loss_agg") == {"mode": "global-token-mean"}
    assert base.pop("loss_agg") == {"mode": "seq-mean-token-mean"}
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(OPD_REFRESH_W03)))
    s = rcfg.opd_settings(cfg)
    assert s.pure_distillation and s.refresh_teacher and s.boost_cap is None
    assert (s.omega, s.refresh_threshold, s.refresh_window) == (0.3, 0.01, 5)
    assert cfg.wandb.run_name == "opd-sampled-refresh-kl0.01-loopcd-w0.3-1p4b"


def test_opd_refresh_w03_config_is_pure_opd_with_the_refresh_rule(env):
    new, base = _naming_free(OPD_REFRESH_W03), _naming_free(PURE_SAMPLED)
    assert new["opd"].pop("omega") == 0.3 and base["opd"].pop("omega") == 0.5
    for key, value in {"teacher": "refresh", "refresh_threshold": 0.01,
                       "refresh_window": 5}.items():
        assert new["opd"].pop(key) == value, key
    assert new == base


def test_opd_refresh_w03_dry_run(env, capsys, monkeypatch):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(OPD_REFRESH_W03)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    assert ar["actor"]["opd"] == {**SAMPLED_SECTION, **COEF_DEFAULTS, **FAMILY[REFRESH_KL0025],
                                  "omega": 0.3, "refresh_threshold": 0.01}
    assert ar["loss_agg"] == {"mode": "global-token-mean", "norm_len": None}
    assert resolved["reference_policy"].startswith("opd teacher (refreshed anchor): ")
    assert resolved["config"]["wandb"]["run_name"] == (
        "opd-sampled-refresh-kl0.01-loopcd-w0.3-1p4b")


@pytest.mark.parametrize("stem", ["grpo_k2_loopcd_beta005", "grpo_k2_refresh_kl003_loopcd",
                                  "grpo_k2_refresh_init07_loopcd", "grpo_k2_sharpened"])
def test_family_2p6b_configs_differ_only_in_model_and_batch(env, stem):
    # 2.6B: 32 prompts x 8 = 256 rollouts per step (user 2026-12-12); 1.4B: 64 x 8 = 512
    small, large = _naming_free(f"{stem}_1p4b_8gpu.yaml"), _naming_free(f"{stem}_2p6b_8gpu.yaml")
    assert small.pop("model") == {"num_hidden_layers": 24}
    assert large.pop("model") == {"num_hidden_layers": 48}
    for cfg, prompts in ((small, 64), (large, 32)):
        assert cfg["args"].pop("num_prompts_per_batch") == prompts
        assert cfg["verl_overrides"]["data"].pop("train_batch_size") == prompts
        actor = cfg["verl_overrides"]["actor_rollout_ref"]["actor"]
        assert actor.pop("ppo_mini_batch_size") == prompts
    # 1.4B: the 14,684-row set; 2.6B: its 8,417-row passes 1/4 + 2/4 subset (user 2026-12-18)
    assert small["args"].pop("train_file") == ENV["LOOPRL_TRAIN_FILE"]
    assert large["args"].pop("train_file") == ENV["LOOPRL_TRAIN_FILE_2P6B"]
    assert small == large


@pytest.mark.parametrize("name,status,run_name", [
    ("grpo_k2_refresh_kl003_loopcd_1p4b_8gpu.yaml", "opd teacher (refreshed anchor): ",
     "grpo-k2-refresh-kl0.03-loopcd-w0.5-beta0.05-1p4b"),
    ("grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml", "opd teacher (refreshed anchor): ",
     "grpo-k2-refresh-kl0.025-loopcd-w0.5-beta0.05-1p4b"),
    ("grpo_k2_refresh_init07_loopcd_1p4b_8gpu.yaml", "opd teacher (refreshed anchor): ",
     "grpo-k2-refresh-init0.7-loopcd-w0.5-beta0.05-1p4b"),
    ("grpo_k2_sharpened_1p4b_8gpu.yaml", "opd teacher: ", "grpo-k2-sharpened-w0.5-beta0.05-1p4b"),
    ("grpo_k2_w0_1p4b_8gpu.yaml", "opd teacher: ", "grpo-k2-base-w0-beta0.05-1p4b"),
    ("grpo_k2_refresh_kl003_loopcd_2p6b_8gpu.yaml", "opd teacher (refreshed anchor): ",
     "grpo-k2-refresh-kl0.03-loopcd-w0.5-beta0.05-2p6b"),
    ("grpo_k2_refresh_init07_loopcd_2p6b_8gpu.yaml", "opd teacher (refreshed anchor): ",
     "grpo-k2-refresh-init0.7-loopcd-w0.5-beta0.05-2p6b"),
])
def test_family_dry_runs(env, capsys, monkeypatch, name, status, run_name):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    assert launch.main(["--config", str(paths.config_file(name)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    expected = {**BETA005_SECTION, "teacher": "frozen", **EXTRA_DEFAULTS,
                **FAMILY.get(name.replace("_2p6b_", "_1p4b_"), {})}
    assert ar["actor"]["opd"] == expected
    assert ar["loss_agg"] == {"mode": "seq-mean-token-mean", "norm_len": None}
    assert "engine_kwargs" not in ar["rollout"]  # ordinary last-loop rollout
    assert resolved["reference_policy"].startswith(status)
    assert resolved["config"]["wandb"]["run_name"] == run_name
