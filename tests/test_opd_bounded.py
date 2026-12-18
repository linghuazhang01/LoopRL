"""The bounded OPD teacher (``opd.boost_cap``, CPU): no token gets more than ``boost_cap`` times
the anchor's last-loop probability, positions where LoopCD already satisfies that are unchanged,
and the bound is off by default (2026-12-18)."""

import json
import math
import sys

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from looprl_method import opd
from rltt_baseline import config as rcfg
from rltt_baseline import engine_utils, paths
from rltt_baseline.ouro_rltt.rltt_per_loop import (
    bounded_boost,
    extrap_token_stats,
    opd_full_kd,
    opd_teacher_log_probs,
)

W = 0.5
CAP = 1.5


def _logits(seed, shape=(3, 7, 40), scale=4.0):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(*shape, generator=g), scale * torch.randn(*shape, generator=g)


def _junk_position():
    """One position, three tokens: two ordinary ones and a token the last loop gives 1e-3 and the
    reference loop 1e-6 (ratio 1000)."""
    p4 = torch.tensor([[[0.600, 0.399, 0.001]]])
    p1 = torch.tensor([[[0.500, 0.499999, 0.000001]]])
    return p1.log(), p4.log()


def _ratio(z1, z4, cap):
    """log(pi_T / P^(4)) of every token."""
    return opd_teacher_log_probs(z1, z4, W, boost_cap=cap) - F.log_softmax(z4, -1)


def test_no_token_exceeds_the_bound_and_violating_positions_sit_exactly_on_it():
    for seed in range(5):
        z1, z4 = _logits(seed)
        loopcd, bounded = _ratio(z1, z4, None), _ratio(z1, z4, CAP)
        assert (bounded <= math.log(CAP) + 1e-5).all()
        torch.testing.assert_close(opd_teacher_log_probs(z1, z4, W, boost_cap=CAP).exp().sum(-1),
                                   torch.ones(3, 7), atol=1e-5, rtol=0)
        violating = loopcd.max(-1).values > math.log(CAP) + 1e-4
        assert violating.any() and (~violating).any()
        # where LoopCD broke the bound, the largest ratio is now the bound itself (not below it)
        torch.testing.assert_close(bounded.max(-1).values[violating],
                                   torch.full((int(violating.sum()),), math.log(CAP)), atol=1e-5,
                                   rtol=0)


def test_positions_that_already_satisfy_the_bound_are_loopcd_bit_for_bit():
    z1, z4 = _logits(21)
    loopcd = opd_teacher_log_probs(z1, z4, W)
    bounded = opd_teacher_log_probs(z1, z4, W, boost_cap=CAP)
    fine = (loopcd - F.log_softmax(z4, -1)).max(-1).values < math.log(CAP) - 1e-4
    assert fine.any() and (~fine).any()
    assert torch.equal(bounded[fine], loopcd[fine])
    assert not torch.allclose(bounded[~fine], loopcd[~fine])


def test_a_confident_position_keeps_its_sharpening():
    """The top token has a large loop gap (ratio 19) but LoopCD raises it by under 5%: nothing is
    clipped. Capping the factor before normalisation would have flattened this teacher."""
    p4 = torch.tensor([[[0.95, 0.03, 0.02]]])
    p1 = torch.tensor([[[0.05, 0.55, 0.40]]])
    loopcd = opd_teacher_log_probs(p1.log(), p4.log(), W)
    assert torch.equal(opd_teacher_log_probs(p1.log(), p4.log(), W, boost_cap=CAP), loopcd)
    assert loopcd.exp()[0, 0, 0] > 0.99


def test_unclipped_tokens_keep_the_loopcd_proportions():
    z1, z4 = _logits(8)
    log_p4 = F.log_softmax(z4, -1)
    loopcd = opd_teacher_log_probs(z1, z4, W)
    bounded = opd_teacher_log_probs(z1, z4, W, boost_cap=CAP)
    clipped = (bounded - log_p4) > math.log(CAP) - 1e-5
    shift = (bounded - loopcd).masked_fill(clipped, float("nan"))
    # one constant per position on the unclipped tokens (the change of the normaliser)
    spread = torch.nan_to_num(shift, nan=-1e9).max(-1).values - torch.nan_to_num(
        shift, nan=1e9).min(-1).values
    assert (spread.abs() < 1e-4).all()
    # the unclipped tokens share the mass the clipped ones gave up (they never lose), and a token
    # is clipped only at a position where LoopCD broke the bound
    assert (shift[~clipped] > -1e-5).all()
    violating = (loopcd - log_p4).max(-1).values > math.log(CAP) + 1e-4
    assert not clipped[~violating].any() and clipped[violating].any()


def test_the_junk_token_is_raised_1p5_fold_instead_of_30_fold():
    z1, z4 = _junk_position()
    loopcd = opd_teacher_log_probs(z1, z4, W).exp()[0, 0]
    bounded = opd_teacher_log_probs(z1, z4, W, boost_cap=CAP).exp()[0, 0]
    assert loopcd[2] / 0.001 > 30
    torch.testing.assert_close(bounded, torch.tensor([0.64741, 0.35109, 0.0015]), atol=2e-5,
                               rtol=0)


def test_the_level_matches_a_bisection_solution():
    z1, z4 = _logits(4, shape=(1, 6, 25))
    log_p4, log_p1 = F.log_softmax(z4, -1).double(), F.log_softmax(z1, -1).double()
    factor = (W * (log_p4 - log_p1)).exp()
    p4 = log_p4.exp()
    expected = torch.empty_like(p4)
    for i in range(p4.shape[1]):
        m, p = factor[0, i], p4[0, i]
        if (m / (p * m).sum()).max() <= CAP:
            expected[0, i] = p * m / (p * m).sum()
            continue
        lo, hi = m.min().item(), m.max().item()
        for _ in range(200):
            c = 0.5 * (lo + hi)
            lo, hi = (c, hi) if c / (p * m.clamp(max=c)).sum().item() < CAP else (lo, c)
        clipped = m.clamp(max=hi)
        expected[0, i] = p * clipped / (p * clipped).sum()
    got = opd_teacher_log_probs(z1, z4, W, boost_cap=CAP).exp().double()
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-4)


def test_bounded_boost_returns_the_term_itself_when_off_and_carries_no_level_gradient():
    z1, z4 = _logits(7)
    log_p4 = F.log_softmax(z4, -1)
    term = (W * (log_p4 - F.log_softmax(z1, -1))).requires_grad_()
    assert bounded_boost(term, log_p4, None) is term
    out = bounded_boost(term, log_p4, CAP)
    out.sum().backward()
    # gradient 1 on the unclipped entries, 0 on the clipped ones (the level is a constant)
    assert set(term.grad.unique().tolist()) == {0.0, 1.0}
    assert (out <= term).all()


def test_the_bound_is_off_by_default_bit_for_bit():
    z1, z4 = _logits(11)
    log_p4, log_p1 = F.log_softmax(z4.float(), -1), F.log_softmax(z1.float(), -1)
    expected = F.log_softmax((log_p4 + float(W) * (log_p4 - log_p1)) / 1.0, dim=-1)
    assert torch.equal(opd_teacher_log_probs(z1, z4, W), expected)
    labels = torch.randint(0, 40, (3, 7), generator=torch.Generator().manual_seed(0))
    head = torch.nn.Identity()
    off = extrap_token_stats([z1, z4], head, labels, omega=W)
    assert torch.equal(off["log_probs"], extrap_token_stats([z1, z4], head, labels, omega=W,
                                                            boost_cap=None)["log_probs"])
    assert torch.equal(off["log_probs"], expected.gather(-1, labels[..., None])[..., 0])


@pytest.mark.parametrize("chunk_size", [None, 3])
def test_the_sampled_token_teacher_and_the_full_vocabulary_teacher_agree(chunk_size):
    z1, z4 = _logits(5)
    labels = torch.randint(0, 40, (3, 7), generator=torch.Generator().manual_seed(1))
    out = extrap_token_stats([z1, z1 * 0.5, z4], torch.nn.Identity(), labels, omega=W, ref_loop=1,
                             boost_cap=CAP, chunk_size=chunk_size)
    full = opd_teacher_log_probs(z1, z4, W, boost_cap=CAP)
    torch.testing.assert_close(out["log_probs"], full.gather(-1, labels[..., None])[..., 0],
                               atol=1e-6, rtol=0)
    torch.testing.assert_close(out["entropy"], -(full.exp() * full).sum(-1), atol=1e-5, rtol=0)


def test_the_full_vocabulary_loss_uses_the_bounded_teacher():
    z1, z4 = _logits(9)
    student = torch.randn(3, 7, 40, generator=torch.Generator().manual_seed(2), requires_grad=True)
    head = torch.nn.Identity()
    out = opd_full_kd(student, z1, z4, head, head, omega=W, boost_cap=CAP, chunk_size=4)
    log_p = F.log_softmax(student, -1)
    log_q = opd_teacher_log_probs(z1, z4, W, boost_cap=CAP)
    torch.testing.assert_close(out["kd"], (log_p.exp() * (log_p - log_q)).sum(-1), atol=1e-5,
                               rtol=1e-5)
    unbounded = opd_full_kd(student, z1, z4, head, head, omega=W)
    assert not torch.allclose(out["kd"], unbounded["kd"])
    out["kd"].sum().backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_k2_reward_of_a_sampled_token_is_at_most_log_cap():
    """R = log pi_T(y) - log P^(4)(y) when the student is the anchor (right after a refresh)."""
    z1, z4 = _logits(13)
    assert _ratio(z1, z4, CAP).max() <= math.log(CAP) + 1e-5
    assert _ratio(z1, z4, None).max() > 1.0


def test_stacked_refreshes_keep_the_junk_token_small():
    """Anchor <- teacher six times with a static reference loop (full absorption, the worst
    case): LoopCD puts nearly all mass on the ratio-1000 token, the bounded teacher does not."""
    log_p1, start = _junk_position()
    for cap, check in ((None, lambda p: p > 0.99), (CAP, lambda p: p <= 0.001 * CAP ** 6 + 1e-6)):
        log_p4 = start.clone()
        for _ in range(6):
            log_p4 = opd_teacher_log_probs(log_p1, log_p4, W, boost_cap=cap)
        assert check(log_p4.exp()[0, 0, 2].item())


def test_other_caps_are_respected():
    z1, z4 = _logits(17)
    for cap in (1.1, 2.0, 5.0):
        assert _ratio(z1, z4, cap).max() <= math.log(cap) + 1e-5
    # a bound LoopCD never reaches changes nothing
    huge = _ratio(z1, z4, None).max().exp().item() * 2
    assert torch.equal(opd_teacher_log_probs(z1, z4, W, boost_cap=huge),
                       opd_teacher_log_probs(z1, z4, W))


@pytest.mark.parametrize("cap", [1.0, 0.5, True, -2])
def test_boost_cap_must_exceed_one(cap):
    z1, z4 = _logits(0)
    labels = torch.zeros(3, 7, dtype=torch.long)
    with pytest.raises(ValueError, match="boost_cap"):
        extrap_token_stats([z1, z4], torch.nn.Identity(), labels, omega=W, boost_cap=cap)
    with pytest.raises(ValueError, match="boost_cap"):
        opd_full_kd(z4, z1, z4, torch.nn.Identity(), torch.nn.Identity(), omega=W, boost_cap=cap)


def test_boost_cap_needs_the_reference_loop():
    z1, z4 = _logits(0)
    with pytest.raises(ValueError, match="contrast"):
        extrap_token_stats([z1, z4], torch.nn.Identity(), torch.zeros(3, 7, dtype=torch.long),
                           omega=W, contrast=False, boost_cap=CAP)


# ---------- settings ----------

BASE = {"enabled": True, "estimator": "k2", "teacher": "refresh", "refresh_threshold": 0.025}


def test_settings_pass_the_bound_only_when_set():
    off = opd.OPDSettings.from_mapping(BASE)
    assert off.boost_cap is None
    assert off.teacher_model_kwargs() == {
        "return_extrap_log_probs": True, "extrap_omega": 0.5, "extrap_ref_loop": 1,
        "extrap_adaptive": False, "extrap_delta_cap": None, "extrap_ref_grad": False}
    assert "no token above" not in off.describe()
    on = opd.OPDSettings.from_mapping({**BASE, "boost_cap": 1.5})
    assert on.omega == 0.5 and on.boost_cap == 1.5
    assert on.teacher_model_kwargs() == {**off.teacher_model_kwargs(), "extrap_boost_cap": 1.5}
    assert "no token above 1.5x the anchor's last loop" in on.describe()
    assert opd.OPDSettings.from_mapping({**BASE, "boost_cap": 2}).boost_cap == 2.0
    # the vocabulary estimators carry it in the student's forward
    full = {"enabled": True, "estimator": "full"}
    assert "opd_boost_cap" not in opd.OPDSettings.from_mapping(full).student_model_kwargs()
    assert opd.OPDSettings.from_mapping({**full, "boost_cap": 1.5}
                                        ).student_model_kwargs()["opd_boost_cap"] == 1.5
    topk = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "topk", "topk": 32,
                                         "boost_cap": 1.5})
    assert topk.student_model_kwargs()["opd_boost_cap"] == 1.5


@pytest.mark.parametrize("values,error,match", [
    ({"boost_cap": True}, TypeError, "number"),
    ({"boost_cap": "1.5"}, TypeError, "number"),
    ({"boost_cap": 1.0}, ValueError, "boost_cap"),
    ({"boost_cap": 0.5}, ValueError, "boost_cap"),
    ({"boost_cap": float("inf")}, ValueError, "boost_cap"),
    ({"boost_cap": 1.5, "omega": 0, "teacher": "frozen", "refresh_threshold": None},
     ValueError, "omega=0"),
    ({"boost_cap": 1.5, "sharpen_only": True}, ValueError, "sharpen_only"),
])
def test_boost_cap_refusals(values, error, match):
    with pytest.raises(error, match=match):
        opd.OPDSettings.from_mapping({**BASE, **values})


def test_an_older_model_directory_is_refused_instead_of_ignoring_the_bound():
    class NewForCausalLM(torch.nn.Module):
        def forward(self, input_ids=None, extrap_boost_cap=None, opd_boost_cap=None, **kwargs):
            return input_ids

    class OldForCausalLM(torch.nn.Module):
        def forward(self, input_ids=None, **kwargs):
            return input_ids

    names = ("extrap_boost_cap", "opd_boost_cap")
    new, old = torch.nn.Sequential(NewForCausalLM()), torch.nn.Sequential(OldForCausalLM())
    engine_utils.require_model_keywords(new, {"extrap_boost_cap": 1.5}, names)
    engine_utils.require_model_keywords(old, {"extrap_omega": 0.5}, names)   # bound not requested
    for kwargs in ({"extrap_boost_cap": 1.5}, {"opd_boost_cap": 1.5}):
        with pytest.raises(ValueError, match="prepare_model"):
            engine_utils.require_model_keywords(old, kwargs, names)


# ---------- the two saved configs (user 2026-12-18): w = 0.5, boost_cap 1.5 ----------

ENV = {
    "LOOPRL_OURO_DIR": "/models/Ouro-1.4B-Thinking",
    "LOOPRL_MODEL_DIR": "/models/Ouro-1.4B-Thinking-RLTT",
    "LOOPRL_TRAIN_FILE": "/data/deepmath_level6.parquet",
    "LOOPRL_TRAIN_FILE_2P6B": "/data/train_8417.parquet",
    "LOOPRL_MATH500_JSONL": "/data/math500.jsonl",
    "LOOPRL_OUTPUT_DIR": "/out/opd",
    "LOOPRL_ENV_FILE": "/nonexistent/env.local",  # never read a real env.local in tests
}
# pure OPD with the sampled-token estimator (the pure-k2 configs were removed, user 2026-12-18)
REFRESH_CAP = "opd_sampled_refresh_kl0025_cap15_loopcd_1p4b_8gpu.yaml"
ONLINE_CAP = "opd_sampled_online_cap15_loopcd_1p4b_8gpu.yaml"
PURE_OPD = "opd_sampled_loopcd_1p4b_8gpu.yaml"                 # no reward, no beta, frozen teacher


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


def _naming_free(name):
    cfg = OmegaConf.to_container(rcfg.load_config(str(paths.config_file(name))))
    cfg["wandb"].pop("run_name")
    cfg["wandb"].pop("tags")
    return cfg


def test_refresh_cap_config_is_pure_opd_with_the_refresh_rule_and_the_bound(env):
    new, base = _naming_free(REFRESH_CAP), _naming_free(PURE_OPD)
    assert new["opd"].pop("boost_cap") == 1.5 and "boost_cap" not in base["opd"]
    for key, value in {"teacher": "refresh", "refresh_threshold": 0.025,
                       "refresh_window": 5}.items():
        assert new["opd"].pop(key) == value, key
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(REFRESH_CAP)))
    s = rcfg.opd_settings(cfg)
    assert (s.omega, s.boost_cap, s.teacher, s.refresh_threshold, s.refresh_window) == (
        0.5, 1.5, "refresh", 0.025, 5)
    assert (s.estimator, s.rl_coef, s.kd_coef) == ("sampled", 0.0, 1.0)
    assert s.pure_distillation
    assert cfg.wandb.run_name == "opd-sampled-refresh-kl0.025-cap1.5-loopcd-w0.5-1p4b"


def test_online_cap_config_is_the_pure_opd_config_with_the_online_bounded_teacher(env):
    new, base = _naming_free(ONLINE_CAP), _naming_free(PURE_OPD)
    assert new["opd"].pop("boost_cap") == 1.5 and new["opd"].pop("teacher") == "online"
    assert "teacher" not in base["opd"] and "boost_cap" not in base["opd"]
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(ONLINE_CAP)))
    s = rcfg.opd_settings(cfg)
    assert s.online_teacher and s.actor_teacher_log_probs and not s.refresh_teacher
    assert (s.omega, s.boost_cap, s.estimator, s.rl_coef, s.kd_coef) == (
        0.5, 1.5, "sampled", 0.0, 1.0)
    assert s.pure_distillation
    assert s.teacher_model_kwargs()["extrap_boost_cap"] == 1.5
    assert cfg.wandb.run_name == "opd-sampled-online-cap1.5-loopcd-w0.5-1p4b"
    # the two bounded configs share everything but the teacher's schedule
    refresh = _naming_free(REFRESH_CAP)
    for key in ("teacher", "refresh_threshold", "refresh_window"):
        refresh["opd"].pop(key)
    online = _naming_free(ONLINE_CAP)
    online["opd"].pop("teacher")
    assert refresh == online


@pytest.mark.parametrize("name,teacher,policy", [
    (REFRESH_CAP, "refresh", "opd teacher (refreshed anchor"),
    (ONLINE_CAP, "online", "opd teacher (online)"),
])
def test_bounded_configs_dry_run(env, capsys, monkeypatch, name, teacher, policy):
    from rltt_baseline import launch

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "PYTHONPATH"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert launch.main(["--config", str(paths.config_file(name)), "--dry-run"]) == 0
    resolved = json.loads(capsys.readouterr().out)
    section = resolved["verl_overrides"]["actor_rollout_ref"]["actor"]["opd"]
    assert section["boost_cap"] == 1.5 and section["omega"] == 0.5
    assert section["teacher"] == teacher
    assert (section["estimator"], section["rl_coef"], section["kd_coef"]) == ("sampled", 0.0, 1.0)
    assert resolved["reference_policy"].startswith(policy)
    assert "no token above 1.5x" in resolved["reference_policy"]
    assert resolved["verl_overrides"]["actor_rollout_ref"]["loss_agg"] == {
        "mode": "seq-mean-token-mean", "norm_len": None}


# ---------- the four estimators, one rollout per prompt, bounded (user 2026-12-18) ----------

# three estimators: pure k2 is the sampled-token estimator at ratio 1 (removed, user 2026-12-18)
N1_STEMS = {"sampled": "opd_sampled", "topk": "opd_topk32_rkl", "full": "opd_full_rkl"}
N1_FORM = {"sampled": "sampled", "topk": "topk32-rkl", "full": "full-rkl"}


def _n1(estimator, middle):
    return f"{N1_STEMS[estimator]}_{middle}n1_loopcd_1p4b_8gpu.yaml"


def _dry_run(name, capsys, monkeypatch):
    from rltt_baseline import launch

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "PYTHONPATH"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert launch.main(["--config", str(paths.config_file(name)), "--dry-run"]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("estimator", sorted(N1_STEMS))
def test_n1_refresh_cap_configs_are_the_refresh_configs_with_the_bound(env, estimator):
    name = _n1(estimator, "refresh_kl0025_cap15_")
    new, base = _naming_free(name), _naming_free(_n1(estimator, "refresh_kl0025_"))
    assert new["opd"].pop("boost_cap") == 1.5 and "boost_cap" not in base["opd"]
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(name)))
    s = rcfg.opd_settings(cfg)
    assert s.refresh_teacher and s.pure_distillation and s.estimator == estimator
    assert (s.omega, s.boost_cap, s.refresh_threshold, s.refresh_window) == (0.5, 1.5, 0.025, 5)
    form = N1_FORM[estimator]
    assert cfg.wandb.run_name == f"opd-{form}-refresh-kl0025-cap15-n1-loopcd-w0.5-1p4b"
    assert "bounded-teacher" in cfg.wandb.tags and "refresh-anchor" in cfg.wandb.tags


@pytest.mark.parametrize("estimator", sorted(N1_STEMS))
def test_n1_online_cap_configs_are_the_frozen_configs_with_the_online_bounded_teacher(
        env, estimator):
    name = _n1(estimator, "online_cap15_")
    new, base = _naming_free(name), _naming_free(_n1(estimator, ""))
    assert new["opd"].pop("boost_cap") == 1.5 and new["opd"].pop("teacher") == "online"
    assert "teacher" not in base["opd"] and "boost_cap" not in base["opd"]
    assert new == base
    cfg = rcfg.load_config(str(paths.config_file(name)))
    s = rcfg.opd_settings(cfg)
    assert s.online_teacher and s.pure_distillation and s.estimator == estimator
    assert (s.omega, s.boost_cap) == (0.5, 1.5)
    assert cfg.wandb.run_name == f"opd-{N1_FORM[estimator]}-online-cap15-n1-loopcd-w0.5-1p4b"
    assert "online-teacher" in cfg.wandb.tags and "frozen-base" not in cfg.wandb.tags


@pytest.mark.parametrize("middle", ["refresh_kl0025_cap15_", "online_cap15_"])
def test_n1_bounded_configs_differ_only_in_the_estimator(env, middle):
    views = []
    for estimator in sorted(N1_STEMS):
        cfg = _naming_free(_n1(estimator, middle))
        assert cfg["opd"].pop("estimator") == estimator
        assert cfg["opd"].pop("topk", None) == (32 if estimator == "topk" else None)
        views.append(cfg)
    assert all(view == views[0] for view in views)


@pytest.mark.parametrize("estimator,middle,status", [
    ("sampled", "refresh_kl0025_cap15_", "opd teacher (refreshed anchor): "),
    ("topk", "refresh_kl0025_cap15_",
     "opd teacher (refreshed anchor, KL on the teacher's top-32 tokens, renormalised): "),
    ("full", "refresh_kl0025_cap15_", "opd teacher (refreshed anchor, full vocabulary): "),
    ("sampled", "online_cap15_", "opd teacher (online)"),
    ("topk", "online_cap15_", "opd teacher (online, "),
    ("full", "online_cap15_", "opd teacher (online, full vocabulary)"),
])
def test_n1_bounded_dry_runs(env, capsys, monkeypatch, estimator, middle, status):
    resolved = _dry_run(_n1(estimator, middle), capsys, monkeypatch)
    section = resolved["verl_overrides"]["actor_rollout_ref"]["actor"]["opd"]
    assert (section["estimator"], section["boost_cap"], section["omega"]) == (estimator, 1.5, 0.5)
    assert (section["rl_coef"], section["kd_coef"]) == (0.0, 1.0)
    assert section["teacher"] == ("refresh" if middle.startswith("refresh") else "online")
    assert resolved["vendor_args"]["num_generations"] == 1
    assert resolved["vendor_args"]["num_prompts_per_batch"] == 512
    assert resolved["reference_policy"].startswith(status)
    assert "no token above 1.5x" in resolved["reference_policy"]


def test_n1_bounded_configs_are_not_matched_groups(env):
    from test_rltt_baseline import MATCHED_GROUPS

    listed = {name for group in MATCHED_GROUPS.values() for name in group.values()}
    assert not listed & {_n1(e, m) for e in N1_STEMS
                         for m in ("refresh_kl0025_cap15_", "online_cap15_")}
