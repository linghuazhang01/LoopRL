"""The top-k OPD estimator and the pure-OPD group with one rollout per prompt (user 2026-12-16).

Four configs, the same teacher, student and aggregation, only the estimator of the per-position
divergence differs: sampled-token reverse KL as an RL reward (``sampled``), KDRL's ``k2``, the
reverse KL on the teacher's top-32 tokens renormalised (``topk``) and the full-vocabulary reverse
KL (``full``). Pure OPD has no group baseline, so every prompt gets one rollout: 512 x 1 (1.4B)
and 256 x 1 (2.6B), the rollouts per step of the 1.4B / 2.6B groups.
"""

import json

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from test_opd import COEF_DEFAULTS, ENV, _args, _clean_launch_env, _close

from looprl_method import opd
from rltt_baseline import config as rcfg
from rltt_baseline import loss_agg, paths, plc
from rltt_baseline.ouro_rltt.rltt_per_loop import (
    OPD_TOPK_STATS,
    kd_divergence,
    opd_full_kd,
    opd_teacher_log_probs,
    topk_renormalized,
)

# Native verl 0.9.1 requires an explicit validation parquet even for config-only dry runs.
VAL_FILE = "verl_overrides.data.val_files=[math500.parquet]"

V, H, B, S = 40, 6, 2, 5


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


# three estimators; sampled is the reference. Pure k2 is the sampled-token estimator at ratio 1, so
# its configs were removed (user 2026-12-18)
STEMS = {"sampled": "opd_sampled_n1_loopcd", "topk": "opd_topk32_rkl_n1_loopcd",
         "full": "opd_full_rkl_n1_loopcd"}
SIZES = {"1.4B": "1p4b", "2.6B": "2p6b"}
N1_GROUPS = {size: {est: f"{stem}_{tag}_8gpu.yaml" for est, stem in STEMS.items()}
             for size, tag in SIZES.items()}
N1_GROUP = N1_GROUPS["1.4B"]
# prompts per step: one rollout each, the rollouts per step of the size's comparison group
N1_PROMPTS = {"1.4B": 512, "2.6B": 256}
LAYERS = {"1.4B": 24, "2.6B": 48}
OPD_SECTION = {"enabled": True, "omega": 0.5, "ref_loop": 1, "divergence": "reverse",
               "rl_coef": 0.0, "kd_coef": 1.0}
PROMPT_PATHS = (("args", "num_prompts_per_batch"), ("verl_overrides", "data", "train_batch_size"),
                ("verl_overrides", "actor_rollout_ref", "actor", "ppo_mini_batch_size"))
# keys shared with the 1.4B group that the group-size change moves
BATCH_PATHS = {("args", "num_generations"): (1, 8), **{path: (512, 64) for path in PROMPT_PATHS}}


def _models(requires_grad=True):
    g = torch.Generator().manual_seed(42)
    s_head = torch.nn.Linear(H, V, bias=False)
    t_head = torch.nn.Linear(H, V, bias=False)
    with torch.no_grad():
        s_head.weight.copy_(torch.randn(V, H, generator=g))
        t_head.weight.copy_(torch.randn(V, H, generator=g))
    student = torch.randn(B, S, H, generator=g, requires_grad=requires_grad)
    t_ref, t_last = (torch.randn(B, S, H, generator=g) for _ in range(2))
    return s_head, t_head, student, t_ref, t_last


def _manual_topk(s_head, t_head, student, t_ref, t_last, k, divergence, temperature=1.0):
    log_q = opd_teacher_log_probs(t_head(t_ref), t_head(t_last), 0.5, temperature).detach()
    log_p = F.log_softmax(s_head(student) / temperature, -1)
    idx = torch.argsort(log_q, dim=-1, descending=True)[..., :k]
    p, q = log_p.gather(-1, idx), log_q.gather(-1, idx)
    p, q = p - p.logsumexp(-1, keepdim=True), q - q.logsumexp(-1, keepdim=True)
    return kd_divergence(p, q, divergence), log_p, log_q, idx


# ---------- the top-k renormalised divergence ----------

def test_topk_renormalized_is_a_distribution_on_the_teachers_top_k():
    log_p = F.log_softmax(torch.randn(B, S, V), -1)
    log_q = F.log_softmax(torch.randn(B, S, V), -1)
    p, q, idx = topk_renormalized(log_p, log_q, 7)
    _close(p.exp().sum(-1), torch.ones(B, S))
    _close(q.exp().sum(-1), torch.ones(B, S))
    # the set is the teacher's 7 most likely tokens
    assert torch.equal(idx.sort(-1).values, log_q.topk(7, -1).indices.sort(-1).values)
    # renormalising keeps the ratios inside the set
    _close(p[..., 0] - p[..., 1], log_p.gather(-1, idx)[..., 0] - log_p.gather(-1, idx)[..., 1])


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_topk_kd_values_and_stats(divergence, temperature):
    s_head, t_head, student, t_ref, t_last = _models(requires_grad=False)
    out = opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, divergence,
                      temperature=temperature, chunk_size=2, topk=8)
    kd, log_p, log_q, idx = _manual_topk(s_head, t_head, student, t_ref, t_last, 8, divergence,
                                         temperature)
    other, _, _, _ = _manual_topk(s_head, t_head, student, t_ref, t_last, 8,
                                  "forward" if divergence == "reverse" else "reverse",
                                  temperature)
    assert set(out) == {"kd", "kl_other", "teacher_entropy", "top1_agree", *OPD_TOPK_STATS}
    _close(out["kd"], kd)
    _close(out["kl_other"], other)
    _close(out["full_reverse_kl"], kd_divergence(log_p, log_q, "reverse"))
    _close(out["student_topk_mass"], log_p.exp().gather(-1, idx).sum(-1))
    _close(out["teacher_topk_mass"], log_q.exp().gather(-1, idx).sum(-1))
    _close(out["teacher_entropy"], -(log_q.exp() * log_q).sum(-1))
    assert torch.all(out["kd"] >= -1e-6)
    assert torch.all(out["teacher_topk_mass"] <= 1 + 1e-6)


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
def test_topk_with_the_whole_vocabulary_is_the_full_kl(divergence):
    s_head, t_head, student, t_ref, t_last = _models(requires_grad=False)
    full = opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, divergence)
    topk = opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, divergence, topk=V)
    for name in ("kd", "kl_other", "teacher_entropy", "top1_agree"):
        _close(topk[name], full[name])
    _close(topk["student_topk_mass"], torch.ones(B, S))
    _close(topk["full_reverse_kl"], full["kd" if divergence == "reverse" else "kl_other"])


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
def test_topk_gradient_reaches_the_student_on_the_set_only(divergence):
    s_head, t_head, student, t_ref, t_last = _models()
    t_ref.requires_grad_()
    results = []
    for chunk in (None, 2):  # chunking and checkpointing change neither values nor gradients
        out = opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, divergence,
                          chunk_size=chunk, topk=8)
        grads = torch.autograd.grad(out["kd"].sum(), [student, s_head.weight, t_ref,
                                                      t_head.weight], allow_unused=True)
        results.append((out["kd"].detach(), grads))
    kd, _, _, _ = _manual_topk(s_head, t_head, student, t_ref, t_last, 8, divergence)
    ref_grads = torch.autograd.grad(kd.sum(), [student, s_head.weight])
    for value, grads in results:
        _close(value, kd.detach())
        _close(grads[0], ref_grads[0])
        _close(grads[1], ref_grads[1])
        assert grads[2] is None and grads[3] is None  # the teacher gets no gradient

    # on the logits: zero outside the teacher's top-k, and the full KL's step restricted to the set
    z = torch.randn(1, 1, V, requires_grad=True)
    z1, z4 = torch.randn(1, 1, V), torch.randn(1, 1, V)
    out = opd_full_kd(z, z1, z4, torch.nn.Identity(), torch.nn.Identity(), 0.5, divergence,
                      topk=8)
    grad, = torch.autograd.grad(out["kd"].sum(), z)
    idx = opd_teacher_log_probs(z1, z4, 0.5).topk(8, -1).indices
    outside = torch.ones(V, dtype=torch.bool)
    outside[idx.flatten()] = False
    assert torch.all(grad[0, 0, outside] == 0)
    z_k = z.detach().gather(-1, idx).requires_grad_()
    q_k = opd_teacher_log_probs(z1, z4, 0.5).gather(-1, idx)
    ref = kd_divergence(F.log_softmax(z_k, -1), F.log_softmax(q_k, -1), divergence)
    ref_grad, = torch.autograd.grad(ref.sum(), z_k)
    _close(grad.gather(-1, idx), ref_grad)


@pytest.mark.parametrize("topk", [0, 1, 2.5, True])
def test_topk_kd_refuses_a_bad_k(topk):
    s_head, t_head, student, t_ref, t_last = _models(requires_grad=False)
    with pytest.raises(ValueError, match="topk"):
        opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, topk=topk)


# ---------- settings ----------

def test_topk_settings_and_student_kwargs():
    s = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "topk", "topk": 32})
    assert s.full_vocab and s.frozen_teacher_model and not s.sampled_teacher
    assert s.pure_distillation
    assert s.student_model_kwargs() == {"return_opd_kd": True, "opd_omega": 0.5,
                                        "opd_divergence": "reverse", "opd_topk": 32}
    assert "estimator=topk topk=32" in s.describe()
    forward = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "topk", "topk": 32,
                                            "divergence": "forward"})
    assert forward.student_model_kwargs()["opd_divergence"] == "forward"
    # the other estimators pass no opd_topk (model directories before 2026-12-16 lack it)
    full = opd.OPDSettings.from_mapping({"enabled": True, "estimator": "full"})
    assert "opd_topk" not in full.student_model_kwargs() and full.topk is None


@pytest.mark.parametrize("values, error, match", [
    ({"estimator": "topk"}, ValueError, "needs opd.topk"),
    ({"estimator": "topk", "topk": 1}, ValueError, "needs opd.topk"),
    ({"estimator": "topk", "topk": 32.0}, TypeError, "integer"),
    ({"estimator": "full", "topk": 32}, ValueError, "only applies"),
    ({"estimator": "k2", "topk": 32}, ValueError, "only applies"),
    ({"estimator": "topk", "topk": 32, "student_loop": 2}, ValueError, "student_loop"),
])
def test_topk_refusals(values, error, match):
    with pytest.raises(error, match=match):
        opd.OPDSettings.from_mapping({"enabled": True, **values})


# ---------- the verl 0.9 objective ----------

def test_native_objective_topk_logs_the_extra_stats():
    from rltt_baseline.verl09_losses import objective

    mask = torch.ones(B, S)
    mask[1, -2:] = 0
    kd = (torch.rand(B, S) + 0.1).requires_grad_()
    ell = torch.rand(B, S, 4) * -2
    extra = {"full_reverse_kl": torch.rand(B, S) + 1.0, "student_topk_mass": torch.rand(B, S),
             "teacher_topk_mass": torch.rand(B, S)}
    output = dict(log_probs=ell[..., -1], entropy=torch.zeros(B, S), per_loop_log_probs=ell,
                  per_loop_entropies=torch.zeros(B, S, 4), opd_kd=kd,
                  opd_kl_other=torch.rand(B, S), opd_teacher_entropy=torch.ones(B, S),
                  opd_top1_agree=torch.ones(B, S),
                  **{f"opd_{name}": value for name, value in extra.items()})
    batch = dict(old_log_probs=ell[..., -1] - 0.01, response_mask=mask,
                 advantages=torch.ones(B, S))
    settings = dict(method="opd", opd=dict(enabled=True, estimator="topk", topk=32),
                    loss_agg=dict(mode="seq-mean-token-mean"))
    actual, metrics = objective(dict(clip_ratio=0.2), settings, output, batch)
    row_div = loss_agg.row_divisors(loss_agg.LossAggSettings(mode="seq-mean-token-mean"), mask)
    _close(actual, plc.agg_term(kd, mask, "token-mean", row_div))
    mean = lambda x: float((x * mask).sum() / mask.sum())  # noqa: E731
    assert metrics["opd/reverse_kl"] == pytest.approx(mean(kd.detach()))
    for name, value in extra.items():
        assert metrics[f"opd/{name}"] == pytest.approx(mean(value))
    del output["opd_kd"]
    with pytest.raises(ValueError, match="opd_kd"):
        objective({}, settings, output, batch)


# ---------- the pure-OPD group, one rollout per prompt ----------

def _naming_free(name):
    cfg = OmegaConf.to_container(rcfg.load_config(str(paths.config_file(name))))
    cfg["wandb"].pop("run_name")
    cfg["wandb"].pop("tags")
    return cfg


def _pop(d, path):
    for key in path[:-1]:
        d = d[key]
    return d.pop(path[-1])


@pytest.mark.parametrize("size", sorted(SIZES))
@pytest.mark.parametrize("estimator", sorted(STEMS))
def test_group_configs_differ_only_in_the_estimator(env, size, estimator):
    group = N1_GROUPS[size]
    new, ref = _naming_free(group[estimator]), _naming_free(group["sampled"])
    new_opd, ref_opd = new.pop("opd"), ref.pop("opd")
    assert new == ref  # loss_agg included: global-token-mean in all (user 2026-12-20)
    assert ref_opd == {**OPD_SECTION, "estimator": "sampled"}
    extra = {"topk": 32} if estimator == "topk" else {}
    assert new_opd == {**OPD_SECTION, "estimator": estimator, **extra}
    cfg = rcfg.load_config(str(paths.config_file(group[estimator])))
    s = rcfg.opd_settings(cfg)
    assert s.pure_distillation and s.teacher == "frozen" and s.divergence == "reverse"
    assert rcfg.loss_agg_settings(cfg).mode == "global-token-mean"
    form = {"sampled": "sampled", "topk": "topk32-rkl", "full": "full-rkl"}[estimator]
    assert cfg.wandb.run_name == f"opd-{form}-n1-loopcd-w0.5-{SIZES[size]}"
    assert cfg.model.num_hidden_layers == LAYERS[size]
    assert cfg.args.num_generations == 1
    assert all(_pop(OmegaConf.to_container(cfg), path) == N1_PROMPTS[size]
               for path in PROMPT_PATHS)
    assert cfg.args.max_steps == 100 and cfg.args.gradient_accumulation_steps == 1
    # 100 steps fit in num_train_epochs passes over the 14,684 training rows
    assert (14684 // N1_PROMPTS[size]) * cfg.args.num_train_epochs >= cfg.args.max_steps


def test_group_is_the_1p4b_group_with_one_rollout_per_prompt(env):
    # the shared settings equal the 1.4B group's except the group size, the prompts per step and
    # the mini-batch: the same 512 rollouts per step, one update per step, 100 steps
    new, old = _naming_free(N1_GROUP["sampled"]), _naming_free("opd_sampled_loopcd_1p4b_8gpu.yaml")
    for path, (n1, group) in BATCH_PATHS.items():
        assert _pop(new, path) == n1 and _pop(old, path) == group, path
    assert new == old


def test_group_full_config_is_the_full_rkl_config_with_one_rollout_per_prompt(env):
    new, old = _naming_free(N1_GROUP["full"]), _naming_free("opd_full_rkl_loopcd_1p4b_8gpu.yaml")
    for path, (n1, group) in BATCH_PATHS.items():
        assert _pop(new, path) == n1 and _pop(old, path) == group, path
    # the n1 config writes the default coefficients out
    assert new["opd"].pop("rl_coef") == 0.0 and new["opd"].pop("kd_coef") == 1.0
    assert new == old


@pytest.mark.parametrize("estimator", sorted(STEMS))
def test_2p6b_configs_differ_only_in_model_and_batch(env, estimator):
    # as between the 1.4B and 2.6B groups: the model and the prompts per step (512 / 256)
    small = _naming_free(N1_GROUPS["1.4B"][estimator])
    large = _naming_free(N1_GROUPS["2.6B"][estimator])
    assert small.pop("model") == {"num_hidden_layers": 24}
    assert large.pop("model") == {"num_hidden_layers": 48}
    for path in PROMPT_PATHS:
        assert _pop(small, path) == 512 and _pop(large, path) == 256, path
    # 1.4B: the 14,684-row set; 2.6B: its 8,417-row passes 1/4 + 2/4 subset (user 2026-12-18)
    assert small["args"].pop("train_file") == ENV["LOOPRL_TRAIN_FILE"]
    assert large["args"].pop("train_file") == ENV["LOOPRL_TRAIN_FILE_2P6B"]
    assert small == large


def test_groups_are_not_matched_groups(env):
    from test_rltt_baseline import MATCHED_GROUPS

    listed = {name for group in MATCHED_GROUPS.values() for name in group.values()}
    assert not listed & {name for group in N1_GROUPS.values() for name in group.values()}


@pytest.mark.parametrize("size", sorted(SIZES))
@pytest.mark.parametrize("estimator,status", [
    ("sampled", "opd teacher: "),
    ("topk", "opd teacher (full vocabulary, KL on the teacher's top-32 tokens, renormalised)"),
    ("full", "opd teacher (full vocabulary)"),
])
def test_group_dry_runs(env, capsys, monkeypatch, size, estimator, status):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    name = N1_GROUPS[size][estimator]
    assert launch.main(["--config", str(paths.config_file(name)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    ar = resolved["verl_overrides"]["actor_rollout_ref"]
    extra = {"topk": 32} if estimator == "topk" else {}
    assert ar["actor"]["opd"] == {**COEF_DEFAULTS, **OPD_SECTION, "estimator": estimator, **extra}
    prompts = N1_PROMPTS[size]
    assert ar["actor"]["ppo_mini_batch_size"] == prompts
    assert resolved["verl_overrides"]["data"]["train_batch_size"] == prompts
    assert ar["loss_agg"] == {"mode": "global-token-mean", "norm_len": None}
    assert "engine_kwargs" not in ar["rollout"]  # ordinary last-loop rollout
    vendor = resolved["vendor_args"]
    assert vendor["num_generations"] == 1 and vendor["num_prompts_per_batch"] == prompts
    train_env = "LOOPRL_TRAIN_FILE_2P6B" if size == "2.6B" else "LOOPRL_TRAIN_FILE"
    assert vendor["train_file"] == ENV[train_env] and vendor["seed"] == 42
    assert resolved["config"]["model"] == {"num_hidden_layers": LAYERS[size]}
    assert resolved["reference_policy"].startswith(status)
    assert resolved["config"]["wandb"]["mode"] == "online"


def test_topk_overrides(env):
    cfg = rcfg.load_config(str(paths.config_file(N1_GROUP["topk"])))
    overrides = rcfg.add_opd_overrides(cfg, rcfg.verl_overrides(cfg), _args())
    assert overrides["actor_rollout_ref"]["actor"]["opd"]["topk"] == 32
    assert overrides["actor_rollout_ref"]["actor"]["opd"]["estimator"] == "topk"


# ---------- the refreshed-anchor copies (user 2026-12-16) ----------

KAPPA = {"1.4B": (0.025, "kl0025"), "2.6B": (0.03, "kl003")}
REFRESH_STEMS = {"sampled": "opd_sampled", "topk": "opd_topk32_rkl", "full": "opd_full_rkl"}


def _refresh_name(size, estimator):
    kappa, ktag = KAPPA[size]
    return f"{REFRESH_STEMS[estimator]}_refresh_{ktag}_n1_loopcd_{SIZES[size]}_8gpu.yaml"


@pytest.mark.parametrize("size", sorted(SIZES))
@pytest.mark.parametrize("estimator", sorted(STEMS))
def test_refresh_configs_are_the_frozen_configs_with_the_refresh_rule(env, size, estimator):
    name = _refresh_name(size, estimator)
    new, frozen = _naming_free(name), _naming_free(N1_GROUPS[size][estimator])
    kappa = KAPPA[size][0]
    assert new["opd"].pop("teacher") == "refresh"
    assert new["opd"].pop("refresh_threshold") == kappa
    assert new["opd"].pop("refresh_window") == 5
    assert new == frozen
    cfg = rcfg.load_config(str(paths.config_file(name)))
    s = rcfg.opd_settings(cfg)
    assert s.refresh_teacher and s.pure_distillation and s.estimator == estimator
    assert s.refresh_rule().threshold == kappa
    form = {"sampled": "sampled", "topk": "topk32-rkl", "full": "full-rkl"}[estimator]
    assert cfg.wandb.run_name == (f"opd-{form}-refresh-{KAPPA[size][1]}-n1-loopcd-w0.5-"
                                  f"{SIZES[size]}")
    assert "refresh-anchor" in cfg.wandb.tags and "frozen-base" not in cfg.wandb.tags


@pytest.mark.parametrize("size", sorted(SIZES))
@pytest.mark.parametrize("estimator,status,statistic", [
    ("sampled", "opd teacher (refreshed anchor): ", "KL k1"),
    ("topk", "opd teacher (refreshed anchor, KL on the teacher's top-32 tokens, renormalised): ",
     "top-k renormalised KL"),
    ("full", "opd teacher (refreshed anchor, full vocabulary): ", "full-vocabulary KL"),
])
def test_refresh_dry_runs(env, capsys, monkeypatch, size, estimator, status, statistic):
    from rltt_baseline import launch

    _clean_launch_env(monkeypatch)
    name = _refresh_name(size, estimator)
    assert launch.main(["--config", str(paths.config_file(name)), "--dry-run", VAL_FILE]) == 0
    resolved = json.loads(capsys.readouterr().out)
    section = resolved["verl_overrides"]["actor_rollout_ref"]["actor"]["opd"]
    assert section["teacher"] == "refresh" and section["refresh_threshold"] == KAPPA[size][0]
    assert section["refresh_window"] == 5 and section["estimator"] == estimator
    assert resolved["vendor_args"]["num_generations"] == 1
    assert resolved["vendor_args"]["num_prompts_per_batch"] == N1_PROMPTS[size]
    assert resolved["reference_policy"].startswith(status)
    assert f"5-step mean of {statistic} < {KAPPA[size][0]}" in resolved["reference_policy"]


def test_refresh_configs_are_not_matched_groups(env):
    from test_rltt_baseline import MATCHED_GROUPS

    listed = {name for group in MATCHED_GROUPS.values() for name in group.values()}
    assert not listed & {_refresh_name(s, e) for s in SIZES for e in STEMS}
