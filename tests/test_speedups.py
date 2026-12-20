"""Code-only speedups (2026-12-11, 2026-12-20): same values and gradients, less work (CPU)."""

import sys
import threading
import time
import types
from contextlib import nullcontext

import pytest
import torch

from rltt_baseline import engine_utils
from rltt_baseline import metrics as rmet
from rltt_baseline.ouro_rltt import rltt_per_loop
from rltt_baseline.ouro_rltt.rltt_per_loop import opd_full_kd, per_loop_token_stats

V, H, B, S, T = 13, 6, 2, 7, 4


class CountingHead(torch.nn.Linear):
    calls = 0

    def forward(self, x):
        CountingHead.calls += 1
        return super().forward(x)


def _inputs(seed=42):
    g = torch.Generator().manual_seed(seed)
    head = CountingHead(H, V, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(V, H, generator=g))
    hiddens = [torch.randn(B, S, H, generator=g).requires_grad_() for _ in range(T)]
    labels = torch.randint(0, V, (B, S), generator=g)
    return head, hiddens, labels


def _run(grad_loops, checkpoint_chunks):
    head, hiddens, labels = _inputs()
    CountingHead.calls = 0
    lps, ents = per_loop_token_stats(hiddens, head, labels, temperature=0.7, chunk_size=3,
                                     checkpoint_chunks=checkpoint_chunks, grad_loops=grad_loops)
    forward_calls = CountingHead.calls
    loss = -(lps[-1] * torch.arange(S, dtype=torch.float32)).sum()
    loss.backward()
    grads = [None if h.grad is None else h.grad.clone() for h in hiddens]
    return lps, ents, grads, head.weight.grad.clone(), forward_calls


@pytest.mark.parametrize("checkpoint_chunks", [False, True])
def test_last_loop_grad_gives_identical_values_and_gradients(checkpoint_chunks):
    lps_a, ents_a, grads_a, head_a, _ = _run("all", checkpoint_chunks)
    lps_b, ents_b, grads_b, head_b, _ = _run("last", checkpoint_chunks)
    for a, b in zip(lps_a + ents_a, lps_b + ents_b):
        assert torch.equal(a.detach(), b.detach())
    assert torch.equal(grads_a[-1], grads_b[-1]) and torch.equal(head_a, head_b)
    # loops 1..T-1 get exact zeros on the old path and no gradient at all on the new one
    assert all(g is None or not g.any() for g in grads_a[:-1])
    assert all(g is None for g in grads_b[:-1])
    assert not any(lp.requires_grad for lp in lps_b[:-1]) and lps_b[-1].requires_grad


@pytest.mark.parametrize("grad_loops", ["last", "none"])
def test_no_grad_loops_do_not_leave_a_cached_autocast_cast(grad_loops):
    # torch < 2.11 caches the bf16 cast of a float32 leaf weight made under no_grad and hands it
    # to later calls that need grad, which then get no gradient for lm_head
    def head_grad(mode):
        head, hiddens, labels = _inputs()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lps, _ = per_loop_token_stats(hiddens, head, labels, chunk_size=3, grad_loops=mode)
            later = head(hiddens[-1]).float().logsumexp(-1).sum()  # e.g. extrap_token_stats
        (later - lps[-1].sum() if lps[-1].requires_grad else later).backward()
        return head.weight.grad

    grad = head_grad(grad_loops)
    assert grad is not None and grad.abs().sum() > 0
    if grad_loops == "last":
        assert torch.equal(grad, head_grad("all"))


def test_no_loop_grad_for_extrap():
    head, hiddens, labels = _inputs()
    lps, _ = per_loop_token_stats(hiddens, head, labels, chunk_size=3, grad_loops="none")
    assert not any(lp.requires_grad for lp in lps)
    ref, _ = per_loop_token_stats(hiddens, head, labels, chunk_size=3)
    assert all(torch.equal(a, b.detach()) for a, b in zip(lps, ref))


def test_checkpointed_chunk_calls_lm_head_once_per_chunk_in_forward():
    chunks = -(-S // 3)
    *_, calls_old_equivalent = _run("all", False)
    *_, calls_ckpt = _run("all", True)
    assert calls_old_equivalent == T * chunks
    assert calls_ckpt == T * chunks  # was 2 * T * chunks (a second lm_head for the entropy)


def test_unknown_grad_loops_is_refused():
    head, hiddens, labels = _inputs()
    with pytest.raises(ValueError, match="grad_loops"):
        per_loop_token_stats(hiddens, head, labels, grad_loops="first")


def test_per_loop_grad_only_for_losses_that_read_the_last_loop():
    assert engine_utils.PER_LOOP_GRAD == {"grpo": "last", "opd": "last", "extrap": "none"}
    assert "plc" not in engine_utils.PER_LOOP_GRAD and "rltt" not in engine_utils.PER_LOOP_GRAD


def test_per_loop_grad_mode_skips_last_loop_grad_for_pure_vocab_opd():
    assert engine_utils.per_loop_grad_mode({"method": "grpo"}) == "last"
    assert engine_utils.per_loop_grad_mode({"method": "plc"}) is None
    for estimator in ("full", "topk"):
        pure = {"method": "opd", "opd": {"estimator": estimator, "rl_coef": 0.0}}
        assert engine_utils.per_loop_grad_mode(pure) == "none"
        # KL penalty or RL term reads per_loop_log_probs[..., -1]: keep last-loop grad
        assert engine_utils.per_loop_grad_mode(pure, kl_loss_coef=0.01) == "last"
        with_rl = {"method": "opd", "opd": {"estimator": estimator, "rl_coef": 1.0}}
        assert engine_utils.per_loop_grad_mode(with_rl) == "last"
    for sampled in ("sampled", "k2"):
        cfg = {"method": "opd", "opd": {"estimator": sampled, "rl_coef": 0.0}}
        assert engine_utils.per_loop_grad_mode(cfg) == "last"


def test_topk32_gather_saves_only_indices_and_matches_native_gradient():
    g = torch.Generator().manual_seed(42)
    logits = torch.randn(2, 7, 257, generator=g, requires_grad=True)
    teacher = torch.zeros_like(logits)  # ties must still select distinct columns
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
            lambda x: (saved.append(x.shape), x)[1], lambda x: x):
        actual, _, idx = rltt_per_loop.topk_renormalized(logits, teacher, 32)
    assert saved and all(shape == idx.shape for shape in saved)
    expected = logits.gather(-1, idx).log_softmax(-1)
    assert torch.equal(actual, expected)
    grad = torch.randn(actual.shape, generator=g)
    assert torch.equal(torch.autograd.grad(actual, logits, grad)[0],
                       torch.autograd.grad(expected, logits, grad)[0])


@pytest.mark.parametrize("divergence", ["reverse", "forward"])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_uncheckpointed_topk_opd_matches_checkpointed_and_halves_lm_head_calls(
        monkeypatch, divergence, use_bf16):
    chunks = -(-S // 3)
    weights = torch.arange(1, S + 1, dtype=torch.float32)

    def run(cap, online=False):
        monkeypatch.setattr(rltt_per_loop, "MAX_UNCHECKPOINTED_TOPK", cap)
        g = torch.Generator().manual_seed(123)
        s_head = CountingHead(H, V, bias=False)
        t_head = s_head if online else CountingHead(H, V, bias=False)
        with torch.no_grad():
            s_head.weight.copy_(torch.randn(V, H, generator=g))
            if not online:
                t_head.weight.copy_(torch.randn(V, H, generator=g))
        student = torch.randn(B, S, H, generator=g, requires_grad=True)
        t_ref = torch.randn(B, S, H, generator=g)
        t_last = torch.randn(B, S, H, generator=g)
        CountingHead.calls = 0
        saved_shapes = []
        ctx = torch.autocast("cpu", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with torch.autograd.graph.saved_tensors_hooks(
                lambda x: (saved_shapes.append(tuple(x.shape)), x)[1], lambda x: x):
            with ctx:
                out = opd_full_kd(student, t_ref, t_last, s_head, t_head, 0.5, divergence,
                                  temperature=0.8, chunk_size=3, topk=5, boost_cap=1.5)
        ((out["kd"] * weights).sum()).backward()
        return out, student.grad.clone(), s_head.weight.grad.clone(), CountingHead.calls, saved_shapes

    out_fast, grad_s_fast, grad_w_fast, calls_fast, saved_fast = run(1024)
    out_ckpt, grad_s_ckpt, grad_w_ckpt, calls_ckpt, _ = run(0)
    for key in out_ckpt:
        assert torch.equal(out_fast[key].detach(), out_ckpt[key].detach()), key
    assert torch.equal(grad_s_fast, grad_s_ckpt)
    assert torch.equal(grad_w_fast, grad_w_ckpt)
    # 1 student + 2 teacher lm_head calls per chunk, instead of 2x from checkpoint recomputation
    assert calls_fast == 3 * chunks and calls_ckpt == 6 * chunks
    # autograd saves only (B, chunk, k=5) and (B, chunk, H=6) tensors, never (B, chunk, V=13)
    assert all(len(shape) < 3 or shape[-1] != V for shape in saved_fast)
    # online teacher (teacher_lm_head is student_lm_head) keeps exact lm_head gradients under bf16
    _, _, grad_w_online_fast, _, _ = run(1024, online=True)
    _, _, grad_w_online_ckpt, _, _ = run(0, online=True)
    assert torch.equal(grad_w_online_fast, grad_w_online_ckpt) and grad_w_online_fast.abs().sum() > 0


def test_opd_teacher_on_device_moves_and_restores_on_error():
    moves = []

    class FakeTeacher:
        def to(self, device):
            moves.append(str(device))
            return self

    engine = types.SimpleNamespace(looprl_opd_teacher_model=FakeTeacher())
    with engine_utils.opd_teacher_on_device(engine, offload=False, device="meta"):
        assert moves == []
    with pytest.raises(RuntimeError, match="boom"):
        with engine_utils.opd_teacher_on_device(engine, offload=True, device="meta"):
            assert moves == ["meta"]
            raise RuntimeError("boom")
    assert moves == ["meta", "cpu"]


def test_refresh_trainer_mixin_reads_and_pops_actor_prefixed_kd_sums(tmp_path):
    # verl 0.9.1 RayPPOTrainer._update_actor renames worker metrics with "actor/" before returning
    from looprl_method.refresh import KD_SUM_METRIC, KD_TOKENS_METRIC, RefreshTrainerMixin

    class BaseTrainer:
        def _update_actor(self, *args, **kwargs):
            return types.SimpleNamespace(meta_info={"metrics": {
                "actor/" + KD_SUM_METRIC: [12.0],
                "actor/" + KD_TOKENS_METRIC: [100.0],
                "actor/loss/kd": [0.12],
            }})

    class Trainer(RefreshTrainerMixin, BaseTrainer):
        pass

    trainer = Trainer()
    trainer.global_steps = 1
    trainer.actor_rollout_wg = object()
    trainer.config = types.SimpleNamespace(
        actor_rollout_ref=types.SimpleNamespace(looprl={
            "method": "opd",
            "opd": {
                "enabled": True, "omega": 0.5, "estimator": "topk", "topk": 32,
                "teacher": "refresh", "refresh_phase_ratio": 0.5, "refresh_window": 5,
                "omega_entropy_scaled": True,
            },
        }),
        trainer=types.SimpleNamespace(default_local_dir=str(tmp_path)),
    )
    refresh = trainer._opd_refresh_before_old_log_prob()
    trainer._opd_refresh_after_old_log_prob(
        refresh, {"entropys": torch.full((2, 3), 0.4)}, torch.ones((2, 3)))
    out = trainer._update_actor()
    metrics = out.meta_info["metrics"]
    assert "actor/" + KD_SUM_METRIC not in metrics and KD_SUM_METRIC not in metrics
    assert "actor/" + KD_TOKENS_METRIC not in metrics and KD_TOKENS_METRIC not in metrics
    assert metrics["opd_refresh/kl_topk"] == [pytest.approx(0.12)]
    assert metrics["opd_refresh/threshold"] == [pytest.approx(0.06)]


def test_model_accepts_reads_the_causal_lm_signature():
    class NewForCausalLM(torch.nn.Module):
        def forward(self, input_ids=None, per_loop_grad="all", **kwargs):
            return input_ids

    class OldForCausalLM(torch.nn.Module):
        def forward(self, input_ids=None, **kwargs):
            return input_ids

    wrapper = torch.nn.Sequential(NewForCausalLM())
    assert engine_utils.model_accepts(wrapper, "per_loop_grad")
    assert not engine_utils.model_accepts(torch.nn.Sequential(OldForCausalLM()), "per_loop_grad")


def test_the_model_forward_passes_per_loop_grad():
    # read, not imported: the modeling file needs transformers >= 4.56
    from pathlib import Path

    text = (Path(engine_utils.__file__).parent / "ouro_rltt" / "modeling_ouro.py").read_text()
    assert 'per_loop_grad: str = "all"' in text and "grad_loops=per_loop_grad" in text


# ---------- background writes (checkpoint huggingface/ export) ----------

def test_background_writes_join_and_reraise():
    writes = engine_utils.BackgroundWrites()
    done = []
    writes.start(lambda: (time.sleep(0.05), done.append(1)))
    writes.wait()
    assert done == [1]

    def fail():
        raise OSError("disk full")

    writes.start(fail)
    with pytest.raises(RuntimeError, match="background checkpoint write failed"):
        writes.wait()
    writes.wait()  # the error is reported once


def test_deferred_hf_export_moves_only_the_weight_export(tmp_path):
    from transformers import PretrainedConfig, PreTrainedModel

    class Tiny(PretrainedConfig):
        pass

    class TinyModel(PreTrainedModel):
        config_class = Tiny

        def __init__(self, config):
            super().__init__(config)
            self.w = torch.nn.Linear(2, 2)

    model = TinyModel(Tiny())
    original = PreTrainedModel.save_pretrained
    writes = engine_utils.BackgroundWrites()
    started = threading.Event()
    release = threading.Event()

    def slow_save(self, path, **kwargs):
        started.set()
        release.wait(5)
        return original(self, path, **kwargs)

    PreTrainedModel.save_pretrained = slow_save
    try:
        with engine_utils.deferred_hf_export(writes):
            state = {k: v.clone() for k, v in model.state_dict().items()}
            assert model.save_pretrained(str(tmp_path / "hf"), state_dict=state) is None
            assert started.wait(5) and not (tmp_path / "hf" / "config.json").exists()
        assert PreTrainedModel.save_pretrained is slow_save  # restored after the block
        assert not (tmp_path / "hf" / engine_utils.HF_EXPORT_COMPLETE).exists()
        release.set()
        writes.wait()
        assert (tmp_path / "hf" / "config.json").exists()
        assert (tmp_path / "hf" / engine_utils.HF_EXPORT_COMPLETE).exists()
        # no state_dict (config / tokenizer style call): synchronous
        release.set()
        with engine_utils.deferred_hf_export(writes):
            model.save_pretrained(str(tmp_path / "sync"))
            assert (tmp_path / "sync" / "config.json").exists()
    finally:
        PreTrainedModel.save_pretrained = original


# ---------- driver metrics in background threads ----------

@pytest.fixture(autouse=True)
def _reset_driver_jobs():
    yield
    rmet._DRIVER.update(installed=None, reasoning=None, audit=None)


def _install(monkeypatch, loop_audit=None):
    metric_utils = types.ModuleType("verl.trainer.ppo.metric_utils")
    metric_utils.compute_data_metrics = lambda batch, use_critic=True: {"critic/score/mean": 0.1}
    ppo = types.ModuleType("verl.trainer.ppo")
    ppo.metric_utils = metric_utils
    for name, mod in {"verl": types.ModuleType("verl"),
                      "verl.trainer": types.ModuleType("verl.trainer"),
                      "verl.trainer.ppo": ppo,
                      "verl.trainer.ppo.metric_utils": metric_utils}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    rmet.install_driver_metrics(loop_audit=loop_audit)
    return metric_utils


def test_background_driver_metrics_equal_the_synchronous_ones(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(rmet, "batch_reasoning_metrics",
                        lambda batch, *a: (calls.append(("reasoning", threading.get_ident())),
                                           {"reasoning/accuracy": batch})[1])
    monkeypatch.setattr(rmet, "finalize_pending",
                        lambda directory, batch, *a: (calls.append(("audit",
                                                                    threading.get_ident())),
                                                      {"loop_audit/responses": batch})[1])
    audit = {"dir": str(tmp_path), "save_tokens": True}
    metric_utils = _install(monkeypatch, audit)
    main = threading.get_ident()

    sync = metric_utils.compute_data_metrics(0.25)
    assert sync == {"critic/score/mean": 0.1, "reasoning/accuracy": 0.25,
                    "loop_audit/responses": 0.25}
    assert all(ident == main for _, ident in calls)

    calls.clear()
    rmet.start_reasoning_metrics(0.5)
    rmet.start_loop_audit_finalize(0.5)
    out = metric_utils.compute_data_metrics(0.5)
    assert out == {"critic/score/mean": 0.1, "reasoning/accuracy": 0.5,
                   "loop_audit/responses": 0.5}
    assert sorted(name for name, _ in calls) == ["audit", "reasoning"]
    assert all(ident != main for _, ident in calls)
    # collected once: the next step without background jobs computes synchronously again
    calls.clear()
    metric_utils.compute_data_metrics(0.75)
    assert all(ident == main for _, ident in calls) and len(calls) == 2


def test_a_failed_background_job_raises_like_the_synchronous_call(monkeypatch):
    def boom(*a):
        raise KeyError("token_level_scores")

    monkeypatch.setattr(rmet, "batch_reasoning_metrics", boom)
    metric_utils = _install(monkeypatch)
    rmet.start_reasoning_metrics(object())
    with pytest.raises(KeyError):
        metric_utils.compute_data_metrics(object())


# ---------- loop audit: shard written in the background ----------

def test_native_audit_writes_the_shard_in_the_background(tmp_path):
    from rltt_baseline.verl09_audit import NativeLoopAudit

    audit = NativeLoopAudit.__new__(NativeLoopAudit)
    audit.directory, audit.rank, audit.save_tokens = tmp_path, 3, True
    audit._records, audit._error, audit._temperature, audit._writer = [], None, 1.0, None
    audit.step, audit._active = 7, True
    written = threading.Event()
    seen = {}

    def slow_write(self, step):
        time.sleep(0.05)
        seen.update(step=step, records=list(self._records), temperature=self._temperature)
        written.set()

    audit._records = [{"x": 1}]
    NativeLoopAudit._write = slow_write
    try:
        audit.end()
        assert audit._records == [] and audit._writer is not None
        audit._temperature = 0.5  # the next step's begin() would change it; the shard must not
        audit.flush()
        assert written.is_set() and seen == {"step": 7, "records": [{"x": 1}], "temperature": 1.0}
        assert audit._writer is None
    finally:
        del NativeLoopAudit._write  # back to LoopAudit._write


def test_native_audit_records_an_exception_of_the_background_write(tmp_path):
    from rltt_baseline.verl09_audit import NativeLoopAudit

    audit = NativeLoopAudit.__new__(NativeLoopAudit)
    audit.directory, audit.rank, audit.save_tokens = tmp_path, 1, True
    audit._records, audit._error, audit._temperature, audit._writer = [{"x": 1}], None, 1.0, None
    audit.step, audit._active = 2, True

    def failing(self, step):
        raise OSError("no space left")

    NativeLoopAudit._write = failing
    try:
        audit.end()
        audit.flush()
    finally:
        del NativeLoopAudit._write
    assert "no space left" in (tmp_path / "step_000002" / "error_rank01.txt").read_text()


# ---------- refreshed anchor: copy the actor's shards into the teacher ----------

def _engine(seed, dtype=torch.float32, extra=False):
    torch.manual_seed(seed)
    layers = [torch.nn.Linear(3, 4), torch.nn.Linear(4, 2)]
    if extra:
        layers.append(torch.nn.Linear(2, 2))
    return types.SimpleNamespace(module=torch.nn.Sequential(*layers).to(dtype))


def test_copy_engine_weights_copies_when_the_layouts_match():
    from looprl_method.anchor import copy_engine_weights

    actor, teacher = _engine(1), _engine(2)
    assert copy_engine_weights(actor, teacher)
    for a, b in zip(actor.module.parameters(), teacher.module.parameters()):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()


@pytest.mark.parametrize("kind", ["dtype", "extra"])
def test_copy_engine_weights_refuses_a_different_layout(kind):
    from looprl_method.anchor import copy_engine_weights

    actor = _engine(1)
    teacher = _engine(2, dtype=torch.float64) if kind == "dtype" else _engine(2, extra=True)
    before = [p.clone() for p in teacher.module.parameters()]
    assert not copy_engine_weights(actor, teacher)
    assert all(torch.equal(a, b) for a, b in zip(before, teacher.module.parameters()))


def test_same_layout_compares_fsdp_flat_param_metadata():
    from looprl_method.anchor import same_layout

    a, b = torch.nn.Parameter(torch.zeros(6)), torch.nn.Parameter(torch.zeros(6))
    a._fqns, b._fqns = ("w", "b"), ("w", "b")
    a._shapes, b._shapes = (torch.Size([2, 2]), torch.Size([2])), (torch.Size([2, 2]),
                                                                    torch.Size([2]))
    assert same_layout([("flat", a)], [("flat", b)])
    b._shapes = (torch.Size([4]), torch.Size([2]))
    assert not same_layout([("flat", a)], [("flat", b)])


FSDP_SCRIPT = r'''
import copy, os, sys
import torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
from torch.distributed.fsdp import (CPUOffload, FullyShardedDataParallel as FSDP, MixedPrecision,
                                    ShardingStrategy)
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from looprl_method import anchor

class Blk(nn.Module):
    def __init__(s): super().__init__(); s.l = nn.Linear(8, 8)
    def forward(s, x): return torch.tanh(s.l(x))

class M(nn.Module):  # root unit: emb + head (like embed_tokens / lm_head); blocks wrapped
    def __init__(s):
        super().__init__(); s.emb = nn.Linear(8, 8); s.b = nn.ModuleList([Blk(), Blk()])
        s.head = nn.Linear(8, 8)
    def forward(s, x):
        x = s.emb(x)
        for b in s.b: x = b(x)
        return s.head(x)

def wrap(m, teacher, policy=True):
    return FSDP(m, auto_wrap_policy=ModuleWrapPolicy({Blk}) if policy else None,
                device_id=torch.device("cpu"), sharding_strategy=ShardingStrategy.FULL_SHARD,
                mixed_precision=MixedPrecision(torch.bfloat16, torch.float32, torch.float32),
                cpu_offload=CPUOffload(offload_params=True) if teacher else None)

def run(rank, port, skip_free):
    torch.Tensor.pin_memory = lambda self, *a, **k: self  # no CUDA here
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    if skip_free:
        anchor._free_gathered = lambda handle: None
    torch.manual_seed(0); base = M()
    torch.manual_seed(1); new = M()
    x = torch.randn(4, 8)
    teacher = wrap(copy.deepcopy(base), True)
    actor = wrap(copy.deepcopy(new), False)
    with torch.no_grad():
        teacher(x)  # FSDP keeps the root unit gathered after a no-grad forward
        actor(x)  # the actor's gathered root is bf16; the copy must take the fp32 shard
    ns = lambda e: type("E", (), {"module": e})()
    assert anchor.copy_engine_weights(ns(actor), ns(teacher))
    with torch.no_grad():
        y = teacher(x)
        fresh = wrap(copy.deepcopy(new), True)
        y_fresh = fresh(x)
    same = torch.equal(y, y_fresh)
    other = wrap(copy.deepcopy(base), True, policy=False)  # different handles: refused
    before = [p.clone() for p in other.parameters()]
    refused = not anchor.copy_engine_weights(ns(actor), ns(other))
    untouched = all(torch.equal(a, b) for a, b in zip(before, other.parameters()))
    if rank == 0:
        print("RESULT", same, refused, untouched)
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(run, args=(int(sys.argv[1]), sys.argv[2] == "1"), nprocs=2)
'''


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("skip_free", [False, True])
def test_copy_engine_weights_on_fsdp1_matches_a_rebuilt_teacher(tmp_path, skip_free):
    import os
    import subprocess
    from pathlib import Path

    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is not available")
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "fsdp_copy.py"
    script.write_text(FSDP_SCRIPT)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), str(root / "code")]))
    out = subprocess.run([sys.executable, str(script), str(_free_port()),
                          "1" if skip_free else "0"], env=env, capture_output=True, text=True,
                         timeout=300)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, out.stdout + out.stderr
    same, refused, untouched = (v == "True" for v in line[0].split()[1:])
    assert refused and untouched
    # without freeing the gathered root the teacher mixes the old root with the new blocks
    assert same is (not skip_free)


def test_topk_refresh_token_weighting_verl_engine():
    """Exercise verl's real micro-batch accumulator, DP reduction and trainer shapes."""
    vm = pytest.importorskip("verl.utils.metric")
    from verl.utils.py_functional import append_to_dict
    from looprl_method.refresh import KD_SUM_METRIC, KD_TOKENS_METRIC, kd_token_mean_from_metrics

    ranks = []
    for rank in range(8):
        metrics = {}
        for micro in range(4):  # FSDP forces same_micro_num_in_dp, token counts differ
            append_to_dict(metrics, vm.Metric.from_dict({
                KD_SUM_METRIC: float((rank + 1) ** 2 + micro),
                KD_TOKENS_METRIC: float(100 + rank + micro),
            }, aggregation=vm.AggregationType.SUM))
        ranks.append(metrics)
    actor = {}
    append_to_dict(actor, {"actor/" + key: vm.Metric.aggregate_dp([r[key] for r in ranks])
                           for key in (KD_SUM_METRIC, KD_TOKENS_METRIC)})
    assert kd_token_mean_from_metrics(actor) == 864 / 3360
    assert kd_token_mean_from_metrics(vm.reduce_metrics(actor)) == 864 / 3360
