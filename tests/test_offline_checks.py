"""CPU tests of the offline M3 checks (``looprl_method.offline``)."""

import json
from types import SimpleNamespace

import pytest
import torch

from looprl_method.offline import compare_evals as ce
from looprl_method.offline import dev_manifest as dm
from looprl_method.offline import sample as smp
from looprl_method.offline import teacher_probe as tp
from looprl_method.offline import teacher_stats as ts

V = 37


def _logp(*shape, scale=2.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(scale * torch.randn(*shape, V, generator=g, dtype=torch.float64), -1)


def _four(seed=0, n=5):
    l4b, l1b = _logp(n, seed=seed), _logp(n, seed=seed + 1)
    l4t = torch.log_softmax(l4b + 0.3 * _logp(n, seed=seed + 2), -1)
    l1t = torch.log_softmax(l1b + 0.3 * _logp(n, seed=seed + 3), -1)
    return l4b, l1b, l4t, l1t


# ------------------------------------------------------------------------- teacher_stats
@pytest.mark.parametrize("w", [0.5, 1 / 3, 0.2])
def test_d4_gradient_is_matched_frozen_plus_loop1_drift(w):
    """grad_z KL(p || sg pi_D4) = (1 - w) grad_z KL(p || sg q_omega0) + w p (delta - E_p delta)."""
    l4b, l1b, l4t, l1t = _four()
    z = l4t.clone().requires_grad_(True)
    log_p = torch.log_softmax(z, -1)
    log_d4 = torch.log_softmax(l4b + w * (log_p.detach() - l1t), -1)
    ts.kl(log_p, log_d4).sum().backward()
    omega0 = w / (1 - w)
    p = l4t.exp()
    delta = l1t - l1b
    expected = ((1 - w) * ts.kl_logit_grad(l4t, ts.teacher(l4b, l1b, omega0))
                + w * p * (delta - (p * delta).sum(-1, keepdim=True)))
    torch.testing.assert_close(z.grad, expected)


def test_kl_logit_grad_matches_autograd():
    l4b, l1b, l4t, _ = _four(seed=4)
    log_q = ts.teacher(l4b, l1b, 0.5)
    z = l4t.clone().requires_grad_(True)
    ts.kl(torch.log_softmax(z, -1), log_q).sum().backward()
    torch.testing.assert_close(z.grad, ts.kl_logit_grad(l4t, log_q))


def test_a_stats_pieces_and_summary():
    l4b, l1b, l4t, l1t = _four(seed=7)
    w, beta = 0.5, 0.05
    stats = ts.a_stats(l4b, l1b, l4t, l1t, w=w, beta=beta)
    p = l4t.exp()
    delta = l1t - l1b
    d1 = beta * w * p * (delta - (p * delta).sum(-1, keepdim=True))
    d0 = beta * (1 - w) * ts.kl_logit_grad(l4t, ts.teacher(l4b, l1b, 1.0))
    torch.testing.assert_close(stats["d1_sq"], (d1 * d1).sum(-1))
    torch.testing.assert_close(stats["d0_sq"], (d0 * d0).sum(-1))
    torch.testing.assert_close(stats["d1_dot_d0"], (d1 * d0).sum(-1))
    summary = ts.summarize(ts.pool(stats))
    assert summary["positions"] == 5
    assert summary["grad_ratio_drift_to_static"] == pytest.approx(
        float(((d1 * d1).sum() / (d0 * d0).sum()) ** 0.5))
    assert summary["ratio_var_delta_to_var_fb"] > 0


def test_unchanged_checkpoint_has_no_drift_and_no_rank_movement():
    l4b, l1b, _, _ = _four(seed=9)
    stats = ts.a_stats(l4b, l1b, l4b, l1b)
    assert float(stats["var_delta"].abs().max()) == 0
    assert float(stats["d1_sq"].max()) == 0
    torch.testing.assert_close(stats["kl_d4"], stats["kl_frozen"])  # D4 = frozen teacher at t=0
    rank = ts.rank_stats(l4b, l1b, l4b, l1b, eos_id=3)
    assert float(rank["tv_rank"].max()) < 1e-12
    assert float(rank["top1_swap"].max()) == 0
    assert float(rank["eos_abs_shift"].max()) < 1e-12


def test_rank_teacher_is_a_permutation_of_the_initial_teacher():
    l4b, l1b, l4t, l1t = _four(seed=11)
    log_q0 = ts.teacher(l4b, l1b, 0.5)
    z = 1.5 * l4t - 0.5 * l1t
    q_r = ts.rank_teacher(log_q0, z)
    torch.testing.assert_close(q_r.sum(-1), torch.ones(5, dtype=q_r.dtype))
    torch.testing.assert_close(torch.sort(q_r, -1).values, torch.sort(log_q0.exp(), -1).values)
    torch.testing.assert_close(ts.entropy(q_r.log()), ts.entropy(log_q0))
    # depends on z only through its ranking
    torch.testing.assert_close(ts.rank_teacher(log_q0, 3.0 * z + 1.0), q_r)
    # z with q0's own ranking gives q0 back
    torch.testing.assert_close(ts.rank_teacher(log_q0, log_q0), log_q0.exp())
    assert torch.equal(q_r.argmax(-1), z.argmax(-1))


def test_rank_teacher_ties_are_deterministic():
    log_q0 = torch.log_softmax(torch.tensor([[3.0, 2.0, 1.0, 0.0]]), -1)
    z = torch.zeros(1, 4)
    torch.testing.assert_close(ts.rank_teacher(log_q0, z), log_q0.exp())  # ties by token id


# ------------------------------------------------------------------------- teacher_probe
class _Loops(torch.nn.Module):
    """A fake looped LM: loop t's hidden state is a fixed function of the token embeddings."""

    def __init__(self, vocab=V, hidden=8, loops=4, seed=0, tie=True):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.config = SimpleNamespace(tie_word_embeddings=tie, early_exit_threshold=None)
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.mix = torch.nn.Parameter(torch.randn(loops, hidden, hidden, generator=g) * 0.5)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
        with torch.no_grad():
            self.model.embed_tokens.weight.copy_(torch.randn(vocab, hidden, generator=g))
        if tie:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, use_cache=False, return_loop_hidden_states=False):
        h = self.model.embed_tokens(input_ids).cumsum(1)
        hs = []
        for m in self.mix:
            h = torch.tanh(h @ m)
            hs.append(h)
        return SimpleNamespace(loop_hidden_states=hs)


def test_checkpoint_state_strips_wrappers_and_fills_tied_head(tmp_path):
    from safetensors.torch import save_file

    src, dst = _Loops(seed=1), _Loops(seed=2)
    state = {"_fsdp_wrapped_module." + k: v.clone() for k, v in src.state_dict().items()
             if k != "lm_head.weight"}
    save_file(state, str(tmp_path / "model.safetensors"))
    loaded = tp.checkpoint_state(str(tmp_path), dst)
    dst.load_state_dict(loaded, strict=True)
    torch.testing.assert_close(dst.lm_head.weight, src.model.embed_tokens.weight)
    torch.testing.assert_close(dst.mix, src.mix)


def test_checkpoint_state_rejects_missing_parameters(tmp_path):
    from safetensors.torch import save_file

    src = _Loops(seed=1, tie=False)
    save_file({"model.embed_tokens.weight": src.model.embed_tokens.weight.detach().clone()},
              str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError):
        tp.checkpoint_state(str(tmp_path), _Loops(seed=2, tie=False))


def _prefix_file(tmp_path, n=6):
    g = torch.Generator().manual_seed(0)
    path = tmp_path / "samples.jsonl"
    with open(path, "w") as fh:
        for i in range(n):
            prompt = torch.randint(0, V, (5,), generator=g).tolist()
            resp = torch.randint(0, V, (7 + i,), generator=g).tolist() + [2]
            fh.write(json.dumps({"id": f"{i}:0", "prompt_ids": prompt, "response_ids": resp,
                                 "correct": i % 2 == 0,
                                 "finish_reason": "stop" if i < 5 else "length"}) + "\n")
    return path


def test_probe_end_to_end_on_a_fake_model(tmp_path, monkeypatch):
    models = {None: _Loops(seed=1), "ckpt": _Loops(seed=3), "same": _Loops(seed=1)}
    monkeypatch.setattr(tp, "load_model", lambda model_dir, weights_dir=None, device="cuda":
                        models[weights_dir])
    prefixes = _prefix_file(tmp_path)
    out = tmp_path / "probe"
    assert tp.main(["--model-dir", "unused", "--prefixes", str(prefixes), "--out", str(out),
                    "--checkpoint", "moved=ckpt", "--checkpoint", "unchanged=same",
                    "--dtype", "fp32", "--device", "cpu", "--chunk", "4",
                    "--bootstrap", "50", "--final-tokens", "3"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["settings"]["eos_id"] == 2  # most common last token of stopped responses
    moved, same = summary["checkpoints"]["moved"], summary["checkpoints"]["unchanged"]
    total = sum(7 + i + 1 for i in range(6))
    assert moved["overall"]["positions"] == total
    assert moved["buckets"]["final"]["positions"] + moved["buckets"]["body"]["positions"] == total
    assert same["overall"]["mean_var_delta"] == 0
    assert same["overall"]["mean_tv_rank"] < 1e-6
    assert moved["overall"]["mean_tv_rank"] > 0
    assert set(moved["by_correct"]) == {"correct", "wrong"}
    lo, hi = moved["ci95_over_prefixes"]["ratio_var_delta_to_var_fb"]
    assert lo <= moved["overall"]["ratio_var_delta_to_var_fb"] <= hi
    lines = (out / "per_prefix_moved.jsonl").read_text().splitlines()
    assert len(lines) == 6 and json.loads(lines[0])["id"] == "0:0"


def test_probe_positions_predict_the_response(monkeypatch):
    """Position i of the hidden states predicts token i + 1: the slice must start at P - 1."""
    m = _Loops(seed=1)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    h1, h4 = tp.loop_hiddens(m, ids, 2, 5, autocast=False)
    full = m(ids).loop_hidden_states
    torch.testing.assert_close(h1, full[0][0, 2:5])
    torch.testing.assert_close(h4, full[-1][0, 2:5])


# ------------------------------------------------------------------------- dev_manifest
def test_batches_and_slices():
    order = list(range(10, 31))  # 21 items, batch 4 -> 5 batches, one dropped
    epoch = dm.batches(order, 4)
    assert len(epoch) == 5 and epoch[1] == [14, 15, 16, 17]
    assert dm.slice_batches(epoch, 2, 3) == [(2, 14), (2, 15), (2, 16), (2, 17),
                                            (3, 18), (3, 19), (3, 20), (3, 21)]
    with pytest.raises(ValueError):
        dm.slice_batches(epoch, 4, 6)


def test_default_slices_fit_the_epoch_and_do_not_overlap():
    epoch_batches = 14684 // 64
    assert epoch_batches == 229
    spans = [(a, b) for _, a, b in dm.DEFAULT_SLICES]
    assert all(1 <= a <= b <= epoch_batches for a, b in spans)
    covered = [x for a, b in spans for x in range(a, b + 1)]
    assert len(covered) == len(set(covered))


def test_strip_instruction_and_normalize():
    text, ok = dm.strip_instruction("Find $x$.\n" + dm.INSTRUCTION_SUFFIX + " ")
    assert ok and text == "Find $x$."
    assert dm.strip_instruction("Find x.") == ("Find x.", False)
    assert dm.normalize(r"Let  $\left( x \right)$\,") == dm.normalize(r"let ( x )")


def test_test_index_matches_exact_and_ngram():
    tests = [("aime:1", "Find the number of ordered pairs of positive integers such that the sum "
                        "of their reciprocals is one third.")]
    index = dm.TestIndex(tests)
    exact = index.match("find the number of ordered pairs of positive integers such that the sum "
                        "of their reciprocals is one third.", 0.5)
    assert exact["kind"] == "exact"
    near = index.match("Find the number of ordered pairs of positive integers such that the sum "
                       "of their reciprocals is one fourth.", 0.5)
    assert near["kind"] == "ngram" and near["test_id"] == "aime:1"
    other = "Compute the integral of x squared from zero to one please now."
    assert index.match(other, 0.5) is None


def test_wandb_check():
    epoch = [[0, 1], [2, 3]]
    lengths = {0: 10, 1: 20, 2: 30, 3: 50}
    ok = dm.wandb_check(epoch, lengths, [{"_step": 1, "prompt_length/mean": 15.0},
                                         {"_step": 2, "prompt_length/mean": 40.0}])
    assert ok["ok"] and ok["steps_compared"] == 2
    bad = dm.wandb_check(epoch, lengths, [{"_step": 1, "prompt_length/mean": 16.0}])
    assert not bad["ok"] and bad["mismatched_steps"] == [1]


def test_load_questions_key_detection(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "a", "question": "What is 1+1?"}) + "\n")
    assert dm.load_questions(str(path)) == [("a", "What is 1+1?")]


# ------------------------------------------------------------------------- sample / compare
def test_sample_seed_is_deterministic_and_distinct():
    assert smp.sample_seed(5, 0, 42) == smp.sample_seed(5, 0, 42)
    seeds = {smp.sample_seed(p, k, 42) for p in range(50) for k in range(4)}
    assert len(seeds) == 200 and all(0 <= s < 2 ** 31 for s in seeds)


def _run(tmp_path, name, outcomes, trunc=None, tokens=100, summary=None):
    d = tmp_path / name
    d.mkdir()
    with open(d / "samples.jsonl", "w") as fh:
        for i, per in enumerate(outcomes):
            for k, ok in enumerate(per):
                t = trunc[i][k] if trunc else 0
                fh.write(json.dumps({"problem_index": i, "sample": k, "correct": bool(ok),
                                     "finish_reason": "length" if t else "stop",
                                     "response_tokens": tokens}) + "\n")
    (d / "summary.json").write_text(json.dumps(summary or {"slice_sha256": "s",
                                                           "problem_ids_sha256": "p"}))
    return ce.load_run(d)


def test_compare_identical_runs(tmp_path):
    outcomes = [[1, 0, 1, 1], [0, 0, 1, 0], [1, 1, 1, 1]]
    a, b = _run(tmp_path, "a", outcomes), _run(tmp_path, "b", outcomes)
    result = ce.compare(a, b, reps=200)
    assert result["point"]["acc_diff"] == 0 and result["ci95"]["acc_diff"] == [0.0, 0.0]
    assert result["point"]["len_ratio"] == 1.0
    assert ce.check1(result, -0.03, 0.02, 1.15)["pass"]


def test_compare_detects_a_drop_and_rule_fails(tmp_path):
    a = _run(tmp_path, "a", [[1, 1, 1, 1]] * 40)
    b = _run(tmp_path, "b", [[1, 0, 0, 1]] * 40, trunc=[[0, 1, 1, 0]] * 40, tokens=130)
    result = ce.compare(a, b, reps=200)
    assert result["point"]["acc_diff"] == pytest.approx(-0.5)
    assert result["point"]["trunc_diff"] == pytest.approx(0.5)
    assert result["point"]["len_ratio"] == pytest.approx(1.3)
    rule = ce.check1(result, -0.03, 0.02, 1.15)
    assert not rule["pass"] and not any(t["pass"] for t in rule["tests"].values())


def test_compare_refuses_unpaired_runs(tmp_path):
    a = _run(tmp_path, "a", [[1], [0]])
    with pytest.raises(ValueError):
        ce.compare(a, _run(tmp_path, "b", [[1], [0], [1]]), reps=10)
    with pytest.raises(ValueError):
        ce.compare(a, _run(tmp_path, "c", [[1], [0]],
                           summary={"slice_sha256": "other", "problem_ids_sha256": "p"}), reps=10)
    with pytest.raises(ValueError):
        ce.compare(a, _run(tmp_path, "d", [[1, 1], [0, 0]]), reps=10)


# ------------------------------------------------------------------------- order replay
def test_replay_order_discards_one_permutation():
    g = torch.Generator()
    g.manual_seed(42)
    first = torch.randperm(50, generator=g).tolist()
    second = torch.randperm(50, generator=g).tolist()
    assert dm.replay_order(50, 42, skip=0) == first
    assert dm.replay_order(50, 42) == second
    assert dm.SKIP_PERMUTATIONS == 1


def test_bundled_wandb_histories_and_configs():
    bundle = json.loads(dm.BUNDLE.read_text())
    assert set(bundle["runs"]) == {"tpw90n1q", "cf9pywf1", "nlmcfdh5", "kx15po3a"}
    steps = {r: len(e["history"]) for r, e in bundle["runs"].items()}
    assert steps == {"tpw90n1q": 100, "cf9pywf1": 100, "nlmcfdh5": 98, "kx15po3a": 98}
    for entry in bundle["runs"].values():
        assert dm.config_check(entry["data_config"]) == []
    # every run saw the same batches: identical per-step mean prompt length
    ref = {r["_step"]: r["prompt_length/mean"] for r in bundle["runs"]["tpw90n1q"]["history"]}
    for entry in bundle["runs"].values():
        for r in entry["history"]:
            assert r["prompt_length/mean"] == ref[r["_step"]]


def test_config_check_reports_differences():
    cfg = dict(dm.WANDB_DATA_SETTINGS, seed=7)
    assert dm.config_check(cfg) == ["seed: 7 != 42"]


# ------------------------------------------------------------------------- fetch_inputs
def test_fetch_pins_are_well_formed(tmp_path):
    from looprl_method.offline import fetch_inputs as fi

    for spec in fi.CHECKPOINTS.values():
        assert len(spec["revision"]) == 40 and len(spec["weights_sha256"]) == 64
    assert {s["run_id"] for s in fi.CHECKPOINTS.values()} == {"tpw90n1q", "cf9pywf1"}
    (tmp_path / "modeling_ouro.py").write_text("def forward(return_loop_hidden_states=False): ...")
    assert fi.has_loop_hidden_states(tmp_path)
    assert not fi.has_loop_hidden_states(tmp_path / "missing")


# ------------------------------------------------------------------------- decide
def _entry(ratio=0.2, lower=0.1, grad=0.5, tv=0.05, final_tv=0.05, final_pos=50.0, eos=0.001,
           bucket_ratio=None):
    b = {"ratio_var_delta_to_var_fb": ratio if bucket_ratio is None else bucket_ratio,
         "grad_ratio_drift_to_static": grad, "mean_tv_rank_heavy": tv, "positions": 100.0}
    return {"overall": {"ratio_var_delta_to_var_fb": ratio, "grad_ratio_drift_to_static": grad,
                        "mean_tv_rank_heavy": tv, "mean_tv_rank": tv * 1.2,
                        "mean_eos_abs_shift": eos, "positions": 1000.0},
            "buckets": {"body": b, "mid_entropy": b,
                        "final": {"mean_tv_rank_heavy": final_tv, "positions": final_pos}},
            "ci95_over_prefixes": {"ratio_var_delta_to_var_fb": [lower, ratio * 1.5]}}


def _summary(**ckpts):
    noise = _entry(ratio=0.001, lower=0.0005, grad=0.01, tv=0.001)
    return {"checkpoints": {"base@bf16": noise, **ckpts}}


def test_decide_rule_a():
    from looprl_method.offline import decide

    assert decide.rule_a(_summary(frozen100=_entry(), grpo100=_entry()))["conclusion"] == \
        "D4 worth training"
    assert decide.rule_a(_summary(frozen100=_entry(ratio=0.01, lower=0.005),
                                  grpo100=_entry()))["conclusion"] == \
        "D4 = frozen teacher re-parameterised"
    # drift on frozen100 only: not reproduced on a second checkpoint
    assert decide.rule_a(_summary(frozen100=_entry(), grpo100=_entry(ratio=0.01, lower=0.0)))[
        "conclusion"].startswith("undecided")
    # overall drift but not in the body / mid-entropy buckets
    a = decide.rule_a(_summary(frozen100=_entry(bucket_ratio=0.01), grpo100=_entry()))
    assert a["checkpoints"]["frozen100"]["verdict"] == "undecided"
    assert decide.rule_a(_summary(grpo100=_entry()))["conclusion"].startswith("not covered")


def test_decide_rule_r_and_recheck():
    from looprl_method.offline import decide

    s = _summary(frozen100=_entry(), grpo100=_entry())
    assert decide.r_condition1(s) == ["frozen100", "grpo100"]
    assert decide.rule_r(s)["conclusion"] == "pending the fp32 recheck"
    close = {"checkpoints": {"frozen100": _entry(tv=0.052), "grpo100": _entry(tv=0.049)}}
    ref = {"checkpoints": {"frozen100": _entry(tv=0.05), "grpo100": _entry(tv=0.05)}}
    assert decide.rule_r(s, close, ref)["conclusion"] == "rank teacher worth one training run"
    far = {"checkpoints": {"frozen100": _entry(tv=0.09), "grpo100": _entry(tv=0.09)}}
    assert decide.rule_r(s, far, ref)["conclusion"] == "abandon the rank teacher"
    small = _summary(frozen100=_entry(tv=0.005), grpo100=_entry())
    assert decide.rule_r(small)["conclusion"] == "abandon the rank teacher"
    tail = _summary(frozen100=_entry(final_tv=0.8), grpo100=_entry(eos=0.1))
    assert decide.rule_r(tail)["conclusion"] == "abandon the rank teacher"


def test_decide_check1_and_options():
    from looprl_method.offline import decide

    ok = {"check1": {"pass": True, "tests": {}}}
    bad = {"check1": {"pass": False, "tests": {}}}
    a = decide.rule_a(_summary(frozen100=_entry(), grpo100=_entry()))
    r = {"conclusion": "abandon the rank teacher"}
    assert decide.options(a, decide.rule_check1(ok), r)[0].startswith("option 2 (D4): viable")
    assert decide.options(a, decide.rule_check1(bad), r)[0] == \
        "option 2 (D4): not done (check 1 failed)"
    assert decide.options(a, None, r)[1] == "option 3 (rank teacher): not done"
