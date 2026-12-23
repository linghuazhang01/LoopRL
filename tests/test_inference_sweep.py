"""Inference-only LogDiff / entropy-matched sweep: everything that runs without a GPU."""
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rltt_baseline import inference_sweep as sweep
from rltt_baseline.entropy_control import (
    ENTROPY_TOL,
    ERROR_EDGES,
    MODES,
    extrapolate,
    histogram_quantile,
    match_entropy,
    shard,
)
from rltt_baseline.inference_policy import Policy, PrefixCheck, entropy, summarize_check
from rltt_baseline.inference_pool import InferencePool

WS = [w for _, w, match in MODES if match]


def logits(n=64, vocab=512, seed=42):
    g = torch.Generator().manual_seed(seed)
    z4 = torch.randn(n, vocab, generator=g) * torch.linspace(.5, 6, n)[:, None]
    return z4, .7 * z4 + torch.randn(n, vocab, generator=g)


def test_each_dataset_finishes_before_the_next():
    jobs = list(sweep.schedule("all"))
    assert [j["dataset"] for j in jobs[::12]] == ["aime24", "aime25", "hmmt_feb25", "hmmt_nov25"]
    assert [j["mode"] for j in jobs[:12]] == [m[0] for m in MODES] and len(jobs) == 48
    ran = [j["mode"] for b in "123" for j in sweep.schedule("aime", b) if j["dataset"] == "aime24"]
    assert set(ran) == {m[0] for m in MODES} and ran.count("base_w0") == 3
    assert [j["w"] for j in sweep.schedule("aime", "1")][:5] == [0., .25, .5, .25, .5]


def test_shards_cover_every_sample_once():
    items = [item for r in range(8) for item in shard(r)]
    assert items == [(q, k) for q in range(30) for k in range(16)]


@pytest.mark.parametrize("w", WS)
def test_matched_temperature_has_the_entropy_of_logdiff(w):
    z4, z1 = logits()
    p = torch.log_softmax(z4, -1)
    q = extrapolate(p, torch.log_softmax(z1, -1), w)
    u, alpha, _ = match_entropy(p, q)
    assert (entropy(u) - entropy(q)).abs().max() < 2 * ENTROPY_TOL
    torch.testing.assert_close(u, torch.log_softmax(alpha[:, None] * p, -1))
    assert (u.argmax(-1) == p.argmax(-1)).all()


def test_policy_returns_the_condition_and_accumulates():
    z4, z1 = logits()
    p, b = torch.log_softmax(z4, -1), torch.log_softmax(z1, -1)
    torch.testing.assert_close(Policy(0., False, "torch")(z4, z1), p)
    torch.testing.assert_close(Policy(.5, False, "torch")(z4, z1),
                               torch.log_softmax(1.5 * p - .5 * b, -1))
    policy = Policy(.5, True, "torch")
    policy(z4[:40], z1[:40])
    policy(z4[40:], z1[40:])
    out = policy.export()
    _, alpha, err = match_entropy(p, extrapolate(p, b, .5))
    assert out["positions"] == 64 == sum(out["error_hist"])
    assert out["sums"]["sharpened"] == (alpha > 1).sum()
    assert out["max_error"] == pytest.approx(err.max().item(), abs=1e-6)
    p99 = histogram_quantile(out["error_hist"], .99)
    assert p99 >= np.quantile(err.numpy(), .98) and p99 <= 2 * ENTROPY_TOL


def test_histogram_quantile_is_an_upper_bound():
    x = np.exp(np.random.default_rng(42).uniform(np.log(1e-7), 0, 5000))
    hist = np.bincount(np.searchsorted(ERROR_EDGES, x), minlength=len(ERROR_EDGES) + 1)
    for q in (.5, .9, .99):
        exact = np.quantile(x, q, method="inverted_cdf")
        assert exact <= histogram_quantile(hist.tolist(), q) <= 1.13 * exact


def test_prefix_check_flags_a_broken_solver(monkeypatch):
    z4, z1 = logits()
    good = PrefixCheck(WS, "torch")
    good(z4[:30], z1[:30])
    good(z4[30:], z1[30:])
    stats = summarize_check([good.export()])
    assert all(s["prefixes"] == 64 and s["solver_failures"] == 0 for s in stats.values())
    bad = PrefixCheck(WS, "triton")
    monkeypatch.setattr("rltt_baseline.inference_policy.gpu_match",
                        lambda p, q: (p, torch.ones(len(p)), torch.zeros(len(p))))
    bad(z4, z1)
    assert summarize_check([bad.export()])["1.0"]["solver_failures"] > .5


ACCURACY = {("base_w0"): .4, "logdiff_wp0.25": .5, "logdiff_wp0.50": .6}


class FakePool:
    """Writes shards like EvaluationWorker, without a model."""
    extra, broken, log = 0, False, []

    def __init__(self, devices, factory, options):
        self.root = Path(options["out"])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def run(self, job):
        self.log.append((job["dataset"], job["mode"]))
        if job["mode"] == "prefix_check":
            check = PrefixCheck(WS, "triton" if self.broken else "torch")
            check(*logits())
            return [check.export()] * 8
        folder = self.root / job["dataset"] / job["mode"]
        for rank in range(8):
            if sweep.part(folder, rank, job):
                continue
            rng = random.Random(f"{folder.name}{rank}")
            rows = [dict(question=i, sample=k, tokens=10, finish="stop", text=f"{i}-{k}",
                         correct=int(rng.random() < ACCURACY.get(job["mode"], .45)))
                    for i, k in shard(rank)]
            path = sweep.rank_file(folder, rank)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            stats = dict(positions=600 + self.extra, sums={"entropy": 300.})
            if job["match"]:
                stats.update(error_hist=[0.] * 80 + [600.] + [0.] * 101, max_error=9e-5)
            sweep.write_json(path.with_suffix(".json"), dict(
                job=job, **stats, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "questions", lambda d: [{"problem": d, "gold": "1"}] * 30)
    monkeypatch.setattr(FakePool, "log", [])

    def go(batch="all", suite="all"):
        args = SimpleNamespace(out=tmp_path, model=Path("model"), solver="triton", memory=.9,
                               seqs=0, suite=suite, batch=batch)
        sweep.run(args, list(range(8)), FakePool)
        return tmp_path
    return go


def test_batches_accumulate_and_the_solver_is_checked_once(launch):
    root = launch("1")
    assert FakePool.log[:4] == [("aime24", "base_w0"), ("aime24", "logdiff_wp0.25"),
                                ("aime24", "logdiff_wp0.50"), ("aime24", "prefix_check")]
    first = json.loads((root / "paired_all.json").read_text())
    assert set(first) == {"positive_vs_base", "positive_vs_matched", "matched_vs_base",
                          "paired_w0.25", "paired_w0.5"}
    launch("2")
    launch("3")
    assert sum(mode == "prefix_check" for _, mode in FakePool.log) == 1
    final = json.loads((root / "paired_all.json").read_text())
    assert set(final) == set(sweep.CONTRASTS)
    assert {k: final[k] for k in first} == first
    assert len(json.loads((root / "hmmt_nov25/results.json").read_text())["groups"]) == 12
    before = (root / "paired_all.json").read_bytes()
    sweep.report(root, "all")
    assert (root / "paired_all.json").read_bytes() == before


def test_contrasts_are_question_means(launch):
    root = launch()
    groups = [json.loads((root / d / "results.json").read_text())["groups"]
              for d in sweep.DATASETS]
    acc = {(s["w"], s["match"]): np.mean([g[i]["per_question"] for g in groups])
           for i, s in enumerate(groups[0])}
    c = json.loads((root / "paired_all.json").read_text())
    expected = {
        "positive_vs_base": (acc[.25, False] + acc[.5, False]) / 2 - acc[0., False],
        "positive_vs_matched": (acc[.25, False] + acc[.5, False]
                                - acc[.25, True] - acc[.5, True]) / 2,
        "matched_vs_base": (acc[.25, True] + acc[.5, True]) / 2 - acc[0., False],
        "direction": acc[.25, False] - acc[.25, True] - acc[-.25, False] + acc[-.25, True]}
    for key, value in expected.items():
        assert c[key]["delta_pp"] == pytest.approx(100 * value)
        assert c[key]["ci95_pp"][0] <= c[key]["delta_pp"] <= c[key]["ci95_pp"][1]


def test_discarded_prefill_positions_are_recorded_and_missing_ones_rejected(launch, monkeypatch):
    monkeypatch.setattr(FakePool, "extra", 1)
    root = launch("1", "aime")
    summary = json.loads((root / "aime24/entmatch_wp0.50/summary.json").read_text())
    assert (summary["tokens"], summary["extra_positions"]) == (4800, 8)
    assert summary["entropy_error"]["max"] == 9e-5 and summary["duplicate_responses"] == 0
    monkeypatch.setattr(FakePool, "extra", -1)
    with pytest.raises(ValueError, match="4792 positions for 4800 tokens"):
        launch("1", "hmmt")


def test_a_failed_prefix_check_stops_before_matched_sampling(launch, monkeypatch, tmp_path):
    monkeypatch.setattr(FakePool, "broken", True)
    monkeypatch.setattr("rltt_baseline.inference_policy.gpu_match",
                        lambda p, q: (p, torch.ones(len(p)), torch.zeros(len(p))))
    with pytest.raises(RuntimeError, match="Entropy solver missed"):
        launch("1")
    assert not json.loads((tmp_path / "prefix_check.json").read_text())["passed"]
    assert not any(mode.startswith("entmatch") for _, mode in FakePool.log)


def test_figure_and_table(launch):
    pytest.importorskip("matplotlib")
    from rltt_baseline import inference_plot

    root = launch("1")
    inference_plot.main(["--out", str(root)])
    assert (root / "table.csv").read_text().count("\n") == 1 + 4 * 5
    launch()
    inference_plot.main(["--out", str(root)])
    assert (root / "table.csv").read_text().count("\n") == 1 + 4 * 12
    assert (root / "figure.pdf").stat().st_size > 0 and (root / "figure.png").exists()


class Echo:
    def __init__(self, rank, options):
        self.rank = rank

    def __call__(self, job):
        if job.get("fail") == self.rank:
            raise ValueError("boom")
        return self.rank * job["x"]


def test_pool_keeps_rank_order_and_reports_a_failed_worker():
    with InferencePool([0, 1], Echo, {}) as pool:
        assert pool.run({"x": 3}) == [0, 3] and pool.run({"x": 5}) == [0, 5]
        with pytest.raises(RuntimeError, match="(?s)rank 1.*boom"):
            pool.run({"x": 1, "fail": 1})


class FakeLLM:
    """vLLM stand-in: feeds the installed control one position per output token."""
    model = SimpleNamespace(model=SimpleNamespace(loop_cd=None))

    def get_tokenizer(self):
        return None

    def apply_model(self, fn):
        return [fn(self.model)]

    def generate(self, prompts, params, use_tqdm):
        z4, z1 = logits(len(prompts), 64)
        for _ in range(min(params.max_tokens, 3)):
            self.model.inference_control(z4, z1)
        sample = SimpleNamespace(finish_reason="stop", text=r"so \boxed{1}", token_ids=[1, 2, 3])
        return [SimpleNamespace(outputs=[sample]) for _ in prompts]


def test_worker_writes_valid_shards_and_checks_prefixes(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "math_utils", SimpleNamespace(
        format_math_prompt=lambda problem, tok: problem,
        rl_extract_boxed_answer=lambda text: text[-2], rl_check_math_answer=str.__eq__))
    worker = object.__new__(sweep.EvaluationWorker)
    worker.root, worker.solver, worker.dataset, worker.llm = tmp_path, "torch", None, FakeLLM()
    (tmp_path / "aime24").mkdir()
    sweep.write_json(tmp_path / "aime24/questions.json",
                     [dict(problem=f"q{i}", gold="1") for i in range(30)])
    for mode in (MODES[0], MODES[4]):
        job = sweep.mode_job("aime24", mode)
        folder = tmp_path / "aime24" / mode[0]
        folder.mkdir()
        for worker.rank in range(8):
            assert "seconds" in worker(job)
        assert worker(job) == {"skipped": True}
        summary = sweep.aggregate(folder, job)
        assert summary["avg@16"] == 1 and summary["extra_positions"] == 0
        assert summary["duplicate_responses"] == 480 - 30
    rows = worker(dict(dataset="aime24", mode="prefix_check"))
    assert {w: len(v) for w, v in rows.items()} == {w: 9 * len(sweep.CHECK_CUTS) for w in WS}
