"""Offline checks before choosing how the OPD teacher moves (merged paper, M3).

Decision record: ``experiment_method/merged-loop-rl/discussion/m3-redesign/decisions.md``.
Runbook: ``experiment_method/merged-loop-rl/iterations/iter-02/offline_checks.md``.

- ``teacher_stats``: per-position statistics on full-vocabulary log-probs (pure torch, CPU-tested).
- ``teacher_probe``: checks A (loop-1 drift: does the fixed-anchor / live-contrast teacher D4
  carry anything beyond a re-parameterised frozen teacher?) and R (rank teacher: does the
  current model reorder tokens that carry probability mass?) on fixed prefixes.
- ``dev_manifest``: replays the training sampler (seed 42) and writes the unseen-problem slices.
- ``sample``: per-sample-seeded vLLM sampling on a slice: the fixed prefixes (base policy,
  training prompt) and the check-1 decodes (base LoopCD at w = 0.5 and 1.0).
- ``compare_evals``: paired per-problem comparison of two sampling outputs with the check-1 rule.
"""
