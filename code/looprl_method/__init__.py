"""The merged paper's method on looped LMs: GRPO + a loop-contrast teacher term on the last loop.

- ``opd``: the teacher (LoopCD distribution of an anchor copy, or the sharpened last loop), its
  settings (the ``opd`` config section) and the losses / statistics (sampled k1 PPO, full
  vocabulary, KDRL's k2) combined with GRPO;
- ``refresh``: the refreshed anchor's KL-threshold rule, its state and resume, and the hooks of
  verl's trainer;
- ``anchor``: writing the actor's current weights as a model directory (the refreshed anchor).

The verl 0.9.1 integration stays in ``rltt_baseline`` (``verl09_engine``, ``verl09_losses``,
``verl09_workers``, ``verl09_launcher``) and calls into this package; the per-loop model forward
(``rltt_baseline/ouro_rltt``) computes the teacher's log-probs. ``rltt_baseline`` puts ``code/`` on
``sys.path`` when it is imported, and the launcher adds it to ``PYTHONPATH`` for the Ray workers.
"""
