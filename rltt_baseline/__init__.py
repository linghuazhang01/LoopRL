"""RLTT baseline (Williams & Tureci 2026, arXiv 2602.10520) on top of the vendored source.

The RLTT source (``code/vendor/rltt_source`` or ``third_party/RLTT``) stays unmodified.
This package adds what that source lacks or what this project needs: the per-loop Ouro
model (``ouro_rltt/``, ``prepare_model``),
YAML configuration with command-line overrides (``config``, ``launch``), reasoning metrics
(``metrics``) and a worker that logs per-loop actor metrics (``workers``).

The merged paper's own method (the OPD teacher, the refreshed anchor) lives in
``code/looprl_method``; importing this package puts ``code/`` on ``sys.path`` so that the verl
integration here can import it (the launcher also adds it to ``PYTHONPATH`` for Ray workers).
"""

import sys as _sys
from pathlib import Path as _Path

_CODE_DIR = str(_Path(__file__).resolve().parent.parent / "code")
if _Path(_CODE_DIR).is_dir() and _CODE_DIR not in _sys.path:
    _sys.path.append(_CODE_DIR)
