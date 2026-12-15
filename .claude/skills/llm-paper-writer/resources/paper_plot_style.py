"""Unified publication-grade figure styling for LLM conference papers.

Import this module in every plotting script under `paper/figures/scripts/` so all
Motivation, Main-figure subpanels, Experiment, Analysis, and Ablation plots share
identical typography, semantic colors, line weights, marker encodings, and 1:1
column widths.
"""

from __future__ import annotations

import pathlib
from typing import Dict, Tuple
import matplotlib as mpl
import matplotlib.pyplot as plt

# Conference column widths in inches (design at 1:1 scale; avoid \resizebox distortion).
VENUE_WIDTHS: Dict[str, Tuple[float, float]] = {
    "acl": (3.25, 6.75),      # (single_col, double_col)
    "emnlp": (3.25, 6.75),
    "icml": (3.25, 6.75),
    "aaai": (3.30, 6.95),
    "neurips": (2.68, 5.50),  # single-column body (half_width, full_width)
    "iclr": (2.68, 5.50),
    "colm": (2.68, 5.50),
}

# Color-blind-safe semantic palette locked across the entire paper.
PALETTE: Dict[str, str] = {
    "ours": "#1F5AA6",          # Deep academic blue — reserved exclusively for Ours
    "strong_base": "#D95F02",   # Muted warm orange — strongest competing baseline
    "alt_base": "#7570B3",      # Soft slate purple — secondary baseline family
    "accent_teal": "#0F766E",   # Deep teal — auxiliary mechanism / upper bound
    "neutral_dark": "#4D4D4D",  # Reference baseline (e.g., uniform quantization / zero-shot)
    "neutral_grey": "#8C8C8C",  # Random / weak baselines & reference lines
    "light_grid": "#E5E7EB",    # Subtle background grid
}

# Dual encoding (color + linestyle + marker) so every series remains distinguishable in grayscale.
SERIES_STYLES: Dict[str, dict] = {
    "ours": {
        "color": PALETTE["ours"],
        "linestyle": "-",
        "linewidth": 1.6,
        "marker": "o",
        "markersize": 4.5,
        "zorder": 5,
    },
    "strong_base": {
        "color": PALETTE["strong_base"],
        "linestyle": "--",
        "linewidth": 1.25,
        "marker": "s",
        "markersize": 4.0,
        "zorder": 4,
    },
    "alt_base": {
        "color": PALETTE["alt_base"],
        "linestyle": "-.",
        "linewidth": 1.2,
        "marker": "^",
        "markersize": 4.2,
        "zorder": 3,
    },
    "reference": {
        "color": PALETTE["neutral_dark"],
        "linestyle": ":",
        "linewidth": 1.15,
        "marker": "D",
        "markersize": 3.8,
        "zorder": 2,
    },
    "weak_base": {
        "color": PALETTE["neutral_grey"],
        "linestyle": "--",
        "linewidth": 1.0,
        "marker": "v",
        "markersize": 3.6,
        "zorder": 2,
    },
}


def apply_paper_style(serif: bool = True) -> None:
    """Apply unified rcParams for clean vector PDF export (Type 42 TrueType fonts)."""
    font_family = "serif" if serif else "sans-serif"
    mpl.rcParams.update(
        {
            "font.family": font_family,
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "stix" if serif else "dejavusans",
            "font.size": 8.5,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#333333",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["light_grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.85,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def figure_size(
    venue: str = "acl",
    span: str = "single",
    aspect: float = 0.68,
) -> Tuple[float, float]:
    """Return (width_in, height_in) matched 1:1 to the target LaTeX column width."""
    single_w, double_w = VENUE_WIDTHS.get(venue.lower(), VENUE_WIDTHS["acl"])
    width = double_w if span == "double" else single_w
    return (width, round(width * aspect, 3))


def export_tikz_palette(target_tex_path: str | pathlib.Path) -> None:
    """Write a shared LaTeX color definition snippet so TikZ figures match Matplotlib plots."""
    lines = ["% Auto-generated shared color tokens (matches paper_plot_style.py)"]
    for name, hex_code in PALETTE.items():
        tex_name = "c" + "".join(part.capitalize() for part in name.split("_"))
        lines.append(f"\\definecolor{{{tex_name}}}{{HTML}}{{{hex_code.lstrip('#')}}}")
    path = pathlib.Path(target_tex_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_vector_pdf(fig: plt.Figure, out_path: str | pathlib.Path) -> None:
    """Export figure strictly as vector PDF."""
    path = pathlib.Path(out_path)
    if path.suffix.lower() != ".pdf":
        path = path.with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
