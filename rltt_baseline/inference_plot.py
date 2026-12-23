"""Figure and table of the inference sweep (CPU only; reads <out>/<dataset>/results.json).

    python -m rltt_baseline.inference_plot --out outputs/logdiff_1p4b

Writes ``<out>/figure.pdf`` / ``.png`` (left: accuracy against w for LogDiff and the
entropy-matched temperature control; right: their paired differences with 95% intervals) and
``<out>/table.csv`` (every condition per dataset, with length, truncation and policy diagnostics).
Only measured conditions are drawn.
"""
import argparse
import csv
import json
from pathlib import Path

from rltt_baseline.entropy_control import MODES
from rltt_baseline.inference_sweep import paired, selected

LOGDIFF, MATCHED, INK, MUTED, GRID = "#1F5AA6", "#D95F02", "#191919", "#666666", "#e7e7e7"


def load(root, which):
    """Per dataset the finished conditions, restricted to those finished in every dataset."""
    groups = {}
    for d in selected(which):
        path = root / d / "results.json"
        if not path.exists():
            raise SystemExit(f"{path} is missing; run inference_sweep (or its --report) first")
        groups[d] = json.loads(path.read_text())["groups"]
    common = set.intersection(*({s["mode"] for s in g} for g in groups.values()))
    return {d: [s for s in g if s["mode"] in common] for d, g in groups.items()}


def accuracy(groups):
    """Mean over questions, in percent, for each measured (w, matched)."""
    scores = {}
    for group in groups.values():
        for s in group:
            scores.setdefault((s["w"], s["match"]), []).extend(s["per_question"])
    return {key: 100 * sum(v) / len(v) for key, v in scores.items()}


def write_table(groups, path):
    rows = []
    for d, group in groups.items():
        for s in group:
            rows.append(dict(
                dataset=d, mode=s["mode"], w=s["w"], matched=s["match"],
                accuracy=100 * s["avg@16"], truncation=100 * s["truncation_rate"],
                mean_tokens=s["mean_response_tokens"], extra_positions=s["extra_positions"],
                duplicate_responses=s["duplicate_responses"], **s["diagnostics"],
                **{f"entropy_error_{k}": v for k, v in s.get("entropy_error", {}).items()}))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def draw(groups, stem):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = accuracy(groups)
    contrasts = paired(list(groups.values()))
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c2c2c2", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.75, 2.6), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.5, 1]})
    ring = dict(markeredgecolor="white", markeredgewidth=1.2)
    line = sorted((w, y) for (w, match), y in scores.items() if not match)
    left.plot(*zip(*line), "-o", color=LOGDIFF, lw=2, ms=7, zorder=3,
              label="Loop 4 vs. loop 1 extrapolation", **ring)
    dots = sorted((w, y) for (w, match), y in scores.items() if match)
    if dots:
        left.plot(*zip(*dots), "s", color=MATCHED, ms=7, zorder=4,
                  label="Entropy-matched temperature", **ring)
    base = scores[0., False]
    left.axhline(base, color=MUTED, lw=1, ls=(0, (6, 4)), zorder=1)
    left.annotate(f"loop 4 (w = 0): {base:.1f}", (1, base), xycoords=("axes fraction", "data"),
                  xytext=(-2, 3), textcoords="offset points", ha="right", color=MUTED, fontsize=7)
    left.set(xlabel="Extrapolation strength w", ylabel="Avg@16 accuracy (%)",
             xticks=[w for w, _ in line])
    left.set_xticklabels([f"{w:g}" for w, _ in line], fontsize=7)
    left.margins(y=.18)
    left.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2)

    pairs = [(w, contrasts[f"paired_w{w}"]) for w in (-.25, .25, .5, 1.)
             if f"paired_w{w}" in contrasts]
    for x, (_, c) in enumerate(pairs):
        lo, hi = c["ci95_pp"]
        right.plot([x, x], [lo, hi], color=LOGDIFF, lw=2, solid_capstyle="round")
        right.plot(x, c["delta_pp"], "o", color=LOGDIFF, ms=7, **ring)
    right.axhline(0, color=MUTED, lw=1, zorder=1)
    right.set(xticks=range(len(pairs)), xticklabels=[f"{w:g}" for w, _ in pairs],
              xlim=(-.6, max(len(pairs), 1) - .4), xlabel="Extrapolation strength w",
              ylabel="Extrapolation − matched (points)")
    for ax in (left, right):
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    for suffix in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=["all", "aime", "hmmt"], default="all")
    parser.add_argument("--out", type=Path, default=Path("outputs/logdiff_1p4b"))
    args = parser.parse_args(argv)
    groups = load(args.out, args.suite)
    measured = len(next(iter(groups.values())))
    if (0., False) not in accuracy(groups):
        raise SystemExit("The w = 0 baseline has not finished in every dataset")
    write_table(groups, args.out / "table.csv")
    draw(groups, args.out / "figure")
    print(f"{measured}/{len(MODES)} conditions, {len(groups)} datasets: "
          f"{args.out}/figure.pdf, figure.png, table.csv")


if __name__ == "__main__":
    main()
