#!/usr/bin/env python
"""Cost -> quality chart from results/summary.csv (run aggregate.py first).

Three panels with shared axes: Claude, GPT (with GPT-4o, the 2024 baseline) and other vendors.
In each panel a line is one generation, its points the model sizes at the default effort
(small -> flagship). Dotted branches are effort sweeps. Grey dots are every other model, for
context; the dashed line is a random order.

  python plot.py                 # results/cost_vs_quality.png
  python plot.py --demo          # fake numbers, to check the layout before any run
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from bench import registry  # noqa: E402

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "results" / "summary.csv"

# reference categorical palette, fixed order (validated: adjacent CVD dE >= 11.8 on white;
# contrast below 3:1 for slots 2-4, so every line carries a direct label)
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
EFFORT_SHORT = {"none": "", "minimal": "min", "low": "low", "medium": "med", "high": "high",
                "xhigh": "xhigh", "max": "max"}

# panel -> lines, newest first (newest gets slot 1); a line keeps its color everywhere
PANELS = [
    ("Claude", ["Claude 5.5", "Claude 5", "Claude 4.x"]),
    ("GPT", ["GPT-6.2", "GPT-6", "GPT-5.6", "GPT-4o"]),
    ("Other vendors", []),
]
OTHERS = {"Grok", "DeepSeek"}


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("quality", "cost_per_1k", "se"):
            r[k] = float(r[k] or 0)
        r["rank"] = int(r["rank"] or 0)
    return rows


def demo_rows() -> list[dict]:
    """Plausible fake numbers, only to check the layout."""
    rng = random.Random(3)
    rows = []
    gen_q = {"Claude 4.x": 0.55, "Claude 5": 0.63, "Claude 5.5": 0.7, "GPT-5.6": 0.52, "GPT-6": 0.6,
             "GPT-6.2": 0.69, "GPT-4o": 0.45}
    for m in registry.MODELS:
        base = gen_q.get(m.line, 0.55) + 0.05 * m.rank + rng.uniform(-0.03, 0.03)
        cost = (m.std[0] * 1.2 + m.std[1] * 2.0)
        for e in dict.fromkeys([m.default_effort] + list(m.sweep) + ([m.screen] if m.screen else [])):
            mult = {"low": 0.5, "medium": 1, "high": 2, "xhigh": 3.5, "max": 6}.get(e, 0.4)
            q = base + {"low": -0.04, "high": 0.02, "xhigh": 0.03, "max": 0.035}.get(e, 0)
            rows.append({"key": m.key, "line": m.line, "tier": m.tier, "rank": m.rank, "role": m.role,
                         "effort": e or "none", "quality": min(0.97, q), "se": 0.02,
                         "cost_per_1k": cost * mult})
    rows.append({"key": "random", "line": "baseline", "tier": "random", "rank": 0, "role": "baseline",
                 "effort": "none", "quality": 0.49, "se": 0, "cost_per_1k": 0})
    return rows


def default_point(rows, key):
    m = registry.BY_KEY.get(key)
    want = (m.default_effort if m else None) or "none"
    for r in rows:
        if r["key"] == key and r["effort"] == want:
            return r
    return None


def draw(rows: list[dict], out: Path, title: str) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "font.family": "DejaVu Sans"})
    models = [r for r in rows if r["key"] != "random" and r["cost_per_1k"] > 0]
    rnd = next((r for r in rows if r["key"] == "random"), None)
    if not models:
        raise SystemExit("no results to plot")
    xs = [r["cost_per_1k"] for r in models]
    ys = [r["quality"] for r in models]
    xlim = (10 ** math.floor(math.log10(min(xs)) - 0.1), 10 ** math.ceil(math.log10(max(xs)) + 0.1))
    ylo = min(ys + ([rnd["quality"]] if rnd else [])) - 0.04
    ylim = (max(0, ylo), min(1.0, max(ys) + 0.05))

    # only the panels that have results (a Claude-only run draws one panel)
    panels = [(p, lines) for p, lines in PANELS
              if any(r["line"] in lines or (not lines and r["line"] in OTHERS) for r in models)]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels) + 0.6, 6.2), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]
    for ax, (panel, lines) in zip(axes, panels):
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        # context: everything at its default effort, in grey
        for r in models:
            if r is default_point(rows, r["key"]):
                ax.scatter(r["cost_per_1k"], r["quality"], s=22, color=CONTEXT, zorder=1, linewidths=0)
        if rnd:
            ax.axhline(rnd["quality"], color=TEXT2, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
            ax.text(xlim[0] * 1.15, rnd["quality"] + 0.006, "random order", color=TEXT2, fontsize=9)
        for slot, line in enumerate(lines):
            color = SLOTS[slot]
            keys = sorted({r["key"] for r in models if r["line"] == line},
                          key=lambda k: registry.BY_KEY[k].rank if k in registry.BY_KEY else 0)
            pts = [p for p in (default_point(rows, k) for k in keys) if p]
            if not pts:
                continue
            ax.plot([p["cost_per_1k"] for p in pts], [p["quality"] for p in pts], color=color, linewidth=2,
                    zorder=3, solid_capstyle="round")
            ax.scatter([p["cost_per_1k"] for p in pts], [p["quality"] for p in pts], s=50, color=color,
                       edgecolors="white", linewidths=1.5, zorder=4)
            for p in pts:
                ax.annotate(p["tier"], (p["cost_per_1k"], p["quality"]), xytext=(6, -11),
                            textcoords="offset points", fontsize=8, color=TEXT2)
            end = pts[-1]
            ax.annotate(line, (end["cost_per_1k"], end["quality"]), xytext=(7, 4), textcoords="offset points",
                        fontsize=10, color=TEXT, fontweight="bold")
            # effort sweeps: dotted branch through all efforts of one model
            for k in keys:
                sweep = [r for r in models if r["key"] == k]
                if len(sweep) < 2:
                    continue
                sweep.sort(key=lambda r: r["cost_per_1k"])
                ax.plot([r["cost_per_1k"] for r in sweep], [r["quality"] for r in sweep], color=color,
                        linewidth=1.2, linestyle=(0, (1, 2.5)), zorder=2)
                for i, r in enumerate(sweep):
                    if r is default_point(rows, k):
                        continue
                    ax.scatter(r["cost_per_1k"], r["quality"], s=26, color="white", edgecolors=color,
                               linewidths=1.5, zorder=4)
                    if i in (0, len(sweep) - 1):  # name only the ends of a sweep
                        ax.annotate(EFFORT_SHORT.get(r["effort"], r["effort"]), (r["cost_per_1k"], r["quality"]),
                                    xytext=(0, 6), textcoords="offset points", fontsize=7, color=TEXT2,
                                    ha="center")
        if panel.startswith("Other"):  # single-point vendors, direct-labelled
            for r in models:
                if r["line"] in OTHERS and r is default_point(rows, r["key"]):
                    ax.scatter(r["cost_per_1k"], r["quality"], s=40, color="white", edgecolors=TEXT2,
                               linewidths=1.5, zorder=4)
                    ax.annotate(r["tier"], (r["cost_per_1k"], r["quality"]), xytext=(6, 3),
                                textcoords="offset points", fontsize=8, color=TEXT2)
        ax.set_title(panel, loc="left", fontsize=12, color=TEXT, fontweight="bold")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("cost of 1000 comics at list price (log scale)")
    axes[0].set_ylabel("quality = 1 − loss")
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.925, "Lines: one generation, model sizes at the default effort. Dotted: effort sweep "
             "(hollow points). Grey: all other models.", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.demo:
        draw(demo_rows(), Path(args.out or ROOT / "results" / "demo_cost_vs_quality.png"),
             "XKCD panel ordering: cost vs quality (DEMO DATA)")
    else:
        draw(load(SUMMARY), Path(args.out or ROOT / "results" / "cost_vs_quality.png"),
             "XKCD panel ordering: cost vs quality")


if __name__ == "__main__":
    main()
