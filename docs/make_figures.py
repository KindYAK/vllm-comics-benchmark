#!/usr/bin/env python
"""Figures for the README, in light and dark versions: docs/img/*.png.

  python docs/make_figures.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.data import load_comics  # noqa: E402
from bench.metrics import combined_normalized_loss  # noqa: E402
from bench.results import BUCKETS, panel_bucket, random_loss  # noqa: E402

OUT = ROOT / "docs" / "img"

# reference palette (dataviz skill): slots 1-2 per mode, text inks, surfaces
THEMES = {
    "light": {"bg": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#e6e6e6",
              "s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "muted": "#9c9c9c"},
    "dark": {"bg": "#0d1117", "text": "#efefef", "text2": "#9c9c9c", "grid": "#30363d",
             "s1": "#338ced", "s2": "#e76624", "s3": "#00a888", "muted": "#6e7681"},
}
HERO_COMIC = "571-CantSleep.jpg"
HERO_SHUFFLE = [2, 0, 3, 1]  # illustrative; the benchmark's own shuffle of this comic moves only two panels


def style(t):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": t["text"],
                         "axes.edgecolor": t["grid"], "axes.labelcolor": t["text2"],
                         "xtick.color": t["text2"], "ytick.color": t["text2"],
                         "axes.facecolor": t["bg"], "figure.facecolor": t["bg"]})


def hero(t, mode):
    comic = next(c for c in load_comics() if c.comic_id == HERO_COMIC)
    shown = HERO_SHUFFLE
    answer = [shown.index(k) + 1 for k in range(comic.n)]
    ims = [Image.open(p).convert("RGB") for p in comic.panels]
    fig = plt.figure(figsize=(12, 7.0))
    w, h, gap, left = 0.205, 0.30, 0.025, 0.06

    def row(y, order, labels, title):
        fig.text(left, y + h + 0.035, title, fontsize=14, fontweight="bold", color=t["text"])
        for i, k in enumerate(order):
            ax = fig.add_axes((left + i * (w + gap), y, w, h))
            ax.imshow(ims[k])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(t["grid"])
            ax.set_xlabel(labels[i], fontsize=12, color=t["text2"], labelpad=6)

    row(0.575, shown, [f"Panel {i + 1}" for i in range(comic.n)], "What the model sees: shuffled panels")
    fig.text(left, 0.475, "The model has to answer:", fontsize=12, color=t["text2"])
    fig.text(left + 0.19, 0.475, "The correct order of the panels is: " + ", ".join(map(str, answer)),
             fontsize=12, color=t["s1"], fontweight="bold", family="DejaVu Sans Mono")
    row(0.085, list(range(comic.n)), [f"Panel {a}" for a in answer], "The original strip")
    fig.text(left, 0.02, "xkcd #571 “Can't Sleep” by Randall Munroe, CC BY-NC 2.5 · illustrative shuffle; "
             "in the benchmark every comic has its own fixed random one", fontsize=9, color=t["text2"])
    fig.savefig(OUT / f"task-{mode}.png", dpi=110, facecolor=t["bg"])
    plt.close(fig)


def legacy_bug(t, mode):
    comics = load_comics()
    sizes = {c.comic_id: c.n for c in comics}
    series = {}
    for key, f in (("GPT-4o (2024)", "legacy/results-xkcd-gpt-4o.json"),
                   ("GPT-4o-mini (2024)", "legacy/results-xkcd-gpt-4o-mini.json")):
        by = {b: [] for b in BUCKETS}
        for r in json.loads((ROOT / f).read_text(encoding="utf-8")):
            cid = r["panels_path"].split("/")[-1]
            by[panel_bucket(sizes[cid])].append(combined_normalized_loss(r["correct_order"], r["predicted_order"]))
        series[key] = [sum(v) / len(v) for v in by.values()]
    rnd = [sum(random_loss(c.n) for c in comics if panel_bucket(c.n) == b)
           / sum(panel_bucket(c.n) == b for c in comics) for b in BUCKETS]
    style(t)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = range(len(BUCKETS))
    ax.plot(xs, rnd, color=t["muted"], linestyle=(0, (4, 3)), linewidth=1.5, zorder=2)
    ax.annotate("random order", (1, rnd[1]), xytext=(0, 6), textcoords="offset points",
                color=t["text2"], fontsize=10, ha="center")
    for (name, ys), c in zip(series.items(), (t["s1"], t["s2"])):
        ax.plot(xs, ys, color=c, linewidth=2, zorder=3)
        ax.scatter(xs, ys, s=46, color=c, edgecolors=t["bg"], linewidths=1.5, zorder=4)
        ax.annotate(name, (len(BUCKETS) - 1, ys[-1]), xytext=(8, -4), textcoords="offset points",
                    color=t["text"], fontsize=10)
    mini = series["GPT-4o-mini (2024)"][0]
    ax.annotate("every 2-panel comic was shown reversed;\n"
                "4o-mini answered “as shown” for 87% of them",
                (0, mini), xytext=(0.35, mini - 0.02), fontsize=10, color=t["text2"], va="top")
    ax.set_xticks(list(xs), [f"{b}" for b in BUCKETS])
    ax.set_xlabel("panels in the comic")
    ax.set_ylabel("loss (lower is better)")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.3, len(BUCKETS) + 0.9)
    ax.grid(True, axis="y", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("The 2024 run measured position bias, not understanding", loc="left", fontsize=13,
                 fontweight="bold", color=t["text"], pad=12)
    fig.tight_layout()
    fig.savefig(OUT / f"legacy-bug-{mode}.png", dpi=130, facecolor=t["bg"])
    plt.close(fig)


def dataset(t, mode):
    comics = load_comics()
    cnt = Counter(panel_bucket(c.n) for c in comics)
    style(t)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = range(len(BUCKETS))
    vals = [cnt[b] for b in BUCKETS]
    ax.bar(xs, vals, width=0.62, color=t["s1"], zorder=3)
    for x, v in zip(xs, vals):
        ax.annotate(f"{v}", (x, v), xytext=(0, 4), textcoords="offset points", ha="center",
                    color=t["text"], fontsize=10)
    ax.set_xticks(list(xs), BUCKETS)
    ax.set_xlabel("panels in the comic")
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{len(comics)} comics, {sum(c.n for c in comics)} panels", loc="left", fontsize=13,
                 fontweight="bold", color=t["text"], pad=10)
    fig.tight_layout()
    fig.savefig(OUT / f"dataset-{mode}.png", dpi=130, facecolor=t["bg"])
    plt.close(fig)


SUMMARY = ROOT / "results" / "summary.csv"
GENERATIONS = [("Claude 5.5", "s1"), ("Claude 5", "s2"), ("Claude 4.x", "s3")]  # newest first = slot 1
# label offsets (points) for the default-effort points, placed by hand so none collide
LABEL = {"Haiku 5.5": (8, -4, "left"), "Sonnet 5.5": (-8, 4, "right"), "Opus 5.5": (-8, 8, "right"),
         "Fable 5.2": (8, -3, "left"), "Sonnet 5": (8, -8, "left"), "Opus 5": (0, 9, "center"),
         "Haiku 4.5": (8, -3, "left"), "Sonnet 4.6": (6, -13, "left"), "Opus 4.8": (8, -3, "left")}
SWEEP = ["claude-haiku-5.5", "claude-sonnet-5.5", "claude-opus-5.5", "claude-fable-5.2"]
EFFORTS = ["low", "medium", "high", "xhigh", "max"]


def read_summary():
    with SUMMARY.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("quality", "se", "cost_per_1k"):
            r[k] = float(r[k] or 0)
        for k in ("n", "failed", "rank"):
            r[k] = int(r[k] or 0)
    return rows


def default_rows(rows):
    from bench import registry
    out = []
    for r in rows:
        m = registry.BY_KEY.get(r["key"])
        if m and m.role in registry.PLAN_ROLES and (m.default_effort or "none") == r["effort"]:
            out.append(r)
    return out


def axes_style(ax, t):
    ax.grid(True, which="major", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def results_lines(t, mode, rows):
    from matplotlib.ticker import FuncFormatter
    style(t)
    fig, ax = plt.subplots(figsize=(10, 6.4))
    pts = default_rows(rows)
    rnd = next(r for r in rows if r["key"] == "random")
    for line, slot in GENERATIONS:
        ps = sorted((r for r in pts if r["line"] == line), key=lambda r: r["rank"])
        xs, ys = [r["cost_per_1k"] for r in ps], [r["quality"] for r in ps]
        ax.plot(xs, ys, color=t[slot], linewidth=2, zorder=3, label=line, solid_capstyle="round")
        ax.errorbar(xs, ys, yerr=[2 * r["se"] for r in ps], fmt="none", ecolor=t[slot], elinewidth=1.2,
                    capsize=0, zorder=3)
        ax.scatter(xs, ys, s=60, color=t[slot], edgecolors=t["bg"], linewidths=2, zorder=4)
        for r in ps:
            dx, dy, ha = LABEL.get(r["tier"], (8, 0, "left"))
            ax.annotate(r["tier"], (r["cost_per_1k"], r["quality"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=10, color=t["text"])
    ax.axhline(rnd["quality"], color=t["muted"], linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    ax.annotate("random order", (0.32, rnd["quality"]), xytext=(0, 5), textcoords="offset points",
                fontsize=10, color=t["text2"])
    ax.set_xscale("log")
    ax.set_xlim(0.3, 45)
    ax.set_ylim(0.45, 0.9)
    from matplotlib.ticker import LogLocator, NullFormatter
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("cost of 1000 comics at list price (log scale)")
    ax.set_ylabel("quality = 1 − loss")
    axes_style(ax, t)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=t["text"])
    for h in leg.legend_handles:
        h.set_linewidth(3)
    ax.set_title("Every Claude model on all 1794 comics, reasoning effort medium", loc="left", fontsize=13,
                 fontweight="bold", color=t["text"], pad=12)
    fig.text(0.01, 0.01, "Bars: ±2 standard errors. Fable 5.2 belongs to the 5.5 generation. Haiku 4.5 has no effort"
             " setting and runs without thinking.",
             fontsize=9, color=t["text2"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / f"results-lines-{mode}.png", dpi=130, facecolor=t["bg"])
    plt.close(fig)


WEST = {"Gemma", "Mistral", "Nemotron", "Llama"}  # open-weight models from outside China
GROUPS = [("Claude", "s1"), ("Chinese labs", "s2"), ("other open-weight", "s3")]
# label offsets (points) on the all-models chart, placed by hand; default: right of the point
OPEN_LABEL = {
    "GLM-5.3 Flash": (0, -11, "center"), "Qwen4 35B-A3B": (-7, 5, "right"), "Mistral 5 Flash": (-4, 11, "center"),
    "Gemma 4 31B": (9, 0, "left"), "Haiku 5.5": (9, 0, "left"), "Gemma 4 31B thinking": (0, 11, "center"),
    "Seed 2.0 Mini": (-9, 0, "right"), "GLM-5.4": (-9, 0, "right"), "MiniMax M3.1 Flash": (9, -3, "left"),
    "Nemotron 3.5 Super VL": (9, 0, "left"), "DeepSeek V4.1 Flash": (-9, 5, "right"), "Step-5": (-8, 4, "right"),
    "Qwen3.8 27B": (-9, 1, "right"), "MiMo V2.6 Pro": (0, -11, "center"), "Kimi K3.1 Pro": (9, 7, "left"),
    "Qwen4 Max": (0, 12, "center"), "Sonnet 5.5": (9, -3, "left"), "Sonnet 5": (9, 0, "left"),
    "Sonnet 4.6": (4, -12, "center"), "Hunyuan HY4": (-9, 4, "right"), "Opus 5.5": (-9, -4, "right"),
    "Opus 5": (8, -9, "left"), "MiniMax M4": (6, 12, "left"), "Opus 4.8": (9, 5, "left"),
    "Mistral Large 4": (9, -5, "left"), "Seed 2.1 Turbo": (9, 0, "left"),
}


def one_point_rows(rows):
    """One row per model, at its default effort: the Claude plan and the role="open" models."""
    from bench import registry
    out = []
    for r in rows:
        m = registry.BY_KEY.get(r["key"])
        if m and m.role in (*registry.PLAN_ROLES, "open") and (m.default_effort or "none") == r["effort"]:
            group = "Claude" if m.role != "open" else "other open-weight" if m.line in WEST else "Chinese labs"
            out.append({**r, "group": group})
    return out


def pareto(ps):
    """Points no other point beats on both cost and quality, cheapest first."""
    front = []
    for r in sorted(ps, key=lambda r: (r["cost_per_1k"], -r["quality"])):
        if not front or r["quality"] > front[-1]["quality"]:
            front.append(r)
    return front


def results_open(t, mode, rows):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    style(t)
    fig, ax = plt.subplots(figsize=(11, 7.6))
    pts = one_point_rows(rows)
    # 200 comics are too few to claim a place on the line (see README), so it uses the others
    front = pareto([r for r in pts if r["n"] >= 500])
    ax.plot([r["cost_per_1k"] for r in front], [r["quality"] for r in front], color=t["muted"], linewidth=7,
            alpha=0.35, zorder=1, solid_capstyle="round", solid_joinstyle="round", label="best value for money")
    for group, slot in GROUPS:
        ps = [r for r in pts if r["group"] == group]
        ax.errorbar([r["cost_per_1k"] for r in ps], [r["quality"] for r in ps], yerr=[2 * r["se"] for r in ps],
                    fmt="none", ecolor=t[slot], elinewidth=1.1, alpha=0.45, capsize=0, zorder=2)
        for r in ps:
            full = r["n"] > 1000
            ax.scatter(r["cost_per_1k"], r["quality"], s=58, zorder=4, linewidths=2,
                       color=t[slot] if full else t["bg"], edgecolors=t["bg"] if full else t[slot])
            dx, dy, ha = OPEN_LABEL.get(r["tier"], (8, 0, "left"))
            ax.annotate(r["tier"], (r["cost_per_1k"], r["quality"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=9, color=t["text"], zorder=5,
                        fontweight="bold" if r in front else "normal")
        ax.scatter([], [], s=58, color=t[slot], label=group)
    rnd = next(r for r in rows if r["key"] == "random")
    ax.set_xscale("log")
    ax.set_xlim(0.17, 62)
    ax.set_ylim(0.55, 0.89)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("cost of 1000 comics at list price, retries included (log scale)")
    ax.set_ylabel("quality = 1 − loss")
    axes_style(ax, t)
    ax.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=t["text"])
    ax.set_title(f"{len({r['key'].removesuffix('-thinking') for r in pts})} models: quality against cost", loc="left", fontsize=13, fontweight="bold",
                 color=t["text"], pad=12)
    fig.text(0.01, 0.01, "Filled: all 1794 comics; hollow: estimated from 600 or 200. Bars: ±2 standard errors. Bold and the grey"
             " line: no model run on 600+ comics\nis both cheaper and better."
             f" A random order scores {rnd['quality']:.2f}.", fontsize=9, color=t["text2"])
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(OUT / f"results-open-{mode}.png", dpi=130, facecolor=t["bg"])
    plt.close(fig)


def money(v):
    return f"${v:.2f}" if v < 1 else f"${v:.1f}" if v < 10 else f"${v:.0f}"


def tick_label(r):
    label = f"{r['effort']}\n{money(r['cost_per_1k'])}"
    if r["effort"] == "max" and r["failed"]:  # at max, failures are answers cut off at the 64k ceiling
        label += f"\n{r['failed'] / r['n']:.0%} cut at 64k"
    return label


def results_sweep(t, mode, rows):
    style(t)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.8))
    panels = []
    for key in SWEEP:
        rs = {r["effort"]: r for r in rows if r["key"] == key}
        panels.append([rs[e] for e in EFFORTS if e in rs])
    # one quality span for every panel, wide enough for all ±2 SE bars, so slopes compare
    span = max(max(r["quality"] + 2 * r["se"] for r in ps) - min(r["quality"] - 2 * r["se"] for r in ps)
               for ps in panels) + 0.01
    for ax, ps in zip(axes, panels):
        xs = list(range(len(ps)))
        ys = [r["quality"] for r in ps]
        ax.plot(xs, ys, color=t["s1"], linewidth=2, zorder=3)
        ax.errorbar(xs, ys, yerr=[2 * r["se"] for r in ps], fmt="none", ecolor=t["s1"], elinewidth=1.2,
                    capsize=3, zorder=3)
        for x, r in zip(xs, ps):
            filled = r["n"] > 1000  # answered on all comics, not estimated from the sweep subset
            ax.scatter(x, r["quality"], s=55, zorder=4, linewidths=2,
                       color=t["s1"] if filled else t["bg"], edgecolors=t["s1"])
        lo = min(r["quality"] - 2 * r["se"] for r in ps)
        hi = max(r["quality"] + 2 * r["se"] for r in ps)
        mid = (lo + hi) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)
        ax.set_xlim(-0.4, len(ps) - 0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([tick_label(r) for r in ps], fontsize=9, va="top")
        axes_style(ax, t)
        ax.grid(False, axis="x")
        ax.set_title(ps[0]["tier"], loc="left", fontsize=12, fontweight="bold", color=t["text"])
    axes[0].set_ylabel("quality = 1 − loss")
    fig.supxlabel(f"reasoning effort, with the cost of 1000 comics at list price · every panel spans {span:.2f}"
                  " in quality · bars: ±2 standard errors (for hollow points, of the difference to medium)",
                  fontsize=9.5, color=t["text2"])
    fig.suptitle("Reasoning effort, low to max (filled: all 1794 comics; hollow: estimated from the"
                 " 600-comic sweep subset; max from its first 200, Haiku all 600)", x=0.01, ha="left", fontsize=13, fontweight="bold", color=t["text"])
    fig.tight_layout()
    fig.savefig(OUT / f"results-sweep-{mode}.png", dpi=130, facecolor=t["bg"])
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_summary() if SUMMARY.exists() else None
    for mode, t in THEMES.items():
        style(t)
        hero(t, mode)
        legacy_bug(t, mode)
        dataset(t, mode)
        if rows:
            results_lines(t, mode, rows)
            results_sweep(t, mode, rows)
            results_open(t, mode, rows)
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")


if __name__ == "__main__":
    main()
