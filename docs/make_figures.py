#!/usr/bin/env python
"""Figures for the README, in light and dark versions: docs/img/*.png.

  python docs/make_figures.py
"""
from __future__ import annotations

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
              "s1": "#257de0", "s2": "#f47230", "muted": "#9c9c9c"},
    "dark": {"bg": "#0d1117", "text": "#efefef", "text2": "#9c9c9c", "grid": "#30363d",
             "s1": "#338ced", "s2": "#e76624", "muted": "#6e7681"},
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        style(t)
        hero(t, mode)
        legacy_bug(t, mode)
        dataset(t, mode)
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")


if __name__ == "__main__":
    main()
