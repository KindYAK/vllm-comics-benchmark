#!/usr/bin/env python
"""Cost of the whole plan, stage by stage, at the prices and modes in bench/registry.py.

Token counts are assumptions (bench/estimate.py) until results exist; then measured averages
per (model, effort) replace them automatically. Re-run after the smoke test and the screening.

  python budget.py                          # uses subsets/core.json and subsets/frontier.json
  python budget.py --subsets path/to/dir    # e.g. a planning subset from make_subset.py --legacy
  python budget.py --check-prices           # compare registry prices with OpenRouter today
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from bench import registry
from bench.data import load_comics
from bench.estimate import calibrate, comic_cost

ROOT = Path(__file__).resolve().parent
SMOKE = 5
RESERVE = 0.25


def subset(comics, path: Path):
    ids = {it["comic_id"] for it in json.loads(path.read_text(encoding="utf-8"))["items"]}
    return [c for c in comics if c.comic_id in ids]


def smoke_set(comics, k=SMOKE):
    ordered = sorted(comics, key=lambda c: (c.n, c.number))
    step = (len(ordered) - 1) / (k - 1)
    return [ordered[round(i * step)] for i in range(k)]


def check_prices() -> None:
    data = httpx.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]
    by = {m["id"]: m for m in data}
    for m in registry.MODELS:
        live = by.get(m.id)
        if not live:
            print(f"{m.key:24} MISSING on OpenRouter")
            continue
        p = live["pricing"]
        std = (round(float(p["prompt"]) * 1e6, 3), round(float(p["completion"]) * 1e6, 3))
        flag = "" if std == tuple(float(x) for x in m.std) else f"   <- registry says {m.std}"
        print(f"{m.key:24} {std}{flag}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", default="subsets")
    ap.add_argument("--check-prices", action="store_true")
    args = ap.parse_args()
    if args.check_prices:
        check_prices()
        return

    comics = load_comics()
    sdir = ROOT / args.subsets
    core, front = subset(comics, sdir / "core.json"), subset(comics, sdir / "frontier.json")
    smoke = smoke_set(comics)
    measured = calibrate()

    def cost(model, effort, cs, price):
        return sum(comic_cost(model, effort, c, price, measured) for c in cs)

    stages = {"0 smoke": [], "1 screening": [], "2 core": [], "3 effort sweep": []}
    options = []
    for m in registry.MODELS:
        d = m.default_effort
        if m.role != "extra":
            # smoke test is synchronous: batch models pay list price there, flex models flex price
            smoke_price = m.paid if m.mode == "flex" else m.std
            stages["0 smoke"].append((m, d, len(smoke), cost(m, d, smoke, smoke_price)))
        if m.screen:
            stages["1 screening"].append((m, m.screen, len(comics), cost(m, m.screen, comics, m.paid)))
        if m.role == "extra":
            options.append((m, d, len(core), cost(m, d, core, m.paid)))
        elif not (m.screen and m.screen == d):  # a screener at its default effort has its point
            stages["2 core"].append((m, d, len(core), cost(m, d, core, m.paid)))
        for e in m.sweep:
            if e != m.screen and e != d:  # already run on all comics / on core
                stages["3 effort sweep"].append((m, e, len(front), cost(m, e, front, m.paid)))
        for e in m.extra_sweep:
            options.append((m, e, len(front), cost(m, e, front, m.paid)))

    total = 0.0
    for name, rows in stages.items():
        sub = sum(r[3] for r in rows)
        total += sub
        print(f"\n== stage {name}: ${sub:.2f}")
        for m, e, n, c in sorted(rows, key=lambda r: -r[3]):
            print(f"   {m.key:24} {str(e):7} {m.mode:6} {n:5} comics  ${c:7.2f}")
    print("\n== options outside the plan (role:extra, extra_sweep)")
    for m, e, n, c in sorted(options, key=lambda r: -r[3]):
        print(f"   {m.key:24} {str(e):7} {m.mode:6} {n:5} comics  ${c:7.2f}")
    print(f"   all options: ${sum(o[3] for o in options):.2f}")
    print(f"\ntotal ${total:.2f}; with {RESERVE:.0%} reserve ${total * (1 + RESERVE):.2f}"
          f"{'  (measured token counts used for ' + str(len(measured)) + ' runs)' if measured else ''}")


if __name__ == "__main__":
    main()
