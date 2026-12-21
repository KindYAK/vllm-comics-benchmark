#!/usr/bin/env python
"""Summarise all result files into results/summary.csv and print a table.

Scores are full-dataset estimates: comics are weighted by their stratum (subsets/core.json),
so a model run on the 350-comic subset and a screener run on all 1794 comics are on the same
scale. Each (model, effort) counts only the comics of its own sample: all comics for a screening
run, subsets/core.json for the default effort, subsets/frontier.json for the other efforts.
Answers outside that sample (the smoke test, ad-hoc runs) are not a random draw and are left out. quality = 1 - loss. cost_per_1k is the list-price cost of 1000 comics drawn like the
full dataset (retries included), the x axis of the chart.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from bench import registry
from bench.data import load_comics
from bench.metrics import stratified_mean
from bench.results import BUCKETS, final_records, panel_bucket, parse_name, random_loss, result_files

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "summary.csv"
FIELDS = ["key", "line", "tier", "rank", "role", "effort", "mode", "n", "failed", "loss", "se", "quality",
          "exact", "cost_per_1k", "paid_total", "reasoning_tokens", "coverage"] + [f"loss_{b}" for b in BUCKETS]


def load_strata():
    path = ROOT / "subsets" / "core.json"
    if not path.exists():
        return None, None
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc["stratum_of"], {h: v["N"] for h, v in doc["strata"].items()}


def subset_ids(name: str) -> set[str] | None:
    path = ROOT / "subsets" / f"{name}.json"
    if not path.exists():
        return None
    return {it["comic_id"] for it in json.loads(path.read_text(encoding="utf-8"))["items"]}


def planned_comics(model, effort, core, frontier) -> set[str] | None:
    """The sample this (model, effort) belongs to; None = all comics."""
    if model is None or (model.screen and model.screen == effort):
        return None
    return core if effort == model.default_effort else frontier


def summarise() -> list[dict]:
    comics = {c.comic_id: c for c in load_comics()}
    stratum_of, sizes = load_strata()
    core, frontier = subset_ids("core"), subset_ids("frontier")
    rows = []
    for path in result_files():
        key, effort = parse_name(path)
        model = registry.BY_KEY.get(key)
        allowed = planned_comics(model, effort, core, frontier)
        recs = [r for cid, r in final_records(path).items()
                if cid in comics and (allowed is None or cid in allowed)]
        if not recs:
            continue
        if stratum_of:
            recs = [r for r in recs if r["comic_id"] in stratum_of]
            strata = [stratum_of[r["comic_id"]] for r in recs]
            n_sizes = sizes
        else:  # before the subset exists: plain means
            strata = ["all"] * len(recs)
            n_sizes = {"all": len(comics)}

        def est(values):
            return stratified_mean(values, strata, n_sizes)

        loss, se, coverage = est([r["loss"] for r in recs])
        exact, _, _ = est([float(r["exact"]) for r in recs])
        cost, _, _ = est([r["cost_std_total"] for r in recs])
        reasoning, _, _ = est([float(r.get("reasoning_tokens") or 0) for r in recs])
        row = {
            "key": key, "line": model.line if model else "?", "tier": model.tier if model else key,
            "rank": model.rank if model else 0, "role": model.role if model else "?", "effort": effort or "none",
            "mode": recs[-1]["mode"], "n": len(recs), "failed": sum(r["failed"] for r in recs),
            "loss": round(loss, 4), "se": round(se, 4), "quality": round(1 - loss, 4), "exact": round(exact, 4),
            "cost_per_1k": round(cost * 1000, 3), "paid_total": round(sum(r["cost_paid_total"] for r in recs), 4),
            "reasoning_tokens": round(reasoning), "coverage": round(coverage, 3),
        }
        for b in BUCKETS:  # unweighted, inside a panel-count bucket
            vs = [r["loss"] for r in recs if panel_bucket(r["n"]) == b]
            row[f"loss_{b}"] = round(sum(vs) / len(vs), 4) if vs else ""
        rows.append(row)

    rnd = sum(random_loss(c.n) for c in comics.values()) / len(comics)
    rows.append({"key": "random", "line": "baseline", "tier": "random order", "rank": 0, "role": "baseline",
                 "effort": "none", "mode": "", "n": len(comics), "failed": 0, "loss": round(rnd, 4), "se": 0,
                 "quality": round(1 - rnd, 4), "exact": "", "cost_per_1k": 0, "paid_total": 0,
                 "reasoning_tokens": 0, "coverage": 1,
                 **{f"loss_{b}": round(sum(random_loss(c.n) for c in comics.values() if panel_bucket(c.n) == b)
                                       / max(1, sum(panel_bucket(c.n) == b for c in comics.values())), 4)
                    for b in BUCKETS}})
    return rows


def main() -> None:
    rows = summarise()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    rows.sort(key=lambda r: -r["quality"])
    print(f"{'model':24} {'effort':7} {'n':>5} {'fail':>4} {'quality':>8} {'±se':>6} {'exact':>6} "
          f"{'$/1k':>8} {'paid $':>7}")
    for r in rows:
        print(f"{r['key']:24} {r['effort']:7} {r['n']:5} {r['failed']:4} {r['quality']:8.3f} {r['se']:6.3f} "
              f"{r['exact'] if r['exact'] == '' else round(r['exact'], 3):>6} {r['cost_per_1k']:8.2f} "
              f"{r['paid_total']:7.2f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
