#!/usr/bin/env python
"""Summarise all result files into results/summary.csv and print a table.

Scores are full-dataset estimates: comics are weighted by their stratum (subsets/core.json),
so a model run on the 350-comic subset and a screener run on all 1794 comics are on the same
scale. Each (model, effort) counts only the comics of its own sample: all comics for a screening
run, subsets/core.json for the default effort, subsets/frontier.json for the other efforts.
Answers outside that sample (the smoke test, ad-hoc runs) are not a random draw and are left out.

Models outside the Claude plan (role="open") count on the largest prefix of the ranking they
answered: all comics, or the first 600 or 200.

Sweep points (efforts other than the default) are difference estimates: the model's default point
on all comics plus the paired difference (this effort - default effort) on the sweep subset. Both
efforts answer the same comics, so the subset's own luck cancels out; quality_raw keeps the plain
subset estimate. quality = 1 - loss. cost_per_1k is the list-price cost of 1000 comics drawn like the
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
PAIRED = ROOT / "results" / "paired.csv"
REFERENCES = ("deepseek-v4.1-flash-1214", "claude-opus-5", "claude-opus-5.5", "claude-haiku-5.5")
EFFORT_ORDER = ["none", "low", "medium", "high", "xhigh", "max"]
FIELDS = ["key", "line", "tier", "rank", "role", "effort", "mode", "n", "failed", "loss", "se", "quality",
          "quality_raw", "chained_to", "exact", "cost_per_1k", "paid_total", "reasoning_tokens", "coverage"] + [f"loss_{b}" for b in BUCKETS]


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


def ranked_ids() -> list[str]:
    """Every comic in the order of the nested ranking (subsets/core.json ranks all comics)."""
    data = json.loads((ROOT / "subsets" / "core.json").read_text(encoding="utf-8"))
    return [i["comic_id"] for i in sorted(data["items"], key=lambda i: i["rank"])]


def prefix_sample(done: set[str], ranked: list[str], sizes=(600, 200), share: float = 0.98) -> set[str]:
    """The largest prefix of the ranking a model has answered: all comics, or the first 600 or 200.

    Models outside the Claude plan (role="open") run on all comics or on a prefix of the ranking;
    a prefix is a stratified random sample, so the usual weights apply. Answers outside it (the
    smoke test) are left out.
    """
    for k in (len(ranked), *sizes):
        first = set(ranked[:k])
        if len(first & done) >= share * len(first):
            return first
    return done


def sample_for(model, effort, done, core, frontier, ranked) -> set[str] | None:
    if model is not None and model.role == "open":
        return prefix_sample(done, ranked)
    return planned_comics(model, effort, core, frontier)


def planned_comics(model, effort, core, frontier) -> set[str] | None:
    """The sample this (model, effort) belongs to; None = all comics."""
    if model is None or (model.screen and model.screen == effort):
        return None
    return core if effort == model.default_effort else frontier


def summarise() -> list[dict]:
    comics = {c.comic_id: c for c in load_comics()}
    stratum_of, sizes = load_strata()
    core, frontier = subset_ids("core"), subset_ids("frontier")
    ranked = ranked_ids()
    rows, finals = [], {}
    for path in result_files():
        key, effort = parse_name(path)
        model = registry.BY_KEY.get(key)
        fin = final_records(path)
        allowed = sample_for(model, effort, set(fin), core, frontier, ranked)
        recs = [r for cid, r in fin.items() if cid in comics and (allowed is None or cid in allowed)]
        finals[(key, effort or "none")] = {r["comic_id"]: r for r in recs}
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
            "loss": round(loss, 4), "se": round(se, 4), "quality": round(1 - loss, 4),
            "quality_raw": round(1 - loss, 4), "exact": round(exact, 4),
            "cost_per_1k": round(cost * 1000, 3), "paid_total": round(sum(r["cost_paid_total"] for r in recs), 4),
            "reasoning_tokens": round(reasoning), "coverage": round(coverage, 3),
        }
        for b in BUCKETS:  # unweighted, inside a panel-count bucket
            vs = [r["loss"] for r in recs if panel_bucket(r["n"]) == b]
            row[f"loss_{b}"] = round(sum(vs) / len(vs), 4) if vs else ""
        rows.append(row)

    # sweep points: the default point on all comics + the paired difference on the sweep subset.
    # A level that ran on fewer comics than its neighbour towards the default (max on the first 200
    # of the 600) is chained: the neighbour's point + the paired difference to the neighbour on the
    # comics both answered, so it does not inherit the luck of its smaller sample. Its error adds the
    # two variances (conservative: the two differences share comics and are negatively correlated).
    by_key = {(r["key"], r["effort"]): r for r in rows}

    def paired_diff(key, e_new, e_ref):
        ra, rb = finals[(key, e_new)], finals[(key, e_ref)]
        common = sorted(set(ra) & set(rb))
        if len(common) < 10:
            return None
        diffs = [rb[c]["loss"] - ra[c]["loss"] for c in common]
        strata = [stratum_of[c] if stratum_of else "all" for c in common]
        d, se_d, _ = stratified_mean(diffs, strata, sizes if stratum_of else {"all": len(comics)})
        return d, se_d

    for model in registry.MODELS:
        d_eff = model.default_effort or "none"
        base = by_key.get((model.key, d_eff))
        if base is None:
            continue
        ladder = [e for e in EFFORT_ORDER if (model.key, e) in by_key]
        if d_eff not in ladder:
            continue
        i0 = ladder.index(d_eff)
        for e in sorted(ladder, key=lambda e: abs(ladder.index(e) - i0)):
            r = by_key[(model.key, e)]
            if r is base or r["n"] >= base["n"]:
                continue
            i = ladder.index(e)
            nb = by_key[(model.key, ladder[i - 1 if i > i0 else i + 1])]
            if nb is not base and nb["n"] > r["n"] and (res := paired_diff(model.key, e, nb["effort"])):
                d, se_d = res
                r["quality"], r["se"] = round(nb["quality"] + d, 4), round((nb["se"] ** 2 + se_d ** 2) ** 0.5, 4)
                r["chained_to"] = nb["effort"]
            elif res := paired_diff(model.key, e, d_eff):
                d, se_d = res
                r["quality"], r["se"] = round(base["quality"] + d, 4), round(se_d, 4)

    rnd = sum(random_loss(c.n) for c in comics.values()) / len(comics)
    rows.append({"key": "random", "line": "baseline", "tier": "random order", "rank": 0, "role": "baseline",
                 "effort": "none", "mode": "", "n": len(comics), "failed": 0, "loss": round(rnd, 4), "se": 0,
                 "quality": round(1 - rnd, 4), "quality_raw": round(1 - rnd, 4), "exact": "", "cost_per_1k": 0, "paid_total": 0,
                 "reasoning_tokens": 0, "coverage": 1,
                 **{f"loss_{b}": round(sum(random_loss(c.n) for c in comics.values() if panel_bucket(c.n) == b)
                                       / max(1, sum(panel_bucket(c.n) == b for c in comics.values())), 4)
                    for b in BUCKETS}})
    return rows


def paired(rows: list[dict]) -> list[dict]:
    """Quality differences on the comics both runs answered, with a standard error.

    Three kinds of pairs: neighbours in the ranking of the Claude default-effort points, every
    role="open" model against a few reference models, and neighbouring effort levels of one model
    (on the sweep subset). Comics are shared, so the luck of a small sample cancels out.
    """
    stratum_of, sizes = load_strata()
    comics = {c.comic_id for c in load_comics()}
    core, frontier = subset_ids("core"), subset_ids("frontier")
    ranked = ranked_ids()
    finals = {}
    for path in result_files():
        key, effort = parse_name(path)
        model = registry.BY_KEY.get(key)
        fin = final_records(path)
        allowed = sample_for(model, effort, set(fin), core, frontier, ranked)
        finals[(key, effort or "none")] = {cid: r for cid, r in fin.items()
                                           if cid in comics and (allowed is None or cid in allowed)}
    points = [r for r in rows if r["key"] != "random"]
    by_key = {}
    for r in points:
        by_key.setdefault(r["key"], []).append(r)
    defaults = sorted((r for r in points if r["n"] > 50 and (registry.BY_KEY.get(r["key"]) is None or
                       (r["effort"] if r["effort"] != "none" else None) == registry.BY_KEY[r["key"]].default_effort)),
                      key=lambda r: -r["quality"])
    opens = [r for r in defaults if r["role"] == "open"]
    plan = [r for r in defaults if r["role"] != "open"]
    refs = [r for r in defaults if r["key"] in REFERENCES]
    pairs = [(a, b) for a, b in zip(plan, plan[1:])]
    pairs += [(a, b) for a in opens for b in refs if a is not b]
    for key, rs in by_key.items():
        rs = sorted(rs, key=lambda r: EFFORT_ORDER.index(r["effort"]) if r["effort"] in EFFORT_ORDER else 9)
        pairs += [(b, a) for a, b in zip(rs, rs[1:])]  # higher effort first
    out = []
    for a, b in pairs:
        ra, rb = finals[(a["key"], a["effort"])], finals[(b["key"], b["effort"])]
        common = sorted(set(ra) & set(rb))
        if len(common) < 10:
            continue
        diffs = [rb[c]["loss"] - ra[c]["loss"] for c in common]  # = quality(a) - quality(b)
        strata = [stratum_of[c] if stratum_of else "all" for c in common]
        d, se, _ = stratified_mean(diffs, strata, sizes if stratum_of else {"all": len(comics)})
        out.append({"a": f"{a['key']} {a['effort']}", "b": f"{b['key']} {b['effort']}", "n": len(common),
                    "diff": round(d, 4), "se": round(se, 4), "z": round(d / se, 1) if se else ""})
    return out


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
    pairs = paired(rows)
    with PAIRED.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["a", "b", "n", "diff", "se", "z"])
        w.writeheader()
        w.writerows(pairs)
    print("\npaired differences, quality(a) - quality(b) on the same comics:")
    for p in pairs:
        print(f"  {p['a']:30} - {p['b']:30} n={p['n']:5}  {p['diff']:+.3f} ± {p['se']:.3f}  z={p['z']}")
    print(f"wrote {PAIRED}")


if __name__ == "__main__":
    main()
