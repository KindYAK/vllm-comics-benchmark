#!/usr/bin/env python
"""Build the difficulty-stratified subsets from the screening runs.

1. Difficulty of a comic = mean loss of the screener models: small, mid and strong models of two
   vendors, run on all comics (bench/registry.py, `screen`). The choice of screeners cannot bias
   the scores (the weights in step 4 correct for any selection); it only decides how much
   precision the subset buys where it matters.
2. Strata = panel-count bucket (2 | 3 | 4 | 5-6 | 7-9 | 10+) x difficulty tercile inside the bucket.
3. Stratum h gets n_h ~ N_h * (base + mean difficulty of h) * bucket factor comics, at least
   --min per stratum: hard strata are sampled up to ~3x more densely than easy ones, because
   comics that every cheap model solves tell little about strong models. The bucket factor
   down-weights 2-panel comics (a coin flip gets them right half the time, and many are cut
   artifacts such as a title plus one panel) and up-weights long ones (graded signal).
4. Every comic carries the weight N_h / n_h, so the weighted mean over the subset still
   estimates the mean over all 1794 comics (stratified estimator; see bench/metrics.py).

Writes subsets/core.json (one point per model) and subsets/frontier.json (a stratified
sub-sample of core, for the reasoning sweep), and subsets/suspicious.json: comics where the
two strongest screeners (or all but one screener) agree on the same wrong order, which often
means the panel cut or its reading order is wrong. Check those by eye.

  python make_subset.py --k 200 --frontier-k 100
  python make_subset.py --legacy          # planning only: 2024 GPT-4o runs as the difficulty proxy
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from bench import registry
from bench.data import load_comics
from bench.metrics import combined_normalized_loss
from bench.results import BUCKETS, final_records, panel_bucket, results_path_for

ROOT = Path(__file__).resolve().parent
TERCILES = ["easy", "mid", "hard"]
BUCKET_FACTOR = {"2": 0.5, "3": 0.8, "4": 1.0, "5-6": 1.2, "7-9": 1.5, "10+": 2.0}


def screener_losses(keys: list[str]) -> tuple[dict[str, list[float]], dict[str, dict[str, tuple]]]:
    losses, orders = defaultdict(list), defaultdict(dict)
    for key in keys:
        m = registry.get(key)
        path = results_path_for(m.key, m.screen or m.default_effort)
        if not path.exists():
            raise SystemExit(f"no screening results for {key}: {path}")
        for cid, r in final_records(path).items():
            losses[cid].append(r["loss"])
            if not r["failed"]:
                orders[cid][key] = tuple(r["predicted"])
    return losses, orders


def legacy_losses() -> dict[str, list[float]]:
    losses = defaultdict(list)
    for f in ("legacy/results-xkcd-gpt-4o.json", "legacy/results-xkcd-gpt-4o-mini.json"):
        for r in json.loads((ROOT / f).read_text(encoding="utf-8")):
            cid = r["panels_path"].split("/")[-1]
            losses[cid].append(combined_normalized_loss(r["correct_order"], r["predicted_order"]))
    return losses


def allocate(sizes: dict[str, int], weights: dict[str, float], k: int, minimum: int) -> dict[str, int]:
    """Comics per stratum: at least `minimum` (or all), the rest in proportion to `weights`."""
    n = {h: min(sizes[h], minimum) for h in sizes}
    k = min(k, sum(sizes.values()))
    while sum(n.values()) < k:
        open_ = [h for h in sizes if n[h] < sizes[h]]
        tot = sum(weights[h] for h in open_) or len(open_)
        room = k - sum(n[h] for h in sizes if h not in open_)
        # one comic at a time to the open stratum furthest below its share
        h = max(open_, key=lambda h: (weights[h] or 1) / tot * room - n[h])
        n[h] += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=200, help="size of the core subset")
    ap.add_argument("--frontier-k", type=int, default=100, help="size of the frontier subset (part of core)")
    ap.add_argument("--base", type=float, default=0.3, help="sampling weight of a stratum is N_h*(base+difficulty)")
    ap.add_argument("--min", type=int, default=4, help="minimum comics per stratum in core")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--screeners", default=",".join(m.key for m in registry.SCREENERS))
    ap.add_argument("--legacy", action="store_true", help="use the 2024 runs as a difficulty proxy (planning)")
    ap.add_argument("--exclude-suspicious", action="store_true")
    ap.add_argument("--out", default="subsets")
    args = ap.parse_args()

    comics = {c.comic_id: c for c in load_comics()}
    if args.legacy:
        losses, orders, screeners = legacy_losses(), {}, ["legacy gpt-4o", "legacy gpt-4o-mini"]
    else:
        screeners = args.screeners.split(",")
        losses, orders = screener_losses(screeners)

    suspicious = []
    strong = sorted(screeners, key=lambda k: -registry.get(k).std[1])[:2] if not args.legacy else []
    for cid, by_model in orders.items():
        truth = tuple(range(comics[cid].n))
        top, cnt = Counter(by_model.values()).most_common(1)[0]
        pair = [by_model.get(k) for k in strong]
        strong_agree = len(strong) == 2 and pair[0] is not None and pair[0] == pair[1] and pair[0] != truth
        if strong_agree or (cnt >= max(2, len(screeners) - 1) and top != truth):
            agreed = pair[0] if strong_agree else top
            suspicious.append({"comic_id": cid, "agreed_order": list(agreed), "votes": cnt,
                               "strong_agree": strong_agree})
    bad = {s["comic_id"] for s in suspicious} if args.exclude_suspicious else set()

    difficulty = {cid: sum(v) / len(v) for cid, v in losses.items() if v and cid in comics and cid not in bad}
    missing = len(comics) - len(difficulty)

    stratum_of, sizes, dsum = {}, Counter(), defaultdict(float)
    by_bucket = defaultdict(list)
    for cid, d in difficulty.items():
        by_bucket[panel_bucket(comics[cid].n)].append(cid)
    for b, cids in by_bucket.items():
        cids.sort(key=lambda c: (difficulty[c], comics[c].number))
        for i, cid in enumerate(cids):
            h = f"{b}|{TERCILES[min(2, i * 3 // len(cids))]}"
            stratum_of[cid] = h
            sizes[h] += 1
            dsum[h] += difficulty[cid]
    mean_d = {h: dsum[h] / sizes[h] for h in sizes}

    weight = {h: sizes[h] * (args.base + mean_d[h]) * BUCKET_FACTOR[h.split("|")[0]] for h in sizes}
    n_core = allocate(sizes, weight, args.k, args.min)
    rng = random.Random(args.seed)
    members = defaultdict(list)
    for cid, h in stratum_of.items():
        members[h].append(cid)
    core = {h: sorted(rng.sample(sorted(members[h]), n_core[h])) for h in members}

    n_front = allocate(n_core, {h: n_core[h] for h in n_core}, args.frontier_k, 1)
    front = {h: sorted(rng.sample(core[h], n_front[h])) for h in core}

    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    common = {"screeners": screeners, "base": args.base, "seed": args.seed, "legacy_proxy": args.legacy,
              "strata": {h: {"N": sizes[h], "mean_difficulty": round(mean_d[h], 4)} for h in sorted(sizes)},
              "stratum_of": stratum_of}
    for name, picked in (("core", core), ("frontier", front)):
        items = [{"comic_id": cid, "stratum": h, "difficulty": round(difficulty[cid], 4), "n": comics[cid].n}
                 for h in sorted(picked) for cid in picked[h]]
        doc = {"name": name, "k": len(items), **common}
        doc["strata"] = {h: {**v, "n": len(picked.get(h, []))} for h, v in common["strata"].items()}
        doc["items"] = items
        (out / f"{name}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (out / "suspicious.json").write_text(json.dumps(suspicious, indent=1), encoding="utf-8")

    print(f"comics with difficulty: {len(difficulty)} (missing {missing}), suspicious: {len(suspicious)}")
    print(f"{'stratum':12} {'N':>5} {'diff':>6} {'core':>5} {'front':>6}")
    for b in BUCKETS:
        for t in TERCILES:
            h = f"{b}|{t}"
            if h in sizes:
                print(f"{h:12} {sizes[h]:5} {mean_d[h]:6.2f} {n_core[h]:5} {n_front[h]:6}")
    for name, picked in (("core", core), ("frontier", front)):
        ns = [comics[c].n for v in picked.values() for c in v]
        print(f"{name}: {len(ns)} comics, mean panels {sum(ns) / len(ns):.2f}"
              f" (all comics: {sum(c.n for c in comics.values()) / len(comics):.2f})")


if __name__ == "__main__":
    main()
