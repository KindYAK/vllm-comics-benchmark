#!/usr/bin/env python
"""Build the difficulty-stratified subsets from the screening runs.

1. Difficulty of a comic = mean loss of the screener models on it (by default every model of the
   plan, which all answer every comic at their default effort; --screeners to choose). The choice of screeners cannot bias the scores (the weights
   in step 4 correct for any selection); it only decides how much precision the subset buys
   where it matters.
2. Strata = panel-count bucket (2 | 3 | 4 | 5-6 | 7-9 | 10+) x difficulty tercile inside the bucket.
3. Stratum h gets n_h ~ N_h * (base + mean difficulty of h) * bucket factor comics, at least
   --min per stratum: hard strata are sampled up to ~3x more densely than easy ones, because
   comics that every cheap model solves tell little about strong models. The bucket factor
   down-weights 2-panel comics (a coin flip gets them right half the time, and many are cut
   artifacts such as a title plus one panel) and up-weights long ones (graded signal).
4. Every comic carries the weight N_h / n_h, so the weighted mean over the subset still
   estimates the mean over all 1794 comics (stratified estimator; see bench/metrics.py).
5. Subsets are nested. All comics are ranked once: the strata take turns in a fixed order
   (the --min first comics of every stratum, then Sainte-Lague by weight), and each stratum
   gives its comics in a fixed random order. A subset of size k is the first k comics of that
   ranking, so the frontier subset is part of core, and a bigger core contains a smaller one.
   To top up a model later, rebuild with a bigger --k or --frontier-k and --freeze the
   published core.json, and run it on the new subset: run.py skips the comics it already has.
   --freeze reuses that file's strata and ranking; without it, retries that changed a few
   losses since can move a comic to another stratum and break the nesting.

Writes subsets/core.json (one point per model; by default every comic) and subsets/frontier.json
(a stratified sub-sample of core, for the reasoning sweep), and subsets/suspicious.json: comics where the
two strongest screeners (or all but one screener) agree on the same wrong order, which often
means the panel cut or its reading order is wrong. Check those by eye.

  python make_subset.py --frontier-k 200      # core = all comics, frontier = 200 (the first run)
  python make_subset.py --freeze subsets/core.json --frontier-k 600   # the top-up: contains those 200
  python make_subset.py --k 350 --frontier-k 120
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


def turn_order(sizes: dict[str, int], weights: dict[str, float], minimum: int) -> list[str]:
    """The stratum of each next comic, until every stratum is exhausted.

    First `minimum` comics per stratum (or all it has), then one at a time to the open stratum
    with the highest weight / (n + 0.5) (Sainte-Lague divisor method, roughly proportional to
    the weights). The order does not depend on the subset size, so a bigger subset never takes
    fewer comics from a stratum than a smaller one.
    """
    n = {h: 0 for h in sizes}
    order = []
    for _ in range(sum(sizes.values())):
        h = max((h for h in sizes if n[h] < sizes[h]),
                key=lambda h: (n[h] < minimum, (weights[h] or 1e-9) / (n[h] + 0.5), h))
        n[h] += 1
        order.append(h)
    return order


def allocate(sizes: dict[str, int], weights: dict[str, float], k: int, minimum: int) -> dict[str, int]:
    """Comics per stratum in a subset of size k: the first k turns of turn_order."""
    return dict(Counter(turn_order(sizes, weights, minimum)[:k]) + Counter({h: 0 for h in sizes}))


def rank_comics(members: dict[str, list[str]], weights: dict[str, float], minimum: int,
                seed: int) -> list[tuple[str, str]]:
    """All comics as (stratum, comic_id), in the order they enter a subset."""
    shuffled = {}
    for h, cids in members.items():
        shuffled[h] = sorted(cids)
        random.Random(f"{seed}:{h}").shuffle(shuffled[h])
    taken, ranked = Counter(), []
    for h in turn_order({h: len(c) for h, c in members.items()}, weights, minimum):
        ranked.append((h, shuffled[h][taken[h]]))
        taken[h] += 1
    return ranked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=None, help="size of the core subset (default: all comics)")
    ap.add_argument("--frontier-k", type=int, default=600, help="size of the frontier subset (part of core)")
    ap.add_argument("--base", type=float, default=0.3, help="sampling weight of a stratum is N_h*(base+difficulty)")
    ap.add_argument("--min", type=int, default=3, help="comics every stratum gives first (so every subset of "
                    "at least 18 x min comics has that many per stratum)")
    ap.add_argument("--seed", type=int, default=1)
    # every model in the plan answers all comics at its default effort, so all of them define difficulty
    ap.add_argument("--screeners", default=",".join(m.key for m in registry.MODELS if m.role in registry.PLAN_ROLES),
                    help="models whose losses define difficulty (each needs results on all comics)")
    ap.add_argument("--legacy", action="store_true", help="use the 2024 runs as a difficulty proxy (planning)")
    ap.add_argument("--exclude-suspicious", action="store_true")
    ap.add_argument("--out", default="subsets")
    ap.add_argument("--freeze", metavar="CORE_JSON",
                    help="reuse the strata, difficulty and ranking of an earlier core.json (all comics) instead "
                         "of recomputing them, so a bigger --frontier-k keeps every comic already run even if "
                         "retries have since changed a few losses")
    args = ap.parse_args()
    if args.k is not None and args.frontier_k > args.k:
        raise SystemExit("--frontier-k must not exceed --k: the frontier subset is part of core")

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
    members = defaultdict(list)
    for cid, h in stratum_of.items():
        members[h].append(cid)
    ranked = rank_comics(members, weight, args.min, args.seed)
    if args.freeze:
        frozen = json.loads(Path(args.freeze).read_text(encoding="utf-8"))
        if len(frozen["items"]) != len(frozen["stratum_of"]):
            raise SystemExit(f"{args.freeze} must rank every comic (a core subset of all comics)")
        for key in ("base", "min", "seed", "exclude_suspicious"):
            setattr(args, key, frozen[key])
        screeners = frozen["screeners"]
        stratum_of = frozen["stratum_of"]
        sizes = Counter({h: v["N"] for h, v in frozen["strata"].items()})
        mean_d = {h: v["mean_difficulty"] for h, v in frozen["strata"].items()}
        difficulty = {i["comic_id"]: i["difficulty"] for i in frozen["items"]}
        ranked = [(i["stratum"], i["comic_id"]) for i in sorted(frozen["items"], key=lambda i: i["rank"])]
    core, front = defaultdict(list), defaultdict(list)
    for i, (h, cid) in enumerate(ranked[:args.k or len(ranked)]):
        core[h].append(cid)
        if i < args.frontier_k:
            front[h].append(cid)
    n_core = {h: len(core[h]) for h in sizes}
    n_front = {h: len(front[h]) for h in sizes}
    rank = {cid: i for i, (_, cid) in enumerate(ranked)}

    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    common = {"screeners": screeners, "base": args.base, "min": args.min, "seed": args.seed,
              "exclude_suspicious": args.exclude_suspicious, "legacy_proxy": args.legacy,
              "strata": {h: {"N": sizes[h], "mean_difficulty": round(mean_d[h], 4)} for h in sorted(sizes)},
              "stratum_of": stratum_of}
    for name, picked in (("core", core), ("frontier", front)):
        items = [{"comic_id": cid, "stratum": h, "difficulty": round(difficulty[cid], 4), "n": comics[cid].n,
                  "rank": rank[cid]}
                 for h in sorted(picked) for cid in sorted(picked[h])]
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
