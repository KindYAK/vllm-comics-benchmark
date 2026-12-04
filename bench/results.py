"""Reading result files: one final record per comic."""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from pathlib import Path

from .metrics import item_loss

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
MAX_ATTEMPTS = 3


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def final_records(path: Path) -> dict[str, dict]:
    """comic_id -> final record.

    A comic counts once it has an answer or has failed MAX_ATTEMPTS times. A comic that
    keeps failing is scored as if the model kept the shown order, which, with a uniformly
    random shuffle, is worth exactly a random guess. Costs of all attempts are summed.
    """
    by = defaultdict(list)
    for r in read_jsonl(path):
        by[r["comic_id"]].append(r)
    out = {}
    for cid, recs in by.items():
        ok = [r for r in recs if not r["failed"]]
        if ok:
            rec = dict(ok[-1])
        elif len(recs) >= MAX_ATTEMPTS:
            rec = dict(recs[-1])
            rec["predicted"] = rec["shown"]
            rec["loss"] = item_loss(rec["shown"])
            rec["exact"] = rec["shown"] == list(range(rec["n"]))
        else:
            continue
        rec["attempts"] = len(recs)
        rec["cost_std_total"] = sum(r.get("cost_std", 0.0) for r in recs)
        rec["cost_paid_total"] = sum(r.get("cost_paid", 0.0) for r in recs)
        out[cid] = rec
    return out


def results_path_for(key: str, effort: str | None) -> Path:
    return RAW / f"{key}__{effort or 'none'}.jsonl"


def result_files() -> list[Path]:
    return sorted(RAW.glob("*.jsonl")) if RAW.exists() else []


def parse_name(path: Path) -> tuple[str, str | None]:
    key, effort = path.stem.split("__", 1)
    return key, None if effort == "none" else effort


@lru_cache(maxsize=None)
def random_loss(n: int, samples: int = 20000) -> float:
    """Expected loss of a uniformly random order of n panels."""
    if n <= 7:
        perms = list(permutations(range(n)))
        return sum(item_loss(list(p)) for p in perms) / len(perms)
    rng = random.Random(n)
    tot = 0.0
    for _ in range(samples):
        p = list(range(n))
        rng.shuffle(p)
        tot += item_loss(p)
    return tot / samples


def panel_bucket(n: int) -> str:
    if n <= 4:
        return str(n)
    if n <= 6:
        return "5-6"
    if n <= 9:
        return "7-9"
    return "10+"


BUCKETS = ["2", "3", "4", "5-6", "7-9", "10+"]


def sqrt_scale(n: int) -> float:
    return min(2.5, max(0.7, math.sqrt(n / 4)))
