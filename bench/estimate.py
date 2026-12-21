"""Token and cost estimates before a run (run.py --dry-run, --max-cost).

Assumptions are replaced by measured averages once results exist: see `calibrate`.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image

from .data import Comic
from .registry import Model

PROMPT_TOKENS = 300            # instructions + "Panel k:" labels
# assumed reasoning tokens for a 4-panel comic; scaled by sqrt(n / 4)
REASONING = {None: 0, "none": 0, "minimal": 200, "low": 600, "medium": 1500, "high": 3500,
             "xhigh": 7000, "max": 12000}
ROOT = Path(__file__).resolve().parent.parent


def visible_tokens(n: int) -> int:
    # old GPT-4o-mini answers: ~1050 characters, ~260 tokens, on a 4-panel comic
    return 60 + 50 * n


def vendor_of(model: Model) -> str:
    return model.id.split("/", 1)[0]


@lru_cache(maxsize=None)
def _sizes(path: str) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


# Claude: 28x28-pixel patches; Claude 4.7 and later read images at high resolution
# (https://platform.claude.com/docs/en/build-with-claude/vision, 2026-12-21)
CLAUDE_STANDARD_RES = {"claude-haiku-4.5", "claude-sonnet-4.6"}


def claude_image_tokens(w: int, h: int, high_res: bool = True) -> int:
    edge, cap = (2576, 4784) if high_res else (1568, 1568)
    s = min(1.0, edge / max(w, h), math.sqrt(cap * 784 / (w * h)))
    return math.ceil(w * s / 28) * math.ceil(h * s / 28)


def image_tokens(vendor: str, w: int, h: int, high_res: bool = True) -> int:
    if vendor == "anthropic":
        return claude_image_tokens(w, h, high_res)
    if vendor == "google":
        return 258 if max(w, h) <= 384 else 258 * math.ceil(w / 768) * math.ceil(h / 768)
    # OpenAI-style tiles; used for everyone else too
    s = min(1.0, 2048 / max(w, h))
    w2, h2 = w * s, h * s
    s2 = min(1.0, 768 / min(w2, h2))
    return 85 + 170 * math.ceil(w2 * s2 / 512) * math.ceil(h2 * s2 / 512)


def input_tokens(model: Model, comic: Comic) -> int:
    v = vendor_of(model)
    hi = model.key not in CLAUDE_STANDARD_RES
    return PROMPT_TOKENS + sum(image_tokens(v, *_sizes(str(p)), high_res=hi) for p in comic.panels)


def output_tokens(effort: str | None, n: int, measured: dict | None = None, key=None) -> float:
    scale = min(2.5, max(0.7, math.sqrt(n / 4)))
    if measured and key in measured:
        return measured[key] * scale
    return visible_tokens(n) + REASONING[effort] * scale


def calibrate(raw_dir: Path = ROOT / "results" / "raw", min_records: int = 5) -> dict:
    """Mean completion tokens of a 4-panel-equivalent comic per (model, effort), from results."""
    out = {}
    if not raw_dir.exists():
        return out
    for f in raw_dir.glob("*.jsonl"):
        vals = []
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("completion_tokens"):
                vals.append(r["completion_tokens"] / min(2.5, max(0.7, math.sqrt(r["n"] / 4))))
        if len(vals) >= min_records:
            r0 = json.loads(f.read_text(encoding="utf-8").splitlines()[0])
            out[(r0["model"], r0["effort"])] = sum(vals) / len(vals)
    return out


def comic_cost(model: Model, effort: str | None, comic: Comic, price: tuple[float, float],
               measured: dict | None = None) -> float:
    i = input_tokens(model, comic)
    o = output_tokens(effort, comic.n, measured, (model.key, effort))
    return (i * price[0] + o * price[1]) / 1e6
