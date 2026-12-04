"""Models to benchmark, as listed on OpenRouter on 2026-12-04.

Prices are USD per 1M tokens: `std` is the regular price (what the cost axis of the
chart uses, so models are compared at list price), `paid` is what the chosen `mode`
costs. Check them against https://openrouter.ai/api/v1/models before a big run.

mode:
  flex  - synchronous request with service_tier=flex (about -50%, slower); images inline
  batch - OpenRouter Batch API (about -50%, results within 24h); images must be public URLs
  sync  - regular synchronous request at list price

role:
  core     - one point per model on the difficulty subset, at the default effort
  frontier - core + a reasoning-effort sweep on the frontier subset
  extra    - optional models; run with --model role:extra

screen: if set, the model also runs on *all* comics at this effort and its errors define comic
difficulty (make_subset.py). Screeners span small, mid and strong models of two vendors:
small ones separate easy comics from the rest, strong ones find the comics that are hard even
at the top (and, when two strong models agree on the same "wrong" order, a broken panel cut).
When the screening effort is the default effort, that full run is also the model's point.

`sweep` lists the efforts of the reasoning sweep (besides the default one); any model can have
one (`--model role:sweep --effort sweep`). `extra_sweep` lists optional sweep efforts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Effort used for "one point per model". medium where the model has it; models that
# only offer low/high get high (the nearest level at or above medium, and their default).
DEFAULT_EFFORT = "medium"


@dataclass(frozen=True)
class Model:
    key: str
    id: str
    line: str           # one line on the chart: a generation of one vendor
    tier: str
    rank: int           # size within the line: 1 small ... 4 flagship
    mode: str
    provider: str | None  # provider pinned for flex/batch
    std: tuple[float, float]
    paid: tuple[float, float]
    efforts: tuple[str, ...] = ()   # supported reasoning efforts, () = no reasoning control
    role: str = "core"
    sweep: tuple[str, ...] = ()     # efforts of the reasoning sweep (role=frontier)
    extra_sweep: tuple[str, ...] = ()  # optional sweep efforts
    screen: str | None = None       # effort of the full-dataset screening run, None = no screening
    default: str | None = field(default=None)

    @property
    def default_effort(self) -> str | None:
        if self.default:
            return self.default
        if not self.efforts:
            return None
        if DEFAULT_EFFORT in self.efforts:
            return DEFAULT_EFFORT
        return "high" if "high" in self.efforts else self.efforts[0]


A5 = ("low", "medium", "high", "xhigh", "max")
A4 = ("low", "medium", "high", "max")

MODELS: list[Model] = [
    # --- Anthropic: no flex tier, batch only ---------------------------------------------
    Model("claude-haiku-4.5", "anthropic/claude-haiku-4.5", "Claude 4.x", "Haiku 4.5", 1,
          "batch", "anthropic", (1, 5), (0.5, 2.5)),
    Model("claude-sonnet-4.6", "anthropic/claude-sonnet-4.6", "Claude 4.x", "Sonnet 4.6", 2,
          "batch", "anthropic", (3, 15), (1.5, 7.5), A4),
    Model("claude-opus-4.8", "anthropic/claude-opus-4.8", "Claude 4.x", "Opus 4.8", 3,
          "batch", "anthropic", (5, 25), (2.5, 12.5), A5),
    Model("claude-sonnet-5", "anthropic/claude-sonnet-5", "Claude 5", "Sonnet 5", 2,
          "batch", "anthropic", (2, 10), (1, 5), A5, role="extra"),
    Model("claude-opus-5", "anthropic/claude-opus-5", "Claude 5", "Opus 5", 3,
          "batch", "anthropic", (5, 25), (2.5, 12.5), A5, role="extra"),
    Model("claude-haiku-5.5", "anthropic/claude-haiku-5.5", "Claude 5.5", "Haiku 5.5", 1,
          "batch", "anthropic", (0.1, 0.5), (0.05, 0.25), A5, screen="medium", sweep=("low", "high", "xhigh", "max")),
    Model("claude-sonnet-5.5", "anthropic/claude-sonnet-5.5", "Claude 5.5", "Sonnet 5.5", 2,
          "batch", "anthropic", (2, 10), (1, 5), A5, extra_sweep=("low", "high", "xhigh", "max")),
    Model("claude-opus-5.5", "anthropic/claude-opus-5.5", "Claude 5.5", "Opus 5.5", 3,
          "batch", "anthropic", (4, 20), (2, 10), A5, role="frontier", sweep=("low", "high", "xhigh", "max")),
    Model("claude-fable-5.2", "anthropic/claude-fable-5.2", "Claude 5.5", "Fable 5.2", 4,
          "batch", "anthropic", (8, 40), (4, 20), A5, extra_sweep=("low", "high", "xhigh", "max")),
    # --- OpenAI: flex up to GPT-6.1, batch for 6.2 and 4o ----------------------------------
    Model("gpt-4o-mini", "openai/gpt-4o-mini", "GPT-4o", "4o-mini", 1,
          "batch", "openai", (0.15, 0.6), (0.075, 0.3), role="extra"),
    Model("gpt-4o", "openai/gpt-4o", "GPT-4o", "4o", 3,
          "batch", "openai", (2.5, 10), (1.25, 5)),
    Model("gpt-5.6-luna", "openai/gpt-5.6-luna", "GPT-5.6", "Luna", 1,
          "flex", "openai", (0.2, 1.2), (0.1, 0.6), A5, role="extra"),
    Model("gpt-5.6-terra", "openai/gpt-5.6-terra", "GPT-5.6", "Terra", 2,
          "flex", "openai", (2, 12), (1, 6), A5, role="extra"),
    Model("gpt-5.6-sol", "openai/gpt-5.6-sol", "GPT-5.6", "Sol", 3,
          "flex", "openai", (5, 30), (2.5, 15), A5, role="extra"),
    Model("gpt-6-luna", "openai/gpt-6-luna", "GPT-6", "Luna", 1,
          "flex", "openai", (0.1, 0.5), (0.05, 0.25), A5, screen="medium", sweep=("low", "high", "xhigh", "max")),
    Model("gpt-6-sol", "openai/gpt-6-sol", "GPT-6", "Sol", 3,
          "flex", "openai", (2, 10), (1, 5), A5),
    Model("gpt-6-astra", "openai/gpt-6-astra", "GPT-6", "Astra", 4,
          "flex", "openai", (10, 50), (5, 25), A5),
    Model("gpt-6.2-sol", "openai/gpt-6.2-sol", "GPT-6.2", "Sol", 3,
          "batch", "openai", (2, 10), (1, 5), A5, role="frontier", sweep=("low", "high", "xhigh", "max"),
          screen="low"),
    Model("gpt-6.2-astra", "openai/gpt-6.2-astra", "GPT-6.2", "Astra", 4,
          "batch", "openai", (8, 40), (4, 20), A5, extra_sweep=("low", "high", "xhigh", "max")),
    # --- other vendors: one point each -----------------------------------------------------
    Model("grok-4.7", "x-ai/grok-4.7", "Grok", "Grok 4.7", 4,
          "batch", "xai", (2, 6), (1.6, 4.8), ("low", "medium", "high", "xhigh")),
    Model("qwen4-max", "qwen/qwen4-max", "Qwen", "Qwen4 Max", 4,
          "sync", None, (1.425, 4.275), (1.425, 4.275), ("low", "high", "xhigh"), role="extra"),
    Model("deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash", "DeepSeek", "V4.1 Flash", 2,
          "flex", "deepinfra", (0.14, 0.42), (0.112, 0.336), ("low", "high", "max")),
    Model("glm-5.4", "z-ai/glm-5.4", "GLM", "GLM-5.4", 4,
          "sync", None, (1.2, 4.0), (1.2, 4.0), ("low", "high", "max"), role="extra"),
]

SCREENERS = [m for m in MODELS if m.screen]
BY_KEY = {m.key: m for m in MODELS}


def get(key: str) -> Model:
    try:
        return BY_KEY[key]
    except KeyError:
        raise SystemExit(f"unknown model {key!r}; known: {', '.join(BY_KEY)}") from None
