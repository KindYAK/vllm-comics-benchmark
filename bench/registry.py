"""Models to benchmark.

The current plan runs Claude models only, on the Claude API directly (api="anthropic", paid
by the Claude API credits of a claude.ai plan). Chinese and open-weight models run through
OpenRouter as role="open" (one point each, no sweep; listed and priced there on 2026-12-22).
The other models stay here as role="extra" (OpenRouter, listed there on 2026-12-04).

Prices are USD per 1M tokens: `std` is the regular price (what the cost axis of the
chart uses, so models are compared at list price), `paid` is what the chosen `mode`
costs. Claude prices: https://platform.claude.com/docs/en/about-claude/pricing (2026-12-21).

mode:
  batch - api=anthropic: Claude Message Batches API (-50%, results within 24h), images inline;
          api=openrouter: OpenRouter Batch API (about -50%), images must be public URLs
  flex  - OpenRouter synchronous request with service_tier=flex (about -50%, slower)
  sync  - regular synchronous request at list price (`--mode nobatch` runs batch models so)

role:
  core     - one point per model on the core subset, at the default effort
  frontier - core + a reasoning-effort sweep on the frontier subset
  open     - Chinese and open-weight models: one point each at the default effort, on all comics
             or on a prefix of the sweep ranking (aggregate.py picks the largest prefix answered)
  extra    - optional models, outside the plan; run with --model role:extra

screen: if set, the model also runs on *all* comics at this effort and its errors define comic
difficulty (make_subset.py). The screeners are a small and a mid model: the small one separates
easy comics from the rest, the stronger one finds the comics that stay hard (and, when both
agree on the same "wrong" order, a broken panel cut). When the screening effort is the default
effort, that full run is also the model's point.

`sweep` lists the efforts of the reasoning sweep besides the default one
(`--model role:sweep --effort sweep`). `extra_sweep` lists optional sweep efforts.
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
    api: str = "openrouter"         # "anthropic": the Claude API directly (bench/anthropic_api.py)
    api_id: str | None = None       # model ID on that API (the Claude API's own IDs)
    max_tokens: int | None = None   # first output cap, for models that overrun the effort's usual one
    routing: dict | None = field(default=None, hash=False)  # OpenRouter `provider` preferences (sync mode)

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

FULL = ("low", "high", "xhigh", "max")  # a full sweep: every effort besides the default
PLAN_ROLES = ("core", "frontier")       # the Claude plan: these define difficulty and the main chart
LMH = ("low", "medium", "high")         # OpenRouter reasoning effort, sent as medium by default


# Cheapest provider first, but no 4-bit quantizations: they could cost the model quality.
OPEN_ROUTING = {"sort": "price", "quantizations": ["fp8", "fp16", "bf16", "fp32", "unknown"]}


def open_model(key, model_id, line, tier, rank, price, efforts, max_tokens, routing=OPEN_ROUTING) -> Model:
    """A Chinese or open-weight model on OpenRouter: synchronous, list price, one point."""
    return Model(key, model_id, line, tier, rank, "sync", None, price, price, efforts, role="open",
                 max_tokens=max_tokens, routing=routing)


def claude(key, api_id, line, tier, rank, std, efforts=A5, **kw) -> Model:
    """A Claude model on the Claude API, Message Batches at half the list price."""
    return Model(key, f"anthropic/{key}", line, tier, rank, "batch", None, std, (std[0] / 2, std[1] / 2),
                 efforts, api="anthropic", api_id=api_id, **kw)


MODELS: list[Model] = [
    # --- Claude, on the Claude API --------------------------------------------------------
    claude("claude-haiku-4.5", "claude-haiku-4-5", "Claude 4.x", "Haiku 4.5", 1, (1, 5), ()),
    claude("claude-sonnet-4.6", "claude-sonnet-4-6", "Claude 4.x", "Sonnet 4.6", 2, (3, 15), A4),
    claude("claude-opus-4.8", "claude-opus-4-8", "Claude 4.x", "Opus 4.8", 3, (5, 25)),
    claude("claude-sonnet-5", "claude-sonnet-5", "Claude 5", "Sonnet 5", 2, (2, 10)),
    claude("claude-opus-5", "claude-opus-5", "Claude 5", "Opus 5", 3, (5, 25)),
    claude("claude-haiku-5.5", "claude-haiku-5-5", "Claude 5.5", "Haiku 5.5", 1, (0.1, 0.5),
           screen="medium", sweep=FULL),
    claude("claude-sonnet-5.5", "claude-sonnet-5-5", "Claude 5.5", "Sonnet 5.5", 2, (2, 10),
           screen="low", sweep=FULL),
    claude("claude-opus-5.5", "claude-opus-5-5", "Claude 5.5", "Opus 5.5", 3, (4, 20),
           role="frontier", sweep=FULL),
    claude("claude-fable-5.2", "claude-fable-5-2", "Claude 5.5", "Fable 5.2", 4, (8, 40),
           role="frontier", sweep=FULL),
    # --- outside the current plan: OpenRouter ----------------------------------------------
    # OpenAI: flex up to GPT-6, batch for 6.2 and 4o
    Model("gpt-4o-mini", "openai/gpt-4o-mini", "GPT-4o", "4o-mini", 1,
          "batch", "openai", (0.15, 0.6), (0.075, 0.3), role="extra"),
    Model("gpt-4o", "openai/gpt-4o", "GPT-4o", "4o", 3,
          "batch", "openai", (2.5, 10), (1.25, 5), role="extra"),
    Model("gpt-5.6-luna", "openai/gpt-5.6-luna", "GPT-5.6", "Luna", 1,
          "flex", "openai", (0.2, 1.2), (0.1, 0.6), A5, role="extra"),
    Model("gpt-5.6-terra", "openai/gpt-5.6-terra", "GPT-5.6", "Terra", 2,
          "flex", "openai", (2, 12), (1, 6), A5, role="extra"),
    Model("gpt-5.6-sol", "openai/gpt-5.6-sol", "GPT-5.6", "Sol", 3,
          "flex", "openai", (5, 30), (2.5, 15), A5, role="extra"),
    Model("gpt-6-luna", "openai/gpt-6-luna", "GPT-6", "Luna", 1,
          "flex", "openai", (0.1, 0.5), (0.05, 0.25), A5, extra_sweep=FULL, role="extra"),
    Model("gpt-6-sol", "openai/gpt-6-sol", "GPT-6", "Sol", 3,
          "flex", "openai", (2, 10), (1, 5), A5, role="extra"),
    Model("gpt-6-astra", "openai/gpt-6-astra", "GPT-6", "Astra", 4,
          "flex", "openai", (10, 50), (5, 25), A5, role="extra"),
    Model("gpt-6.2-sol", "openai/gpt-6.2-sol", "GPT-6.2", "Sol", 3,
          "batch", "openai", (2, 10), (1, 5), A5, extra_sweep=FULL, role="extra"),
    Model("gpt-6.2-astra", "openai/gpt-6.2-astra", "GPT-6.2", "Astra", 4,
          "batch", "openai", (8, 40), (4, 20), A5, extra_sweep=FULL, role="extra"),
    # --- other vendors: one point each -----------------------------------------------------
    Model("grok-4.7", "x-ai/grok-4.7", "Grok", "Grok 4.7", 4,
          "batch", "xai", (2, 6), (1.6, 4.8), ("low", "medium", "high", "xhigh"), role="extra"),
    Model("deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash", "DeepSeek", "V4.1 Flash", 2,
          "flex", "deepinfra", (0.14, 0.42), (0.112, 0.336), ("low", "high", "max"), role="extra"),
] + [
    # --- Chinese and open-weight models (role="open"): one point each, synchronous, list price.
    # effort models get reasoning effort medium; the others run in their own default mode.
    open_model(*row) for row in (
        # key, OpenRouter id, line (lab), tier, rank, (in, out) $/M, effort support, max_tokens[, routing]
        ("qwen4-max", "qwen/qwen4-max", "Qwen", "Qwen4 Max", 4, (1.425, 4.275), LMH, None),
        ("qwen3.8-27b", "qwen/qwen3.8-27b", "Qwen", "Qwen3.8 27B", 2, (0.06, 1.96), LMH, None),
        ("qwen4-35b-a3b", "qwen/qwen4-35b-a3b", "Qwen", "Qwen4 35B-A3B", 1, (0.02, 0.15), LMH, None),
        ("kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro", "Kimi", "Kimi K3.1 Pro", 4, (0.23, 8.991), LMH, None),
        ("glm-5.4", "z-ai/glm-5.4", "GLM", "GLM-5.4", 4, (1.4, 4.4), LMH, None),
        ("glm-5.3-flash", "z-ai/glm-5.3-flash", "GLM", "GLM-5.3 Flash", 1, (0.11, 0.6), LMH, None),
        ("deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-1214", "DeepSeek", "DeepSeek V4.1 Flash",
         2, (0.034, 0.46), LMH, None),
        ("minimax-m4", "minimax/minimax-m4", "MiniMax", "MiniMax M4", 4, (0.8, 3.1), LMH, None),
        ("minimax-m3.1-flash", "minimax/minimax-m3.1-flash", "MiniMax", "MiniMax M3.1 Flash", 1,
         (0.15, 0.6), LMH, None),
        ("seed-2.1-turbo", "bytedance-seed/seed-2-1-turbo", "Seed", "Seed 2.1 Turbo", 4, (0.5, 2.5), (), 32000),
        ("seed-2.0-mini", "bytedance-seed/seed-2.0-mini", "Seed", "Seed 2.0 Mini", 1, (0.1, 0.4), LMH, None),
        ("step-5", "stepfun/step-5", "Step", "Step-5", 4, (1.0, 2.7), LMH, None),
        ("mimo-v2.6-pro", "xiaomi/mimo-v2.6-pro", "MiMo", "MiMo V2.6 Pro", 4, (0.435, 0.87), (), 32000),
        # Tencent's own endpoint (fp4): the others charge twice the list price
        ("hy4", "tencent/hy4", "Hunyuan", "Hunyuan HY4", 4, (0.417, 1.25), LMH, 32000, {"only": ["tencent"]}),
        ("gemma-4-31b", "google/gemma-4-31b-it", "Gemma", "Gemma 4 31B", 2, (0.2, 0.4), (), 16000),
        # the same model with reasoning switched on (its default is off)
        ("gemma-4-31b-thinking", "google/gemma-4-31b-it", "Gemma", "Gemma 4 31B thinking", 2, (0.2, 0.4), LMH, None),
        ("mistral-large-4", "mistralai/mistral-large-4-0", "Mistral", "Mistral Large 4", 4, (0.7, 2.1), LMH,
         32000),
        ("mistral-5-flash", "mistralai/mistral-5-flash", "Mistral", "Mistral 5 Flash", 2, (0.084, 0.24), LMH,
         None),
        ("nemotron-3.5-super-vl", "nvidia/nemotron-3.5-super-vl", "Nemotron", "Nemotron 3.5 Super VL", 2,
         (0.15, 0.47), (), 16000),
        ("llama-4-maverick", "meta-llama/llama-4-maverick", "Llama", "Llama 4 Maverick", 3, (0.35, 1.0), (), None),
    )
]

SCREENERS = [m for m in MODELS if m.screen]
BY_KEY = {m.key: m for m in MODELS}


def get(key: str) -> Model:
    try:
        return BY_KEY[key]
    except KeyError:
        raise SystemExit(f"unknown model {key!r}; known: {', '.join(BY_KEY)}") from None
