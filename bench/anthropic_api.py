"""Claude models on the Claude API directly (Anthropic SDK): streamed sync calls and Message Batches.

Credentials are resolved by the SDK: ANTHROPIC_API_KEY, or an `ant auth login` profile
(no key needed). OpenRouter is not involved for these models.

- Images go inline as base64, so no public URLs are needed. A batch may hold at most 256 MB,
  so callers split batches by size as well as by count (MAX_BATCH_BYTES).
- Thinking is adaptive and its depth is set by output_config.effort. Opus 4.8 needs thinking set
  explicitly (omitted, it runs without thinking); Haiku 4.5 has no effort control and runs
  without thinking. No sampling parameters are sent.
- No refusal fallbacks (the Batches API rejects them anyway): a fallback answer would come from
  another model and contaminate the score. A refusal is a failed attempt.
"""
from __future__ import annotations

import base64
import logging
import time
from functools import lru_cache
from pathlib import Path

import anthropic

from .data import Comic, shown_order
from .prompt import PROMPT
from .registry import Model

log = logging.getLogger("bench")

MAX_BATCH_BYTES = 120_000_000  # the API allows 256 MB per batch
FINAL = {"ended"}


@lru_cache(maxsize=1)
def client() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=6)


def new_async_client() -> anthropic.AsyncAnthropic:
    # one per asyncio.run(): an async client is bound to the event loop it first ran on
    return anthropic.AsyncAnthropic(max_retries=8, timeout=1800)


def _media_type(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"GIF":
        return "image/gif"
    if data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def image_block(path: Path) -> dict:
    data = path.read_bytes()
    return {"type": "image", "source": {"type": "base64", "media_type": _media_type(data),
                                        "data": base64.standard_b64encode(data).decode("ascii")}}


def content_blocks(comic: Comic, shown: list[int]) -> list[dict]:
    """The prompt, then each panel in shown order after a 'Panel k:' label (the same text as
    prompt.build_content, with Claude image blocks)."""
    blocks: list[dict] = [{"type": "text", "text": PROMPT}]
    for k, t in enumerate(shown, start=1):
        blocks.append({"type": "text", "text": f"Panel {k}:"})
        blocks.append(image_block(comic.panels[t]))
    return blocks


def build_params(model: Model, effort: str | None, comic: Comic, max_tokens: int) -> dict:
    """Messages API parameters (the same for a sync call and a batch request)."""
    params: dict = {
        "model": model.api_id,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": content_blocks(comic, shown_order(comic.comic_id, comic.n))}],
    }
    if effort and effort != "none":
        params["thinking"] = {"type": "adaptive"}
        params["output_config"] = {"effort": effort}
    return params


def as_response(msg: dict) -> dict:
    """A Claude message (as a dict) in the shape client.make_record reads."""
    usage = msg.get("usage") or {}
    text = "".join(b.get("text") or "" for b in msg.get("content") or [] if b.get("type") == "text")
    stop = msg.get("stop_reason")
    prompt = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens",
                                             "cache_creation_input_tokens"))
    thinking = (usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0
    return {
        "choices": [{"message": {"content": text},
                     "finish_reason": {"max_tokens": "length", "end_turn": "stop"}.get(stop, stop)}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": usage.get("output_tokens") or 0,
                  "completion_tokens_details": {"reasoning_tokens": thinking}},
        "provider": "anthropic",
        "service_tier": usage.get("service_tier"),
        "stop_details": msg.get("stop_details"),
    }


async def acall(ac: anthropic.AsyncAnthropic, params: dict) -> dict:
    """One streamed request (large max_tokens needs streaming); errors become RuntimeError."""
    try:
        async with ac.messages.stream(**params) as stream:
            msg = await stream.get_final_message()
    except anthropic.RateLimitError as e:
        raise RuntimeError(f"HTTP 429 after retries: {str(e.message)[:300]}") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"HTTP {e.status_code}: {str(e.message)[:300]}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError(f"connection: {e}") from e
    except anthropic.APIError as e:  # e.g. an error event inside the stream
        raise RuntimeError(f"api: {str(e)[:300]}") from e
    return as_response(msg.model_dump())


# ---------------------------------------------------------------- Message Batches

def submit(requests: list[tuple[str, dict]]) -> dict:
    b = client().messages.batches.create(requests=[{"custom_id": cid, "params": p} for cid, p in requests])
    return {"id": b.id, "status": b.processing_status}


def get(batch_id: str) -> dict:
    b = client().messages.batches.retrieve(batch_id)
    return {"id": b.id, "status": b.processing_status, "request_counts": b.request_counts.model_dump()}


def results(batch_id: str) -> list[dict]:
    """Result rows ({custom_id, result: {type, message | error}}), in any order."""
    return [r.model_dump() for r in client().messages.batches.results(batch_id)]


def wait(batch_id: str, every: int = 60, log=print) -> dict:
    while True:
        b = get(batch_id)
        rc = b["request_counts"]
        log(f"  {batch_id}: {b['status']} {rc.get('succeeded', 0)} ok, {rc.get('errored', 0)} errored,"
            f" {rc.get('processing', 0)} processing")
        if b["status"] in FINAL:
            return b
        time.sleep(every)
