"""OpenRouter requests (one request body for sync, flex and batch), and turning a response into a
result record; Claude API responses arrive here converted by anthropic_api.as_response."""
from __future__ import annotations

import asyncio
import logging
import os
import random
import time

import httpx

from .data import Comic, image_data_uri, shown_order
from .metrics import item_loss
from .prompt import ParseError, build_content, parse_answer
from .registry import Model

API = "https://openrouter.ai/api/v1"
log = logging.getLogger("bench")

# Output cap per effort (reasoning + answer). Batch reserves requests x cap x price against
# the balance at submit, so the caps are generous but not huge; a truncated answer is retried
# with a doubled cap.
MAX_TOKENS = {None: 4000, "none": 4000, "minimal": 4000, "low": 6000, "medium": 10000,
              "high": 20000, "xhigh": 40000, "max": 64000}

RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("set OPENROUTER_API_KEY (or put it in .env)")
    return key


def headers() -> dict:
    return {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"}


def build_body(model: Model, effort: str | None, comic: Comic, image_refs: list[str],
               max_tokens: int | None = None, for_batch: bool = False) -> dict:
    """Chat Completions body. image_refs are in *shown* order."""
    body: dict = {
        "messages": [{"role": "user", "content": build_content(image_refs)}],
        "max_tokens": max_tokens or cap_for(model, effort),
        "usage": {"include": True},  # OpenRouter returns the cost actually charged
    }
    if effort and effort != "none":
        body["reasoning"] = {"effort": effort, "exclude": True}
    elif effort == "none":
        body["reasoning"] = {"effort": "none"}
    if not for_batch:
        body["model"] = model.id
        if model.mode == "flex":
            body["service_tier"] = "flex"
        if model.mode == "flex" and model.provider:
            body["provider"] = {"only": [model.provider], "allow_fallbacks": False}
        elif model.mode == "sync" and model.routing:
            body["provider"] = dict(model.routing)
    return body


def cap_for(model: Model, effort: str | None) -> int:
    """First output cap: the model's own if it has one, else the effort's."""
    return model.max_tokens or MAX_TOKENS[effort]


class OutOfCredits(Exception):
    """OpenRouter answered 402: the balance or the key's limit is used up. Stop, record nothing."""


def image_refs_inline(comic: Comic, shown: list[int]) -> list[str]:
    return [image_data_uri(comic.panels[t]) for t in shown]


def image_refs_urls(comic: Comic, shown: list[int], urls: dict[str, list[str]]) -> list[str]:
    return [urls[comic.comic_id][t] for t in shown]


def cost_of(prompt_tokens: int, completion_tokens: int, price: tuple[float, float]) -> float:
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1e6


def make_record(model: Model, effort: str | None, mode: str, comic: Comic, resp: dict | None,
                error: str | None = None, attempt: int = 1, max_tokens: int | None = None) -> dict:
    shown = shown_order(comic.comic_id, comic.n)
    rec = {
        "comic_id": comic.comic_id, "n": comic.n, "shown": shown,
        "model": model.key, "model_id": model.api_id or model.id, "api": model.api,
        "effort": effort, "mode": mode,
        "attempt": attempt, "max_tokens": max_tokens, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "failed": True, "fail_reason": error, "answer": None, "predicted": None,
        "loss": None, "exact": None, "text": None, "finish_reason": None, "provider": None,
        "service_tier": None, "prompt_tokens": 0, "completion_tokens": 0,
        "reasoning_tokens": 0, "cost_paid": 0.0, "cost_std": 0.0,
    }
    if resp is None:
        return rec
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = resp.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    pt, ct = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    rec.update(
        text=msg.get("content"), finish_reason=choice.get("finish_reason"),
        provider=resp.get("provider"), service_tier=resp.get("service_tier"),
        prompt_tokens=pt, completion_tokens=ct, reasoning_tokens=details.get("reasoning_tokens") or 0,
        cost_std=cost_of(pt, ct, model.std),
    )
    paid_price = model.paid if mode in ("flex", "batch") else model.std
    rec["cost_paid"] = usage["cost"] if usage.get("cost") is not None else cost_of(pt, ct, paid_price)
    try:
        answer = parse_answer(rec["text"], comic.n)
    except ParseError as e:
        fr = rec["finish_reason"]
        reason = "truncated" if fr == "length" else "refusal" if fr == "refusal" else f"parse: {e}"
        rec["fail_reason"] = reason
        return rec
    predicted = [shown[a - 1] for a in answer]
    rec.update(failed=False, fail_reason=None, answer=answer, predicted=predicted,
               loss=item_loss(predicted), exact=predicted == list(range(comic.n)))
    return rec


async def post_chat(http: httpx.AsyncClient, body: dict, tries: int = 8) -> dict:
    """POST /chat/completions with backoff on rate limits, flex capacity errors and 5xx."""
    delay = 5.0
    for i in range(tries):
        try:
            r = await http.post(f"{API}/chat/completions", json=body, headers=headers())
            data = r.json() if r.content else {}
            err = data.get("error") if isinstance(data, dict) else None
            status = r.status_code
            if status == 200 and err:  # OpenRouter can report an upstream error inside a 200
                code = err.get("code") if isinstance(err, dict) else None
                status = int(code) if str(code).isdigit() else 500
            if status == 200:
                return data
            if status == 402:
                raise OutOfCredits(str(err or r.text)[:300])
            if status not in RETRYABLE or i == tries - 1:
                raise RuntimeError(f"HTTP {status}: {str(err or r.text)[:300]}")
            log.info("retry %s after HTTP %s: %s", i + 1, status, str(err)[:120])
        except (httpx.TransportError, ValueError) as e:
            if i == tries - 1:
                raise RuntimeError(f"transport: {e}") from e
            log.info("retry %s after %s", i + 1, type(e).__name__)
        await asyncio.sleep(delay + random.random() * delay)
        delay = min(delay * 2, 300)
    raise RuntimeError("unreachable")
