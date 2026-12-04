"""OpenRouter Batch API: submit, poll, read results.

Docs: https://openrouter.ai/docs/batch-quickstart
- one model and one endpoint per batch; the top-level `provider` pins where it runs
- images must be public https URLs (inline base64 is allowlist-only)
- the submit is refused with 402 if requests x max_tokens x price exceeds the balance
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

from .client import API, headers
from .registry import Model

STATE_DIR = Path(__file__).resolve().parent.parent / "results" / "batches"
FINAL = {"completed", "failed", "expired", "cancelled"}


def submit(model: Model, requests: list[tuple[str, dict]]) -> dict:
    # field order matters: OpenRouter streams the body and wants `requests` last
    payload: dict = {"endpoint": "/v1/chat/completions", "model": model.id}
    if model.provider:
        payload["provider"] = {"only": [model.provider]}
    payload["completion_window"] = "24h"
    payload["requests"] = [{"custom_id": cid, "body": body} for cid, body in requests]
    r = httpx.post(f"{API}/batches", content=json.dumps(payload), headers=headers(), timeout=600)
    if r.status_code not in (200, 201, 202):
        raise RuntimeError(f"batch submit failed: HTTP {r.status_code}: {r.text[:500]}")
    return r.json()


def get(batch_id: str) -> dict:
    r = httpx.get(f"{API}/batches/{batch_id}", headers=headers(), timeout=300)
    r.raise_for_status()
    return r.json()


def results(batch_id: str) -> list[dict]:
    """All result rows of a finished batch, paging through /results."""
    rows, cursor = [], None
    while True:
        params = {"limit": 500}
        if cursor:
            params["cursor"] = cursor
        for i in range(30):
            r = httpx.get(f"{API}/batches/{batch_id}/results", headers=headers(), params=params, timeout=300)
            if r.status_code in (404, 409, 429) or r.status_code >= 500:
                time.sleep(20)
                continue
            r.raise_for_status()
            break
        else:
            raise RuntimeError(f"could not read results of {batch_id}")
        page = r.json()
        rows.extend(page.get("data") or [])
        cursor = page.get("next_cursor")
        if not page.get("has_more") or not cursor:
            return rows


def wait(batch_id: str, every: int = 60, log=print) -> dict:
    while True:
        b = get(batch_id)
        rc = b.get("request_counts") or {}
        log(f"  {batch_id}: {b['status']} {rc.get('completed', 0)}/{rc.get('total', '?')}"
            f" done, {rc.get('failed', 0)} failed")
        if b["status"] in FINAL:
            return b
        time.sleep(every)


def save_state(state: dict) -> Path:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = STATE_DIR / f"{state['batch_id']}.json"
    path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return path


def pending_states() -> list[tuple[Path, dict]]:
    if not STATE_DIR.exists():
        return []
    out = []
    for p in sorted(STATE_DIR.glob("*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if not s.get("collected"):
            out.append((p, s))
    return out
