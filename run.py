#!/usr/bin/env python
"""Run models on comics: Claude models on the Claude API, the rest through OpenRouter.

Examples:
  python run.py --model role:core --limit 5 --mode nobatch   # smoke test, synchronous
  python run.py --model role:core                             # every model on all 1794 comics, effort medium
  python run.py --model role:screen                           # screeners on all comics (screen effort)
  python run.py --model role:sweep --effort sweep --subset subsets/frontier.json
  python run.py --model claude-opus-5.5 --dry-run             # cost estimate only
  python run.py --collect                                     # read finished batches
  python run.py --model role:core --budget 200               # refuse if all runs together would pass $200

Results go to results/raw/<model>__<effort>.jsonl, one line per attempt. Re-running the
same command resumes: comics that already have an answer (or 3 failed attempts) are skipped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import httpx
from dotenv import load_dotenv

from bench import anthropic_api, batch, registry
from bench.client import (API, MAX_TOKENS, OutOfCredits, build_body, cap_for, headers, image_refs_inline,
                          image_refs_urls, make_record, post_chat)
from bench.data import Comic, load_comics, load_panel_urls, shown_order
from bench.estimate import calibrate, comic_cost
from bench.results import TOKEN_CEILING, is_final, read_jsonl, result_files, results_path_for

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("bench")


results_path = results_path_for


def load_records(path: Path) -> dict[str, list[dict]]:
    by = defaultdict(list)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by[r["comic_id"]].append(r)
    return by


def append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def is_done(recs: list[dict]) -> bool:
    return is_final(recs)


def next_max_tokens(effort: str | None, recs: list[dict], model: registry.Model | None = None) -> int:
    cap = cap_for(model, effort) if model else MAX_TOKENS[effort]
    if recs and recs[-1].get("fail_reason") == "truncated":
        cap = min(TOKEN_CEILING, (recs[-1].get("max_tokens") or cap) * 2)
    return cap


def pick_models(spec: str) -> list[registry.Model]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part == "all":
            out += registry.MODELS
        elif part == "role:screen":
            out += registry.SCREENERS
        elif part == "role:sweep":
            out += [m for m in registry.MODELS if m.sweep]
        elif part.startswith("role:"):
            role = part[5:]
            # frontier models also need their default-effort point, so role:core includes them
            roles = {"core": ("core", "frontier")}.get(role, (role,))
            out += [m for m in registry.MODELS if m.role in roles]
        else:
            out.append(registry.get(part))
    return list({m.key: m for m in out}.values())  # unique, in order


def efforts_for(model: registry.Model, spec: str | None) -> list[str | None]:
    if spec in (None, "default"):
        return [model.default_effort]
    if spec == "screen":
        if not model.screen:
            raise SystemExit(f"{model.key} is not a screener")
        return [model.screen]
    if spec == "sweep":
        return list(model.sweep)
    if spec == "extra-sweep":
        return list(model.extra_sweep)
    efforts = [None if e == "none" and not model.efforts else e for e in spec.split(",")]
    for e in efforts:
        if e is not None and e not in model.efforts:
            raise SystemExit(f"{model.key} does not support effort {e!r} (supports {model.efforts})")
    return efforts


def select_comics(comics: list[Comic], subset: str | None, limit: int | None) -> list[Comic]:
    if subset:
        data = json.loads(Path(subset).read_text(encoding="utf-8"))
        ids = {it["comic_id"] for it in data["items"]}
        comics = [c for c in comics if c.comic_id in ids]
    if limit and limit < len(comics):
        # spread over panel counts, so a smoke test sees short and long comics
        ordered = sorted(comics, key=lambda c: (c.n, c.number))
        step = (len(ordered) - 1) / max(1, limit - 1)
        comics = [ordered[round(i * step)] for i in range(limit)]
    return comics


def pending_ids(key: str, effort: str | None) -> set[str]:
    ids = set()
    for _, s in batch.pending_states():
        if s["model"] == key and s["effort"] == effort:
            ids |= {v[0] for v in s["custom_ids"].values()}
    return ids


def committed(apis: set[str] | None = None) -> tuple[float, float]:
    """Money already spent (result files) and estimated for batches not collected yet, on the given
    APIs (None = all). The Claude API and OpenRouter are paid from different accounts."""
    def counts(api):
        return apis is None or (api or "openrouter") in apis
    spent = sum(r.get("cost_paid") or 0.0 for f in result_files() for r in read_jsonl(f) if counts(r.get("api")))
    pending = sum(s.get("est") or 0.0 for _, s in batch.pending_states() if counts(s.get("api")))
    return spent, pending


def balance() -> float | None:
    try:
        r = httpx.get(f"{API}/credits", headers=headers(), timeout=30)
        d = r.json()["data"]
        return d["total_credits"] - d["total_usage"]
    except Exception:  # noqa: BLE001 - informational only
        return None


# ---------------------------------------------------------------- sync / flex

async def run_sync(model, effort, mode, todo, records, path, args, ledger: dict) -> float:
    spent = 0.0
    stop = asyncio.Event()
    sem = asyncio.Semaphore(args.concurrency)

    async def one(http, comic):
        nonlocal spent
        if stop.is_set():
            return
        async with sem:
            if stop.is_set():
                return
            recs = records.get(comic.comic_id, [])
            cap = next_max_tokens(effort, recs, model)
            shown = shown_order(comic.comic_id, comic.n)
            try:
                if ac is not None:
                    resp = await anthropic_api.acall(ac, anthropic_api.build_params(model, effort, comic, cap))
                else:
                    m = model if mode == model.mode else _with_mode(model, mode)
                    body = build_body(m, effort, comic, image_refs_inline(comic, shown), max_tokens=cap)
                    resp = await post_chat(http, body)
                rec = make_record(model, effort, mode, comic, resp, attempt=len(recs) + 1, max_tokens=cap)
            except OutOfCredits as e:
                if not stop.is_set():
                    log.error("OpenRouter: out of credits (%s); stopping, nothing recorded", e)
                stop.set()
                return
            except RuntimeError as e:
                rec = make_record(model, effort, mode, comic, None, error=str(e)[:300],
                                  attempt=len(recs) + 1, max_tokens=cap)
            append(path, rec)
            spent += rec["cost_paid"]
            ledger["spent"] += rec["cost_paid"]
            mark = "ok " if not rec["failed"] else "ERR"
            log.info("%s %s %-28s loss=%s  $%.4f  total $%.3f %s", mark, model.key, comic.comic_id[:28],
                     None if rec["loss"] is None else round(rec["loss"], 3), rec["cost_paid"], spent,
                     rec["fail_reason"] or "")
            if args.max_cost and ledger["spent"] >= args.max_cost:
                log.warning("max cost $%.2f reached, stopping", args.max_cost)
                stop.set()

    ac = anthropic_api.new_async_client() if model.api == "anthropic" else None
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(900, connect=30)) as http:
            await asyncio.gather(*(one(http, c) for c in todo))
    finally:
        if ac is not None:
            await ac.close()
    return spent


def _with_mode(model, mode):
    return replace(model, mode=mode)


# ---------------------------------------------------------------- batch

def submit_batches(model, effort, todo, records, args, measured) -> list[str]:
    """Submit in batches of at most --batch-size requests (and, on the Claude API, ~120 MB)."""
    claude = model.api == "anthropic"
    urls = None if claude else load_panel_urls()
    ids: list[str] = []
    chunk: list[tuple[str, dict]] = []
    meta: dict = {}
    size, est = 0, 0.0

    def flush():
        nonlocal chunk, meta, size, est
        if not chunk:
            return
        b = anthropic_api.submit(chunk) if claude else batch.submit(model, chunk)
        state = {"batch_id": b["id"], "api": model.api, "model": model.key, "model_id": model.api_id or model.id,
                 "effort": effort, "custom_ids": meta, "status": b.get("status"), "collected": False,
                 "est": round(est, 4)}
        batch.save_state(state)
        ids.append(b["id"])
        log.info("submitted %s: %s %s, %d requests, est $%.2f", b["id"], model.key, effort, len(chunk), est)
        chunk, meta, size, est = [], {}, 0, 0.0

    for comic in todo:
        recs = records.get(comic.comic_id, [])
        cap = next_max_tokens(effort, recs, model)
        if claude:
            body = anthropic_api.build_params(model, effort, comic, cap)
        else:
            shown = shown_order(comic.comic_id, comic.n)
            body = build_body(model, effort, comic, image_refs_urls(comic, shown, urls),
                              max_tokens=cap, for_batch=True)
        nbytes = len(json.dumps(body))
        if chunk and (len(chunk) >= args.batch_size or size + nbytes > anthropic_api.MAX_BATCH_BYTES):
            flush()
        cid = str(comic.number)
        chunk.append((cid, body))
        meta[cid] = [comic.comic_id, len(recs) + 1, cap]
        size += nbytes
        est += comic_cost(model, effort, comic, model.paid, measured)
    flush()
    return ids


def collect(wait: bool) -> None:
    comics = {c.comic_id: c for c in load_comics()}
    for path, s in batch.pending_states():
        claude = s.get("api") == "anthropic"
        api = anthropic_api if claude else batch
        b = api.wait(s["batch_id"], log=log.info) if wait else api.get(s["batch_id"])
        if b["status"] not in api.FINAL:
            log.info("%s (%s %s) still %s", s["batch_id"], s["model"], s["effort"], b["status"])
            continue
        model = registry.get(s["model"])
        if claude:
            rows = api.results(s["batch_id"])
        else:
            rows = batch.results(s["batch_id"]) if b["status"] in ("completed", "cancelled") else []
        seen = set()
        out = results_path(s["model"], s["effort"])
        n_ok, spent = 0, 0.0
        for row in rows:
            cid = row["custom_id"]
            if cid not in s["custom_ids"]:
                continue
            seen.add(cid)
            comic_id, attempt, cap = s["custom_ids"][cid]
            if claude:
                res = row.get("result") or {}
                if res.get("type") == "succeeded":
                    rec = make_record(model, s["effort"], "batch", comics[comic_id],
                                      anthropic_api.as_response(res["message"]), attempt=attempt, max_tokens=cap)
                else:
                    err = res.get("error") or {}
                    rec = make_record(model, s["effort"], "batch", comics[comic_id], None,
                                      error=f"batch {res.get('type')}: {json.dumps(err)[:300]}",
                                      attempt=attempt, max_tokens=cap)
                n_ok += not rec["failed"]
                spent += rec["cost_paid"]
                append(out, rec)
                continue
            resp = row.get("response") or {}
            if row.get("error") or resp.get("status_code") != 200:
                err = row.get("error") or {"status_code": resp.get("status_code")}
                rec = make_record(model, s["effort"], "batch", comics[comic_id], None,
                                  error=f"batch: {json.dumps(err)[:300]}", attempt=attempt, max_tokens=cap)
            else:
                rec = make_record(model, s["effort"], "batch", comics[comic_id], resp.get("body"),
                                  attempt=attempt, max_tokens=cap)
            n_ok += not rec["failed"]
            append(out, rec)
        for cid, (comic_id, attempt, cap) in s["custom_ids"].items():
            if cid not in seen:
                append(out, make_record(model, s["effort"], "batch", comics[comic_id], None,
                                        error=f"batch {b['status']}: no result", attempt=attempt,
                                        max_tokens=cap))
        cost = round(spent, 4) if claude else (b.get("usage") or {}).get("cost")
        log.info("collected %s: %s %s, %d/%d ok, batch cost %s", s["batch_id"], s["model"], s["effort"],
                 n_ok, len(s["custom_ids"]), cost)
        s.update(collected=True, status=b["status"], cost=cost)
        path.write_text(json.dumps(s, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model key(s), comma separated, or role:screen|core|frontier|sweep|extra, "
                                    "or all")
    ap.add_argument("--effort", help="default (the model's default), screen, sweep, extra-sweep, "
                                     "or explicit e.g. low,high")
    ap.add_argument("--subset", help="subset json from make_subset.py (default: all comics)")
    ap.add_argument("--limit", type=int, help="only N comics spread over panel counts")
    ap.add_argument("--mode", choices=["sync", "flex", "batch", "nobatch"],
                    help="override the model's mode; nobatch runs batch models synchronously (smoke tests)")
    ap.add_argument("--max-cost", type=float, default=None,
                    help="refuse/stop when estimated (batch) or spent (sync) cost of this call exceeds it")
    ap.add_argument("--budget", type=float, default=None,
                    help="refuse if money spent so far on the APIs of this call (Claude API or OpenRouter, "
                         "counted apart) + uncollected batches + this call's estimate would exceed it (USD)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and cost estimate, send nothing")
    ap.add_argument("--no-wait", action="store_true", help="submit batches and exit; collect later")
    ap.add_argument("--collect", action="store_true", help="read finished batches into results")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.collect:
        collect(wait=not args.no_wait)
        return
    if not args.model:
        ap.error("--model is required")
    if args.effort is None and args.model.strip() == "role:screen":
        args.effort = "screen"

    comics = select_comics(load_comics(), args.subset, args.limit)
    measured = calibrate()
    plan = []
    for model in pick_models(args.model):
        for effort in efforts_for(model, args.effort):
            mode = args.mode or model.mode
            if mode == "nobatch":
                mode = "sync" if model.mode == "batch" else model.mode
            path = results_path(model.key, effort)
            records = load_records(path)
            busy = pending_ids(model.key, effort)
            todo = [c for c in comics if not is_done(records.get(c.comic_id, [])) and c.comic_id not in busy]
            price = model.paid if mode in ("flex", "batch") else model.std
            est = sum(comic_cost(model, effort, c, price, measured) for c in todo)
            plan.append((model, effort, mode, todo, records, path, est))

    total = sum(p[-1] for p in plan)
    print(f"{'model':24} {'effort':7} {'mode':6} {'todo':>5} {'est. $':>8}")
    for model, effort, mode, todo, *_rest, est in plan:
        print(f"{model.key:24} {str(effort):7} {mode:6} {len(todo):5} {est:8.2f}")
    print(f"{'total':45} {total:8.2f}")
    apis = {m.api for m, *_ in plan}
    spent, pending = committed(apis)
    print(f"spent so far on {'+'.join(sorted(apis))} ${spent:.2f}, uncollected batches ~${pending:.2f},"
          f" this call ~${total:.2f} -> ${spent + pending + total:.2f}")
    if args.dry_run:
        return
    if any(m.api == "openrouter" for m, *_ in plan):
        bal = balance()
        if bal is not None:
            print(f"OpenRouter balance: ${bal:.2f}")
    if args.max_cost is not None and total > args.max_cost:
        raise SystemExit(f"estimated ${total:.2f} is above --max-cost ${args.max_cost:.2f}")
    if args.budget is not None and spent + pending + total > args.budget:
        raise SystemExit(f"spent ${spent:.2f} + pending ~${pending:.2f} + this call ~${total:.2f}"
                         f" is above --budget ${args.budget:.2f}")

    submitted = False
    ledger = {"spent": 0.0}
    for model, effort, mode, todo, records, path, est in plan:
        if mode == "batch" and todo:
            submit_batches(model, effort, todo, records, args, measured)
            submitted = True
    for model, effort, mode, todo, records, path, est in plan:
        if mode != "batch" and todo:
            if args.max_cost and ledger["spent"] >= args.max_cost:
                break
            spent = asyncio.run(run_sync(model, effort, mode, todo, records, path, args, ledger))
            log.info("%s %s: spent $%.3f", model.key, effort, spent)
    if submitted and not args.no_wait:
        collect(wait=True)


if __name__ == "__main__":
    sys.exit(main())
