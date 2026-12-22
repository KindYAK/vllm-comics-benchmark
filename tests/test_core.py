from collections import Counter

import pytest

from bench import anthropic_api, registry
from bench.client import build_body, make_record
from bench.data import Comic, load_comics, shown_order
from bench.metrics import item_loss, stratified_mean
from bench.prompt import ParseError, build_content, parse_answer
from bench.results import random_loss
from make_subset import allocate, rank_comics


def test_shuffle_is_fixed_per_comic_and_uniform():
    assert shown_order("736-Cemetery.jpg", 5) == shown_order("736-Cemetery.jpg", 5)
    perms = Counter(tuple(shown_order(f"{i}-x", 2)) for i in range(2000))
    # the 2024 code showed every 2-panel comic reversed; now each order is ~50%
    assert 0.45 < perms[(0, 1)] / 2000 < 0.55
    perms4 = Counter(tuple(shown_order(f"{i}-x", 4)) for i in range(4800))
    assert len(perms4) == 24 and max(perms4.values()) < 300


def test_parse_answer_formats():
    assert parse_answer("blah\nThe correct order of the panels is: 3, 1, 2", 3) == [3, 1, 2]
    assert parse_answer("**The correct order of the panels is: 2, 1.**", 2) == [2, 1]
    assert parse_answer("The correct order of the panels is 3 → 1 → 2", 3) == [3, 1, 2]
    assert parse_answer("reasoning...\n\n2, 3, 1", 3) == [2, 3, 1]
    with pytest.raises(ParseError):
        parse_answer("The correct order of the panels is: 1, 1, 2", 3)
    with pytest.raises(ParseError):
        parse_answer("", 3)
    with pytest.raises(ParseError):
        parse_answer("I am not sure.", 3)


def test_loss_and_random_baseline():
    assert item_loss([0, 1, 2, 3]) == 0
    assert item_loss([3, 2, 1, 0]) == 1
    assert random_loss(2) == 0.5
    assert 0.4 < random_loss(12) < 0.7


def test_record_scores_against_true_order():
    comic = Comic("736-Cemetery.jpg", 736, tuple(f"p{i}" for i in range(4)))
    shown = shown_order(comic.comic_id, 4)
    # the right answer lists, in story order, the label under which each true panel was shown
    answer = [shown.index(t) + 1 for t in range(4)]
    resp = {"choices": [{"message": {"content": "The correct order of the panels is: "
                                                + ", ".join(map(str, answer))}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.01}}
    rec = make_record(registry.get("gpt-6-luna"), "medium", "flex", comic, resp)
    assert not rec["failed"] and rec["loss"] == 0 and rec["exact"]
    assert rec["cost_paid"] == 0.01 and rec["cost_std"] == pytest.approx((1000 * 0.1 + 500 * 0.5) / 1e6)
    trunc = dict(resp, choices=[{"message": {"content": "Panel 1 shows"}, "finish_reason": "length"}])
    assert make_record(registry.get("gpt-6-luna"), "medium", "flex", comic, trunc)["fail_reason"] == "truncated"


def test_request_bodies():
    comic = Comic("1-x", 1, ("a", "b"))
    flex = build_body(registry.get("gpt-6-luna"), "medium", comic, ["u1", "u2"])
    assert flex["service_tier"] == "flex" and flex["provider"]["only"] == ["openai"]
    assert flex["reasoning"]["effort"] == "medium"
    bat = build_body(registry.get("claude-opus-5.5"), "high", comic, ["u1", "u2"], for_batch=True)
    assert "model" not in bat and "service_tier" not in bat
    plain = build_body(registry.get("gpt-4o"), None, comic, ["u1", "u2"])
    assert "reasoning" not in plain
    labels = [c["text"] for c in build_content(["u1", "u2"]) if c["type"] == "text"][1:]
    assert labels == ["Panel 1:", "Panel 2:"]


def test_stratified_mean():
    m, se, cov = stratified_mean([1, 0, 1, 0], ["a", "a", "b", "b"], {"a": 2, "b": 2}, fpc=True)
    assert m == 0.5 and se == 0 and cov == 1  # the whole dataset: no error against it
    _, se, _ = stratified_mean([1, 0, 1, 0], ["a", "a", "b", "b"], {"a": 2, "b": 2})
    assert se == pytest.approx(0.125 ** 0.5)  # but comics like these would still vary
    # half of stratum b sampled; b is 3x bigger than a, so it carries 3/4 of the weight
    m, se, _ = stratified_mean([0.0, 1.0, 1.0], ["a", "b", "b"], {"a": 1, "b": 3})
    assert m == pytest.approx(0.75) and se == 0


def test_allocate():
    sizes = {"a": 100, "b": 10, "c": 3}
    n = allocate(sizes, {"a": 100, "b": 50, "c": 30}, 60, 4)
    assert sum(n.values()) == 60 and n["c"] == 3 and n["b"] <= 10 and n["a"] > n["b"]


def test_subsets_are_nested():
    members = {"x": [f"x{i}" for i in range(50)], "y": [f"y{i}" for i in range(20)], "z": [f"z{i}" for i in range(5)]}
    weights = {"x": 30.0, "y": 25.0, "z": 9.0}
    ranked = rank_comics(members, weights, minimum=4, seed=1)
    assert sorted(c for _, c in ranked) == sorted(c for v in members.values() for c in v)
    assert {h for h, _ in ranked[:12]} == {"x", "y", "z"}  # the minimum per stratum comes first
    sizes = {h: len(v) for h, v in members.items()}
    prev = allocate(sizes, weights, 12, 4)
    for k in range(13, 76):
        cur = allocate(sizes, weights, k, 4)
        assert all(cur[h] >= prev[h] for h in sizes) and sum(cur.values()) == k
        prev = cur
    assert ranked == rank_comics(members, weights, minimum=4, seed=1)  # deterministic


def test_registry_defaults():
    no_medium = registry.Model("x", "v/x", "L", "X", 1, "sync", None, (1, 1), (1, 1), ("low", "high"))
    assert no_medium.default_effort == "high"
    assert registry.get("claude-haiku-4.5").default_effort is None
    assert registry.get("claude-opus-5.5").default_effort == "medium"
    for m in registry.MODELS:
        for e in m.sweep + m.extra_sweep:
            assert e in m.efforts, (m.key, e)


def test_dataset_present():
    comics = load_comics()
    assert len(comics) == 1794 and sum(c.n for c in comics) == 7305


def test_claude_params():
    comic = next(c for c in load_comics() if c.n == 3)
    shown = shown_order(comic.comic_id, comic.n)
    p = anthropic_api.build_params(registry.get("claude-opus-4.8"), "medium", comic, 10000)
    assert p["model"] == "claude-opus-4-8" and p["max_tokens"] == 10000
    # Opus 4.8 runs without thinking unless it is asked for
    assert p["thinking"] == {"type": "adaptive"} and p["output_config"] == {"effort": "medium"}
    assert "temperature" not in p and "fallbacks" not in p
    blocks = p["messages"][0]["content"]
    texts = [b["text"] for b in blocks if b["type"] == "text"]
    assert texts == [c["text"] for c in build_content(["u"] * comic.n) if c["type"] == "text"]
    images = [b for b in blocks if b["type"] == "image"]
    assert len(images) == comic.n and images[0]["source"]["media_type"] == "image/jpeg"
    assert images[0] == anthropic_api.image_block(comic.panels[shown[0]])  # shown order, not true order
    haiku = anthropic_api.build_params(registry.get("claude-haiku-4.5"), None, comic, 4000)
    assert "thinking" not in haiku and "output_config" not in haiku and haiku["model"] == "claude-haiku-4-5"


def test_claude_response_to_record():
    comic = Comic("736-Cemetery.jpg", 736, tuple(f"p{i}" for i in range(4)))
    shown = shown_order(comic.comic_id, 4)
    answer = ", ".join(str(shown.index(t) + 1) for t in range(4))
    msg = {"content": [{"type": "thinking", "thinking": ""},
                       {"type": "text", "text": f"Panel 1 ...\nThe correct order of the panels is: {answer}"}],
           "stop_reason": "end_turn",
           "usage": {"input_tokens": 2000, "output_tokens": 3000, "cache_read_input_tokens": 0,
                     "output_tokens_details": {"thinking_tokens": 2500}, "service_tier": "batch"}}
    opus = registry.get("claude-opus-5.5")
    rec = make_record(opus, "medium", "batch", comic, anthropic_api.as_response(msg))
    assert not rec["failed"] and rec["loss"] == 0 and rec["reasoning_tokens"] == 2500
    assert rec["cost_paid"] == pytest.approx((2000 * 2 + 3000 * 10) / 1e6)   # batch: half price
    assert rec["cost_std"] == pytest.approx((2000 * 4 + 3000 * 20) / 1e6)
    assert rec["model_id"] == "claude-opus-5-5" and rec["api"] == "anthropic"
    cut = dict(msg, stop_reason="max_tokens", content=[{"type": "text", "text": "Panel 1 shows"}])
    assert make_record(opus, "medium", "batch", comic, anthropic_api.as_response(cut))["fail_reason"] == "truncated"
    refused = dict(msg, stop_reason="refusal", content=[], stop_details={"type": "refusal", "category": None})
    assert make_record(opus, "medium", "batch", comic, anthropic_api.as_response(refused))["fail_reason"] == "refusal"


def test_plan_is_claude_only():
    plan = [m for m in registry.MODELS if m.role in registry.PLAN_ROLES]
    assert {m.api for m in plan} == {"anthropic"} and len(plan) == 9
    assert all(m.api_id and m.paid == (m.std[0] / 2, m.std[1] / 2) for m in plan)
    assert {m.key for m in registry.SCREENERS} == {"claude-haiku-5.5", "claude-sonnet-5.5"}
    assert {m.key for m in registry.MODELS if m.sweep} == {
        "claude-haiku-5.5", "claude-sonnet-5.5", "claude-opus-5.5", "claude-fable-5.2"}


def test_aggregate_keeps_only_the_planned_sample():
    from aggregate import planned_comics
    core, front = {"a", "b", "c"}, {"a"}
    assert planned_comics(registry.get("claude-haiku-5.5"), "medium", core, front) is None  # screener: all
    assert planned_comics(registry.get("claude-sonnet-5.5"), "low", core, front) is None
    assert planned_comics(registry.get("claude-opus-5.5"), "medium", core, front) == core
    assert planned_comics(registry.get("claude-opus-5.5"), "max", core, front) == front
    assert planned_comics(registry.get("claude-haiku-4.5"), None, core, front) == core


def test_truncation_at_the_ceiling_is_final():
    from bench.results import TOKEN_CEILING, is_final
    from run import next_max_tokens
    cut = {"failed": True, "fail_reason": "truncated", "max_tokens": 6000}
    assert not is_final([cut]) and next_max_tokens("low", [cut]) == 12000
    at_ceiling = dict(cut, max_tokens=TOKEN_CEILING)
    assert is_final([at_ceiling])
    assert next_max_tokens("xhigh", [dict(cut, max_tokens=40000)]) == TOKEN_CEILING
    parse = {"failed": True, "fail_reason": "parse: x", "max_tokens": TOKEN_CEILING}
    assert not is_final([parse]) and is_final([parse] * 3)


def test_open_models():
    open_ = [m for m in registry.MODELS if m.role == "open"]
    assert len(open_) == 20 and {m.api for m in open_} == {"openrouter"}
    assert all(m.mode == "sync" and m.paid == m.std for m in open_)
    # effort models get medium; models that think by default get a bigger first output cap
    from bench.client import cap_for
    assert registry.get("qwen4-max").default_effort == "medium"
    assert registry.get("mimo-v2.6-pro").default_effort is None and cap_for(registry.get("mimo-v2.6-pro"), None) == 32000
    assert cap_for(registry.get("llama-4-maverick"), None) == 4000
    body = build_body(registry.get("glm-5.4"), "medium", load_comics()[0], ["x"] * load_comics()[0].n)
    assert body["reasoning"]["effort"] == "medium" and body["usage"] == {"include": True}
    assert body["provider"]["sort"] == "price" and "fp4" not in body["provider"]["quantizations"]


def test_prefix_sample():
    from aggregate import prefix_sample
    ranked = [f"c{i}" for i in range(1000)]
    assert prefix_sample(set(ranked), ranked) == set(ranked)
    assert prefix_sample(set(ranked[:600]) | {"c999"}, ranked) == set(ranked[:600])  # smoke answer dropped
    assert prefix_sample(set(ranked[:199]) | {"c700"}, ranked) == set(ranked[:200])  # 98% of the first 200
