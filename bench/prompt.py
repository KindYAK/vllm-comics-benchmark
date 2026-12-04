"""Prompt and answer parsing."""
from __future__ import annotations

import re

PROMPT = """You can see several comic panels, labelled Panel 1, Panel 2, and so on.
They were randomly shuffled.
Your goal is to recover the original order of the panels.

Format your output like this:
First, describe what you see in each panel, in 1-2 short sentences per panel. Use all of them at once for context.
Then, explain the overall idea and plot of the comic, referring to the panel numbers. Put it into a narrative and explain why one panel goes after another. Keep it to 1-10 sentences.
Your last line must contain the correct order of the panels, using the panel numbers above, formatted exactly like this:
The correct order of the panels is: 5, 3, 1, 2, 4

Do not miss any panels! You have to use each one exactly once.
"""

_ANSWER_RE = re.compile(r"order of the panels is\W*([0-9][0-9\s,;.\->→]*)", re.IGNORECASE)


class ParseError(ValueError):
    pass


def build_content(image_refs: list[str]) -> list[dict]:
    """User-message content: the prompt, then each image after a 'Panel k:' label."""
    content: list[dict] = [{"type": "text", "text": PROMPT}]
    for k, ref in enumerate(image_refs, start=1):
        content.append({"type": "text", "text": f"Panel {k}:"})
        content.append({"type": "image_url", "image_url": {"url": ref}})
    return content


def _as_permutation(numbers: list[int], n: int) -> list[int] | None:
    return numbers if sorted(numbers) == list(range(1, n + 1)) else None


def parse_answer(text: str | None, n: int) -> list[int]:
    """Return the predicted order as 1-based panel labels, e.g. [3, 1, 2]."""
    if not text:
        raise ParseError("empty response")
    matches = _ANSWER_RE.findall(text)
    if matches:
        nums = [int(x) for x in re.findall(r"\d+", matches[-1])]
        perm = _as_permutation(nums, n)
        if perm:
            return perm
        raise ParseError(f"answer line is not a permutation of 1..{n}: {nums}")
    # fallback: the last line that holds digits
    for line in reversed([ln for ln in text.strip().splitlines() if ln.strip()]):
        nums = [int(x) for x in re.findall(r"\d+", line)]
        if nums:
            perm = _as_permutation(nums, n)
            if perm:
                return perm
            break
    raise ParseError("no answer line found")
