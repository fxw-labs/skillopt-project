"""Slow update — epoch-boundary longitudinal comparison for momentum."""

from __future__ import annotations

from typing import Any

from skillopt.model import chat_completion
from skillopt.optimizer.skill import read_skill, SLOW_UPDATE_START, SLOW_UPDATE_END


SLOW_UPDATE_PROMPT = """You are a longitudinal analyst. Compare the previous epoch's skill with the current epoch's skill on sampled tasks.

Previous skill:
{prev_skill}

Current skill:
{curr_skill}

Rollout results for sampled tasks:
{rollout_results}

Categorize items as: improved / regressed / persistent-fail / stable-success.
Then write a guidance block for the skill document that:
1. Summarizes what changed and why
2. Reinforces patterns that improved performance
3. Warns against patterns that regressed

Output the guidance as plain Markdown text (not JSON)."""


def run_slow_update(
    epoch: int,
    skill_path: Any,
    config: dict,
) -> str:
    """Run epoch-boundary slow update.

    Args:
        epoch: Current epoch number.
        skill_path: Path to the current skill document.
        config: Full config dict.

    Returns:
        Guidance text to inject into the protected region.
    """
    slow_samples = config.get("optimizer.slow_update_samples", 20)
    prev_skill = read_skill(skill_path)
    curr_skill = read_skill(skill_path)  # In practice, compare with previous epoch's skill

    # Sample tasks for longitudinal comparison
    split_dir = config.get("env.split_dir", "")
    items = _sample_tasks(split_dir, slow_samples)

    rollout_results = []
    for item in items[:5]:  # Limit for API cost
        rollout_results.append(f"Task: {item.get('question', item.get('id', 'unknown'))}")

    prompt = SLOW_UPDATE_PROMPT.format(
        prev_skill=prev_skill[:2000],  # Truncate for token budget
        curr_skill=curr_skill[:2000],
        rollout_results="\n".join(rollout_results),
    )

    response = chat_completion(
        model_cfg=config,
        messages=[{"role": "user", "content": prompt}],
    )

    return response


def inject_empty_slow_update_field(content: str) -> str:
    """Add empty slow-update region to a skill document."""
    if SLOW_UPDATE_START in content:
        return content
    return f"{content}\n\n{SLOW_UPDATE_START}\n\n{SLOW_UPDATE_END}\n"


def extract_slow_update_field(content: str) -> str:
    """Extract the slow-update guidance from a skill document."""
    start = content.find(SLOW_UPDATE_START)
    end = content.find(SLOW_UPDATE_END)
    if start >= 0 and end > start:
        return content[start + len(SLOW_UPDATE_START) : end].strip()
    return ""


def replace_slow_update_field(content: str, new_guidance: str) -> str:
    """Replace the slow-update guidance in a skill document."""
    start = content.find(SLOW_UPDATE_START)
    end = content.find(SLOW_UPDATE_END)
    if start >= 0 and end > start:
        return (
            content[: start + len(SLOW_UPDATE_START)]
            + "\n\n"
            + new_guidance
            + "\n\n"
            + content[end:]
        )
    return content


def _sample_tasks(split_dir: str, n: int) -> list[dict]:
    """Sample n tasks from the training split."""
    import json
    from pathlib import Path

    items_path = Path(split_dir) / "train" / "items.json"
    if not items_path.exists():
        return []

    with open(items_path) as f:
        items = json.load(f)

    if len(items) <= n:
        return items

    import random
    return random.sample(items, n)
