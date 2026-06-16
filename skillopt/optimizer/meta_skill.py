"""Meta skill — cross-epoch optimizer memory."""

from __future__ import annotations

from typing import Any

from skillopt.model import chat_completion


META_SKILL_PROMPT = """You are an optimizer reflecting on what worked across training epochs.

Training history (recent steps):
{history}

Write a compact, evidence-based reflection on:
1. What kinds of edits consistently improved performance
2. What kinds of edits hurt performance
3. Patterns the optimizer should try more or avoid

Output plain Markdown text (not JSON)."""


def run_meta_skill(
    epoch: int,
    history: list[dict],
    config: dict,
) -> str:
    """Generate cross-epoch optimizer memory.

    Args:
        epoch: Current epoch number.
        history: Full training history.
        config: Full config dict.

    Returns:
        Meta-skill memory text.
    """
    if epoch < 1:
        return ""

    recent = history[-20:] if len(history) > 20 else history
    history_text = "\n".join(
        f"Epoch {h['epoch']} Step {h['step']}: "
        f"patches={h['patches']} selected={h['selected']} "
        f"gate={h['gate']} score={h['score']:.3f}"
        for h in recent
    )

    prompt = META_SKILL_PROMPT.format(history=history_text)
    response = chat_completion(
        model_cfg=config,
        messages=[{"role": "user", "content": prompt}],
    )

    return response


def format_meta_skill_context(meta_skill: str) -> str:
    """Format meta-skill memory for inclusion in reflection context."""
    if not meta_skill:
        return ""
    return f"\n\n## Optimizer Memory (from previous epochs)\n\n{meta_skill}"
