"""Reflection module — error and success analysts that produce edit patches."""

from __future__ import annotations

from typing import Any

from skillopt.model import chat_completion


ERROR_ANALYST_PROMPT = """You are an error analyst. Given a task, the skill document used, and the agent's trajectory, identify what went wrong and propose a concrete edit to the skill document.

Task: {task}
Skill document:
{skill}

Trajectory:
{trajectory}

Output a JSON patch with fields:
- "section": which section to edit (or "append" for new content)
- "operation": "add" | "modify" | "remove"
- "content": the new or modified text
- "reason": why this edit helps

Output ONLY valid JSON."""

SUCCESS_ANALYST_PROMPT = """You are a success analyst. Given a task, the skill document, and a successful trajectory, identify what patterns should be reinforced.

Task: {task}
Skill document:
{skill}

Successful trajectory:
{trajectory}

Output a JSON patch with fields:
- "section": which section to reinforce
- "operation": "add" | "modify"
- "content": the reinforcement text
- "reason": why this pattern should be emphasized

Output ONLY valid JSON."""


def run_minibatch_reflect(
    trajectories: list[dict],
    skill_content: str,
    model_cfg: dict,
    gradient_cfg: dict,
    meta_skill_context: str = "",
) -> list[dict]:
    """Run error/success analysts over trajectory minibatches → edit patches.

    Args:
        trajectories: List of trajectory dicts with keys: task, trajectory, score.
        skill_content: Current skill document content.
        model_cfg: Model configuration section.
        gradient_cfg: Gradient configuration section.
        meta_skill_context: Optional meta-skill context from previous epochs.

    Returns:
        List of edit patch dicts.
    """
    minibatch_size = gradient_cfg.get("minibatch_size", 8)
    failure_only = gradient_cfg.get("failure_only", False)
    max_rounds = gradient_cfg.get("max_analyst_rounds", 3)
    workers = gradient_cfg.get("analyst_workers", 16)

    patches = []
    for i in range(0, len(trajectories), minibatch_size):
        batch = trajectories[i : i + minibatch_size]
        batch_patches = _reflect_batch(
            batch, skill_content, model_cfg, failure_only, max_rounds, meta_skill_context
        )
        patches.extend(batch_patches)

    return patches


def _reflect_batch(
    batch: list[dict],
    skill_content: str,
    model_cfg: dict,
    failure_only: bool,
    max_rounds: int,
    meta_skill_context: str,
) -> list[dict]:
    """Reflect on a single minibatch."""
    patches = []

    for item in batch:
        trajectory_text = _format_trajectory(item.get("trajectory", []))
        task_text = item.get("task", "")
        score = item.get("score", 0)

        is_failure = score < 1.0

        if is_failure or not failure_only:
            prompt = ERROR_ANALYST_PROMPT.format(
                task=task_text, skill=skill_content, trajectory=trajectory_text
            )
            if meta_skill_context:
                prompt += f"\n\nMeta-skill context from previous epochs:\n{meta_skill_context}"

            response = chat_completion(
                model_cfg=model_cfg,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort=model_cfg.get("reasoning_effort", "medium"),
            )

            patch = _parse_patch(response)
            if patch:
                patch["source_task"] = task_text
                patch["is_error"] = is_failure
                patches.append(patch)

        if not is_failure and not failure_only:
            prompt = SUCCESS_ANALYST_PROMPT.format(
                task=task_text, skill=skill_content, trajectory=trajectory_text
            )
            response = chat_completion(
                model_cfg=model_cfg,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort=model_cfg.get("reasoning_effort", "medium"),
            )
            patch = _parse_patch(response)
            if patch:
                patch["source_task"] = task_text
                patch["is_error"] = False
                patches.append(patch)

    return patches


def _format_trajectory(trajectory: list[dict]) -> str:
    """Format trajectory steps into readable text."""
    lines = []
    for step in trajectory:
        role = step.get("role", "agent")
        content = step.get("content", "")
        lines.append(f"[{role}]: {content}")
    return "\n".join(lines)


def _parse_patch(response: str) -> dict | None:
    """Parse a JSON patch from LLM response."""
    import json

    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(text)
    except (json.JSONDecodeError, IndexError):
        return None
