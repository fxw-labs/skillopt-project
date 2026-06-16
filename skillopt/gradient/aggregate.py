"""Aggregation module — hierarchically merge semantically similar patches."""

from __future__ import annotations

from typing import Any

from skillopt.model import chat_completion


MERGE_PROMPT = """You are a patch aggregator. Given a list of edit patches, merge semantically similar ones into a single patch. Remove duplicates and conflicts.

Patches:
{patches}

Output a JSON array of merged patches. Each patch has:
- "section": target section
- "operation": "add" | "modify" | "remove"
- "content": merged content
- "reason": why this edit helps

Output ONLY valid JSON array."""


def merge_patches(patches: list[dict], batch_size: int = 8) -> list[dict]:
    """Hierarchically merge semantically similar patches.

    Args:
        patches: Raw edit patches from reflection.
        batch_size: Number of patches per merge batch.

    Returns:
        Merged list of patches.
    """
    if not patches:
        return []

    if len(patches) <= batch_size:
        return _merge_batch(patches)

    merged = []
    for i in range(0, len(patches), batch_size):
        batch = patches[i : i + batch_size]
        merged.extend(_merge_batch(batch))

    if len(merged) > batch_size:
        return merge_patches(merged, batch_size)

    return merged


def _merge_batch(patches: list[dict]) -> list[dict]:
    """Merge a single batch of patches."""
    import json

    patches_text = json.dumps(patches, indent=2, default=str)
    prompt = MERGE_PROMPT.format(patches=patches_text)

    response = chat_completion(
        model_cfg={"backend": "azure_openai"},
        messages=[{"role": "user", "content": prompt}],
    )

    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(text)
    except (json.JSONDecodeError, IndexError):
        return patches
