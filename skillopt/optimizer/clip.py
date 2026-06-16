"""Edit selection and ranking — clip patches to the learning rate budget."""

from __future__ import annotations

from typing import Any

from skillopt.model import chat_completion


RANK_PROMPT = """You are an edit ranker. Given a list of edit patches, rank them by expected impact on task performance. Return the top-k most impactful patches.

Patches:
{patches}

Return the top {k} patches as a JSON array, ordered from most to least impactful."""

SELECT_PROMPT = """You are an edit selector. Given a list of edit patches ranked by impact, select the best {k} patches that are complementary (not redundant).

Patches:
{patches}

Return exactly {k} patches as a JSON array."""


def rank_and_select(patches: list[dict], learning_rate: int) -> list[dict]:
    """Rank patches and select the top-k (where k = learning_rate).

    Args:
        patches: Merged edit patches.
        learning_rate: Max number of edits to apply per step (the edit budget).

    Returns:
        Selected and ranked patches.
    """
    if not patches or learning_rate <= 0:
        return []

    if len(patches) <= learning_rate:
        return patches

    import json

    patches_text = json.dumps(patches, indent=2, default=str)

    # Rank all patches
    rank_prompt = RANK_PROMPT.format(patches=patches_text, k=learning_rate)
    ranked_response = chat_completion(
        model_cfg={"backend": "azure_openai"},
        messages=[{"role": "user", "content": rank_prompt}],
    )

    try:
        text = ranked_response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        ranked = json.loads(text)
    except (json.JSONDecodeError, IndexError):
        ranked = patches[:learning_rate]

    # Select complementary patches
    ranked_text = json.dumps(ranked, indent=2, default=str)
    select_prompt = SELECT_PROMPT.format(patches=ranked_text, k=learning_rate)
    selected_response = chat_completion(
        model_cfg={"backend": "azure_openai"},
        messages=[{"role": "user", "content": select_prompt}],
    )

    try:
        text = selected_response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        selected = json.loads(text)
    except (json.JSONDecodeError, IndexError):
        selected = ranked[:learning_rate]

    return selected
