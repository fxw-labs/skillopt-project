"""Validation gate — accept/reject candidate skills."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from skillopt.config import get_section


def evaluate_gate(
    candidate_path: Path,
    current_path: Path | None,
    best_path: Path | None,
    config: dict,
) -> dict:
    """Compare candidate against current and best skills on the selection split.

    Returns:
        Dict with 'decision' (accept_new_best / accept / reject) and 'score'.
    """
    gate_metric = config.get("evaluation.gate_metric", "hard")

    candidate_score = _score_skill(candidate_path, config, split="valid_seen")
    current_score = _score_skill(current_path, config, split="valid_seen") if current_path else 0
    best_score = _score_skill(best_path, config, split="valid_seen") if best_path else 0

    if gate_metric == "soft":
        candidate_score = _soft_score(candidate_path, config)
        current_score = _soft_score(current_path, config) if current_path else 0
        best_score = _soft_score(best_path, config) if best_path else 0
    elif gate_metric == "mixed":
        weight = config.get("evaluation.gate_mixed_weight", 0.5)
        hard_c = _score_skill(candidate_path, config, split="valid_seen")
        soft_c = _soft_score(candidate_path, config)
        candidate_score = weight * hard_c + (1 - weight) * soft_c

        if current_path:
            hard_cur = _score_skill(current_path, config, split="valid_seen")
            soft_cur = _soft_score(current_path, config)
            current_score = weight * hard_cur + (1 - weight) * soft_cur

        if best_path:
            hard_best = _score_skill(best_path, config, split="valid_seen")
            soft_best = _soft_score(best_path, config)
            best_score = weight * hard_best + (1 - weight) * soft_best

    # Decision logic
    if candidate_score > current_score and candidate_score > best_score:
        decision = "accept_new_best"
    elif candidate_score > current_score:
        decision = "accept"
    else:
        decision = "reject"

    return {
        "decision": decision,
        "score": candidate_score,
        "current_score": current_score,
        "best_score": best_score,
    }


def _score_skill(skill_path: Path | None, config: dict, split: str = "valid_seen") -> float:
    """Score a skill document on the given split."""
    if skill_path is None or not skill_path.exists():
        return 0.0

    from skillopt.envs import get_adapter

    adapter = get_adapter(config.get("env.name", ""), config)
    split_dir = config.get("env.split_dir", "")
    skill_content = skill_path.read_text()
    model_cfg = get_section(config, "model")

    items = _load_split(split_dir, split)
    if not items:
        return 0.0

    total = 0
    correct = 0
    for item in items:
        result = adapter.evaluate(item, skill_content, model_cfg)
        total += 1
        if result.get("correct", False):
            correct += 1

    return correct / total if total > 0 else 0.0


def _soft_score(skill_path: Path | None, config: dict) -> float:
    """Compute a partial-credit score."""
    # Placeholder for soft scoring logic
    return _score_skill(skill_path, config)


def _load_split(split_dir: str, split: str) -> list[dict]:
    """Load items from a split directory."""
    split_map = {
        "train": "train",
        "valid_seen": "val",
        "valid_unseen": "test",
    }
    folder = split_map.get(split, split)
    items_path = Path(split_dir) / folder / "items.json"
    if not items_path.exists():
        return []
    with open(items_path) as f:
        return json.load(f)
