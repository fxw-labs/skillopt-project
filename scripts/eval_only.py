#!/usr/bin/env python3
"""Evaluate a skill document without training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from skillopt.config import load_config, get_section
from skillopt.envs import get_adapter
from skillopt.optimizer.skill import read_skill


def run_eval(config: dict, skill_path: Path, split: str = "valid_unseen") -> dict:
    """Run evaluation and return results."""
    split_dir = config.get("env.split_dir", "")
    items_path = Path(split_dir) / _split_folder(split) / "items.json"

    if not items_path.exists():
        print(f"Split not found: {items_path}")
        return {"error": "split not found"}

    with open(items_path) as f:
        items = json.load(f)

    eval_num = config.get(f"evaluation.{'test' if split == 'valid_unseen' else 'sel'}_env_num", 0)
    if eval_num > 0:
        items = items[:eval_num]

    adapter = get_adapter(config.get("env.name", ""), config)
    skill_content = read_skill(skill_path)
    model_cfg = get_section(config, "model")

    total = 0
    correct = 0
    for item in items:
        result = adapter.evaluate(item, skill_content, model_cfg)
        total += 1
        if result.get("correct", False):
            correct += 1

    score = correct / total if total > 0 else 0
    print(f"Split: {split} | Items: {total} | Correct: {correct} | Score: {score:.4f}")

    return {"split": split, "total": total, "correct": correct, "score": score}


def _split_folder(split: str) -> str:
    return {"train": "train", "valid_seen": "val", "valid_unseen": "test"}.get(split, split)


def main() -> None:
    parser = argparse.ArgumentParser(description="SkillOpt Evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--skill", required=True)
    parser.add_argument("--split", default="valid_unseen")
    parser.add_argument("--split_dir")
    parser.add_argument("--cfg-options", nargs="*")
    args = parser.parse_args()

    overrides = {}
    if args.cfg_options:
        for opt in args.cfg_options:
            if "=" in opt:
                k, v = opt.split("=", 1)
                overrides[k] = v

    config = load_config(args.config, overrides)
    if args.split_dir:
        config["env.split_dir"] = args.split_dir

    run_eval(config, Path(args.skill), args.split)


if __name__ == "__main__":
    main()
