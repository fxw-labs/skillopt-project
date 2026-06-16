#!/usr/bin/env python3
"""Train a skill document using SkillOpt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from skillopt.config import load_config
from skillopt.engine.trainer import ReflACTTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="SkillOpt Training")
    parser.add_argument("--config", required=True, help="Benchmark config YAML")
    parser.add_argument("--split_dir", help="Data split directory")
    parser.add_argument("--optimizer_model", help="Optimizer model name")
    parser.add_argument("--target_model", help="Target model name")
    parser.add_argument("--num_epochs", type=int, help="Training epochs")
    parser.add_argument("--batch_size", type=int, help="Batch size")
    parser.add_argument("--out_root", help="Output directory")
    parser.add_argument("--azure_openai_endpoint", help="Azure OpenAI endpoint")
    parser.add_argument("--lr_scheduler", help="LR scheduler type")
    parser.add_argument("--dry-run", action="store_true", help="Simulate full pipeline without API calls")
    parser.add_argument("--cfg-options", nargs="*", help="Config overrides (key=value)")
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
    if args.optimizer_model:
        config["model.optimizer"] = args.optimizer_model
    if args.target_model:
        config["model.target"] = args.target_model
    if args.num_epochs:
        config["train.num_epochs"] = args.num_epochs
    if args.batch_size:
        config["train.batch_size"] = args.batch_size
    if args.out_root:
        config["env.out_root"] = args.out_root
    if args.azure_openai_endpoint:
        config["model.azure_openai_endpoint"] = args.azure_openai_endpoint
    if args.lr_scheduler:
        config["optimizer.lr_scheduler"] = args.lr_scheduler
    if args.dry_run:
        config["dry_run"] = True

    trainer = ReflACTTrainer(config)
    best_path = trainer.train()
    print(f"\nTraining complete. Best skill: {best_path}")


if __name__ == "__main__":
    main()
