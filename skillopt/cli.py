"""CLI entry points for train and eval commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def train_main() -> None:
    """Main entry point for training."""
    parser = argparse.ArgumentParser(description="Train a skill document using SkillOpt")
    parser.add_argument("--config", required=True, help="Path to benchmark config YAML")
    parser.add_argument("--split_dir", help="Path to data split directory")
    parser.add_argument("--optimizer_model", help="Optimizer model deployment name")
    parser.add_argument("--target_model", help="Target model deployment name")
    parser.add_argument("--num_epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, help="Rollout batch size")
    parser.add_argument("--out_root", help="Output directory")
    parser.add_argument("--cfg-options", nargs="*", help="Config overrides (key=value)")
    args = parser.parse_args()

    from skillopt.config import load_config

    overrides = {}
    if args.cfg_options:
        for opt in args.cfg_options:
            if "=" in opt:
                k, v = opt.split("=", 1)
                overrides[k] = v

    config = load_config(args.config, overrides)

    # Apply CLI overrides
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

    from skillopt.engine.trainer import ReflACTTrainer

    trainer = ReflACTTrainer(config)
    best_path = trainer.train()
    print(f"\nTraining complete. Best skill: {best_path}")


def eval_main() -> None:
    """Main entry point for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a skill document")
    parser.add_argument("--config", required=True, help="Path to benchmark config YAML")
    parser.add_argument("--skill", required=True, help="Path to skill document")
    parser.add_argument("--split", default="valid_unseen", help="Split to evaluate on")
    parser.add_argument("--split_dir", help="Path to data split directory")
    parser.add_argument("--cfg-options", nargs="*", help="Config overrides")
    args = parser.parse_args()

    from skillopt.config import load_config

    overrides = {}
    if args.cfg_options:
        for opt in args.cfg_options:
            if "=" in opt:
                k, v = opt.split("=", 1)
                overrides[k] = v

    config = load_config(args.config, overrides)

    if args.split_dir:
        config["env.split_dir"] = args.split_dir

    from skillopt.scripts.eval_only import run_eval

    run_eval(config, Path(args.skill), split=args.split)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        eval_main()
    else:
        train_main()
