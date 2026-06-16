"""ReflACTTrainer — the core training loop.

Each epoch runs optimization steps over rollout batches, then performs
epoch-boundary slow-update and meta-skill stages.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from skillopt.config import get_section, env_or_config
from skillopt.gradient.reflect import run_minibatch_reflect
from skillopt.gradient.aggregate import merge_patches
from skillopt.optimizer.clip import rank_and_select
from skillopt.optimizer.skill import apply_edit, read_skill, write_skill
from skillopt.optimizer.slow_update import run_slow_update, inject_empty_slow_update_field
from skillopt.optimizer.meta_skill import run_meta_skill, format_meta_skill_context
from skillopt.evaluation.gate import evaluate_gate


class ReflACTTrainer:
    """Orchestrates the full SkillOpt training loop."""

    def __init__(self, config: dict):
        self.config = config
        self.model_cfg = get_section(config, "model")
        self.train_cfg = get_section(config, "train")
        self.gradient_cfg = get_section(config, "gradient")
        self.optimizer_cfg = get_section(config, "optimizer")
        self.eval_cfg = get_section(config, "evaluation")
        self.env_cfg = get_section(config, "env")

        self.num_epochs = self.train_cfg.get("num_epochs", 4)
        self.batch_size = self.train_cfg.get("batch_size", 40)
        self.out_root = Path(self.env_cfg.get("out_root", "outputs"))
        self.out_root.mkdir(parents=True, exist_ok=True)

        self.skill_path: Path | None = None
        self.best_skill_path: Path | None = None
        self.history: list[dict] = []
        self.runtime_state: dict[str, Any] = {}
        self.meta_skill_memory: str = ""
        self.dry_run: bool = config.get("dry_run", False)

    def train(self) -> Path:
        """Run the full training loop. Returns path to best_skill.md."""
        self._load_or_init_state()

        for epoch in range(self.runtime_state.get("next_epoch", 0), self.num_epochs):
            self._run_epoch(epoch)

            if epoch >= 1:
                self._run_slow_update(epoch)
                self._run_meta_skill(epoch)

            self.runtime_state["next_epoch"] = epoch + 1
            self._save_state()

        self._run_final_eval()
        return self.best_skill_path or self.skill_path

    def _run_epoch(self, epoch: int) -> None:
        """Run one training epoch."""
        split_dir = self.env_cfg.get("split_dir", "")
        items = self._load_train_items(split_dir)
        batch_size = self.batch_size
        lr = self._get_learning_rate(epoch)

        for step_idx in range(self.runtime_state.get("next_step", 0), len(items) // batch_size):
            batch = items[step_idx * batch_size : (step_idx + 1) * batch_size]
            step_result = self._run_step(epoch, step_idx, batch, lr)
            self.history.append(step_result)

            self.runtime_state["next_step"] = step_idx + 1
            self._save_state()

        self.runtime_state["next_step"] = 0

    def _run_step(self, epoch: int, step: int, batch: list, lr: int) -> dict:
        """Run one optimization step: rollout → reflect → aggregate → select → update → gate."""
        if self.dry_run:
            return self._run_step_dry(epoch, step, batch, lr)

        # 1. Rollout
        trajectories = self._rollout(batch)

        # 2. Reflect
        patches = run_minibatch_reflect(
            trajectories=trajectories,
            skill_content=read_skill(self.skill_path),
            model_cfg=self.model_cfg,
            gradient_cfg=self.gradient_cfg,
            meta_skill_context=self.meta_skill_memory,
        )

        # 3. Aggregate
        merged = merge_patches(patches, batch_size=self.gradient_cfg.get("merge_batch_size", 8))

        # 4. Select
        selected = rank_and_select(merged, learning_rate=lr)

        # 5. Update
        current = read_skill(self.skill_path)
        candidate = apply_edit(current, selected, mode=self.optimizer_cfg.get("skill_update_mode", "patch"))

        candidate_path = self.out_root / "skills" / f"skill_{epoch:04d}_{step:04d}.md"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        write_skill(candidate_path, candidate)

        # 6. Gate
        gate_result = evaluate_gate(
            candidate_path=candidate_path,
            current_path=self.skill_path,
            best_path=self.best_skill_path,
            config=self.config,
        )

        if gate_result["decision"] in ("accept", "accept_new_best"):
            self.skill_path = candidate_path
            if gate_result["decision"] == "accept_new_best":
                best_path = self.out_root / "best_skill.md"
                write_skill(best_path, candidate)
                self.best_skill_path = best_path

        return {
            "epoch": epoch,
            "step": step,
            "patches": len(patches),
            "selected": len(selected),
            "gate": gate_result["decision"],
            "score": gate_result.get("score", 0),
        }

    def _run_step_dry(self, epoch: int, step: int, batch: list, lr: int) -> dict:
        """Dry-run step: simulate the full pipeline with mock data."""
        current = read_skill(self.skill_path)

        # Simulate: generate a mock patch
        mock_patch = {
            "section": "Learned Rules",
            "operation": "add",
            "content": f"- Rule from epoch {epoch} step {step}: answer precisely based on context.",
            "reason": f"Mock improvement for batch {step}",
        }

        # Apply the mock patch
        candidate = apply_edit(current, [mock_patch], mode="patch")

        # Write candidate skill
        candidate_path = self.out_root / "skills" / f"skill_{epoch:04d}_{step:04d}.md"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        write_skill(candidate_path, candidate)

        # Simulate gate: always accept
        decision = "accept_new_best" if step == 0 else "accept"
        self.skill_path = candidate_path
        if decision == "accept_new_best":
            best_path = self.out_root / "best_skill.md"
            write_skill(best_path, candidate)
            self.best_skill_path = best_path

        print(f"  [dry-run] epoch={epoch} step={step} batch={len(batch)} lr={lr} "
              f"patches=1 selected=1 gate={decision}")

        return {
            "epoch": epoch,
            "step": step,
            "patches": 1,
            "selected": 1,
            "gate": decision,
            "score": 1.0,
        }

    def _rollout(self, batch: list) -> list[dict]:
        """Rollout the target model on a batch of tasks."""
        from skillopt.envs import get_adapter

        adapter = get_adapter(self.env_cfg.get("name", ""), self.config)
        skill_content = read_skill(self.skill_path)
        return adapter.rollout(batch, skill_content, self.model_cfg)

    def _load_train_items(self, split_dir: str) -> list[dict]:
        """Load training items from split directory."""
        items_path = Path(split_dir) / "train" / "items.json"
        with open(items_path) as f:
            return json.load(f)

    def _get_learning_rate(self, epoch: int) -> int:
        """Get the edit budget (learning rate) for the current epoch."""
        from skillopt.optimizer.scheduler import build_scheduler

        scheduler = build_scheduler(self.optimizer_cfg)
        return scheduler(epoch)

    def _run_slow_update(self, epoch: int) -> None:
        """Run epoch-boundary slow update (momentum)."""
        if not self.optimizer_cfg.get("use_slow_update", True):
            return
        if self.dry_run:
            guidance = f"Dry-run slow update for epoch {epoch}"
        else:
            guidance = run_slow_update(
                epoch=epoch,
                skill_path=self.skill_path,
                config=self.config,
            )
        if guidance:
            content = read_skill(self.skill_path)
            content = _inject_guidance(content, guidance)
            write_skill(self.skill_path, content)

    def _run_meta_skill(self, epoch: int) -> None:
        """Run epoch-boundary meta-skill (optimizer memory)."""
        if not self.optimizer_cfg.get("use_meta_skill", True):
            return
        if self.dry_run:
            self.meta_skill_memory = f"Dry-run meta-skill memory from epoch {epoch}"
        else:
            self.meta_skill_memory = run_meta_skill(
                epoch=epoch,
                history=self.history,
                config=self.config,
            )

    def _run_final_eval(self) -> None:
        """Run final test evaluation if configured."""
        if not self.eval_cfg.get("eval_test", True):
            return
        if self.dry_run:
            print("[dry-run] Skipping final evaluation")
            return
        best = self.best_skill_path or self.skill_path
        if best:
            from skillopt.scripts.eval_only import run_eval

            run_eval(self.config, best, split="valid_unseen")

    def _load_or_init_state(self) -> None:
        """Load checkpoint state or initialize fresh."""
        state_path = self.out_root / "runtime_state.json"
        if state_path.exists():
            with open(state_path) as f:
                self.runtime_state = json.load(f)
            self.skill_path = Path(self.runtime_state["skill_path"])
            bp = self.runtime_state.get("best_skill_path")
            self.best_skill_path = Path(bp) if bp else None
            with open(self.out_root / "history.json") as f:
                self.history = json.load(f)
            self.meta_skill_memory = self.runtime_state.get("meta_skill_memory", "")
        else:
            init_skill = self.env_cfg.get("skill_init", "")
            if init_skill:
                self.skill_path = Path(init_skill)
            else:
                self.skill_path = self.out_root / "skill_init.md"
                write_skill(self.skill_path, inject_empty_slow_update_field(""))
            self.best_skill_path = None
            self.runtime_state = {"next_epoch": 0, "next_step": 0}

    def _save_state(self) -> None:
        """Persist checkpoint state."""
        self.runtime_state["skill_path"] = str(self.skill_path)
        self.runtime_state["best_skill_path"] = str(self.best_skill_path) if self.best_skill_path else None
        self.runtime_state["meta_skill_memory"] = self.meta_skill_memory

        with open(self.out_root / "runtime_state.json", "w") as f:
            json.dump(self.runtime_state, f, indent=2)
        with open(self.out_root / "history.json", "w") as f:
            json.dump(self.history, f, indent=2)


def _inject_guidance(content: str, guidance: str) -> str:
    """Inject guidance into the protected slow-update region."""
    start = "<!-- SLOW_UPDATE_START -->"
    end = "<!-- SLOW_UPDATE_END -->"
    if start in content and end in content:
        before = content[: content.index(start) + len(start)]
        after = content[content.index(end) :]
        return f"{before}\n{guidance}\n{after}"
    return content
