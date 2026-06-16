"""Template adapter — base class for new benchmark environments."""

from __future__ import annotations

from typing import Any

from skillopt.model import chat_completion


class TemplateAdapter:
    """Base adapter for benchmark environments."""

    def __init__(self, config: dict):
        self.config = config

    def rollout(self, batch: list[dict], skill_content: str, model_cfg: dict) -> list[dict]:
        """Run the target model on a batch of tasks.

        Args:
            batch: List of task items.
            skill_content: Current skill document content.
            model_cfg: Model configuration.

        Returns:
            List of trajectory dicts with keys: task, trajectory, score.
        """
        results = []
        for item in batch:
            trajectory = self._run_task(item, skill_content, model_cfg)
            score = self._score_trajectory(item, trajectory)
            results.append({
                "task": item.get("question", item.get("id", "")),
                "trajectory": trajectory,
                "score": score,
                "item": item,
            })
        return results

    def evaluate(self, item: dict, skill_content: str, model_cfg: dict) -> dict:
        """Evaluate a single item.

        Returns:
            Dict with 'correct' (bool) and 'score' (float).
        """
        trajectory = self._run_task(item, skill_content, model_cfg)
        score = self._score_trajectory(item, trajectory)
        return {"correct": score >= 1.0, "score": score}

    def _run_task(self, item: dict, skill_content: str, model_cfg: dict) -> list[dict]:
        """Run the target model on a single task."""
        question = item.get("question", item.get("id", ""))
        context = item.get("context", "")

        system_prompt = f"""You are a helpful assistant. Use the following skill document to guide your responses:

{skill_content}

Answer the question based on the provided context."""

        user_prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

        response = chat_completion(
            model_cfg=model_cfg,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        return [{"role": "agent", "content": response}]

    def _score_trajectory(self, item: dict, trajectory: list[dict]) -> float:
        """Score a trajectory against expected answers."""
        if not trajectory:
            return 0.0

        answer = trajectory[-1].get("content", "").strip().lower()
        expected = item.get("answers", [])

        if isinstance(expected, str):
            expected = [expected]

        for exp in expected:
            if exp.lower() in answer or answer in exp.lower():
                return 1.0

        return 0.0
