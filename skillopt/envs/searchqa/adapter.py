"""SearchQA adapter — question answering with web search context."""

from __future__ import annotations

from skillopt.envs._template.adapter import TemplateAdapter


class SearchQAAdapter(TemplateAdapter):
    """SearchQA benchmark adapter.

    Items have: id, question, context, answers.
    The context includes [DOC] tagged passages from web search.
    """

    def _run_task(self, item: dict, skill_content: str, model_cfg: dict) -> list[dict]:
        """Run the target model on a SearchQA item."""
        from skillopt.model import chat_completion

        question = item.get("question", "")
        context = item.get("context", "")

        system_prompt = f"""You are a question answering assistant. Use the following skill document to guide your responses:

{skill_answer_guidance(skill_content)}"""

        user_prompt = f"""Search results:
{context}

Question: {question}

Answer concisely:"""

        response = chat_completion(
            model_cfg=model_cfg,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        return [{"role": "agent", "content": response}]

    def _score_trajectory(self, item: dict, trajectory: list[dict]) -> float:
        """Exact-match scoring for SearchQA."""
        if not trajectory:
            return 0.0

        answer = trajectory[-1].get("content", "").strip().lower()
        expected = item.get("answers", [])

        if isinstance(expected, str):
            expected = [expected]

        for exp in expected:
            if exp.strip().lower() == answer:
                return 1.0

        # Partial match
        for exp in expected:
            if exp.strip().lower() in answer:
                return 0.5

        return 0.0


def skill_answer_guidance(skill_content: str) -> str:
    """Extract answer guidance from skill document."""
    if not skill_content:
        return "Answer the question based on the search results."
    return skill_content
