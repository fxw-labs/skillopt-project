"""DocVQA adapter — document visual question answering."""

from __future__ import annotations

from skillopt.envs._template.adapter import TemplateAdapter


class DocVQAAdapter(TemplateAdapter):
    """DocVQA benchmark adapter.

    Items have: id, question, context (document text), answers.
    """

    def _run_task(self, item: dict, skill_content: str, model_cfg: dict) -> list[dict]:
        from skillopt.model import chat_completion

        question = item.get("question", "")
        context = item.get("context", "")

        system_prompt = f"""You are a document question answering assistant. Use the following skill document:

{skill_content if skill_content else 'Answer based on the document content.'}"""

        user_prompt = f"""Document:
{context}

Question: {question}

Answer:"""

        response = chat_completion(
            model_cfg=model_cfg,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        return [{"role": "agent", "content": response}]
