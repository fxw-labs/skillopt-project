"""Environment adapters — per-benchmark rollout and evaluation."""

from __future__ import annotations

from typing import Any


def get_adapter(benchmark_name: str, config: dict) -> Any:
    """Get the environment adapter for a benchmark.

    Args:
        benchmark_name: Name of the benchmark (e.g., 'searchqa').
        config: Full config dict.

    Returns:
        Adapter instance with rollout() and evaluate() methods.
    """
    if benchmark_name == "searchqa":
        from skillopt.envs.searchqa.adapter import SearchQAAdapter
        return SearchQAAdapter(config)
    elif benchmark_name == "docvqa":
        from skillopt.envs.docvqa.adapter import DocVQAAdapter
        return DocVQAAdapter(config)
    else:
        from skillopt.envs._template.adapter import TemplateAdapter
        return TemplateAdapter(config)
