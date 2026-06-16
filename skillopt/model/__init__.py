"""Model backend clients — OpenAI/Azure, Claude, Qwen."""

from __future__ import annotations

import os
from typing import Any


def chat_completion(
    model_cfg: dict,
    messages: list[dict],
    reasoning_effort: str = "medium",
) -> str:
    """Route a chat completion to the appropriate backend.

    Args:
        model_cfg: Model configuration section.
        messages: Chat messages.
        reasoning_effort: Reasoning effort level.

    Returns:
        Assistant response text.
    """
    backend = model_cfg.get("backend", "azure_openai")
    target_backend = model_cfg.get("target_backend", model_cfg.get("optimizer_backend", "openai_chat"))

    if target_backend == "openai_chat" or backend == "azure_openai":
        return _openai_chat(model_cfg, messages, reasoning_effort)
    elif target_backend == "claude_chat":
        return _claude_chat(model_cfg, messages)
    elif target_backend == "qwen_chat":
        return _qwen_chat(model_cfg, messages)
    else:
        return _openai_chat(model_cfg, messages, reasoning_effort)


def _openai_chat(model_cfg: dict, messages: list[dict], reasoning_effort: str) -> str:
    """Azure OpenAI or OpenAI-compatible chat completion."""
    try:
        from openai import AzureOpenAI, OpenAI
    except ImportError:
        raise ImportError("Install openai: pip install openai")

    endpoint = model_cfg.get("azure_openai_endpoint") or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
    api_key = model_cfg.get("azure_openai_api_key") or os.environ.get("AZURE_OPENAI_API_KEY", "")
    auth_mode = model_cfg.get("azure_openai_auth_mode") or os.environ.get("AZURE_OPENAI_AUTH_MODE", "")
    api_version = model_cfg.get("azure_openai_api_version") or os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    model = model_cfg.get("target", model_cfg.get("optimizer", "gpt-5.5"))

    if auth_mode == "openai_compatible":
        client = OpenAI(api_key=api_key, base_url=endpoint)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
        )
    else:
        client = AzureOpenAI(
            api_version=api_version,
            azure_endpoint=endpoint,
            api_key=api_key,
        )
        response = client.chat.completions.create(
            model=model,
            messages=messages,
        )

    return response.choices[0].message.content or ""


def _claude_chat(model_cfg: dict, messages: list[dict]) -> str:
    """Anthropic Claude chat completion."""
    try:
        import anthropic
    except ImportError:
        raise ImportError("Install anthropic: pip install anthropic")

    api_key = model_cfg.get("anthropic_api_key") or os.environ.get("ANTHROPIC_API_KEY", "")
    model = model_cfg.get("target", model_cfg.get("optimizer", "claude-sonnet-4-20250514"))

    client = anthropic.Anthropic(api_key=api_key)

    # Convert messages format
    system_msg = ""
    claude_messages = []
    for msg in messages:
        if msg["role"] == "system":
            system_msg = msg["content"]
        else:
            claude_messages.append(msg)

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system_msg if system_msg else anthropic.NOT_GIVEN,
        messages=claude_messages,
    )

    return response.content[0].text


def _qwen_chat(model_cfg: dict, messages: list[dict]) -> str:
    """Local Qwen (vLLM) chat completion."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Install openai: pip install openai")

    base_url = model_cfg.get("qwen_chat_base_url") or os.environ.get("QWEN_CHAT_BASE_URL", "http://localhost:8000/v1")
    model = model_cfg.get("qwen_chat_model") or os.environ.get("QWEN_CHAT_MODEL", "Qwen/Qwen3.5-4B")

    client = OpenAI(base_url=base_url, api_key="dummy")
    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    return response.choices[0].message.content or ""
