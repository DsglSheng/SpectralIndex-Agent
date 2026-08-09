from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    load_dotenv = None


RELEASE_ROOT = Path(__file__).resolve().parents[2]


def _load_release_env() -> None:
    env_path = RELEASE_ROOT / ".env"
    if load_dotenv is not None and env_path.exists():
        load_dotenv(env_path, override=False)


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"\$\{([^}]+)\}", lambda match: os.environ.get(match.group(1), ""), value)
    return value


@dataclass
class OpenAICompatibleChatClient:
    model: str
    api_key: str
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: int = 120

    def __post_init__(self) -> None:
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    async def ainvoke(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        choice = response.choices[0]
        content = choice.message.content or ""
        usage = response.usage.model_dump() if response.usage else None
        return {
            "content": content,
            "usage_metadata": usage,
            "response_metadata": {
                "id": response.id,
                "model": response.model,
                "finish_reason": choice.finish_reason,
            },
        }


def load_model_config(config_path: str | Path, model_index: int = 0) -> dict[str, Any]:
    _load_release_env()
    with Path(config_path).open("r", encoding="utf-8") as f:
        config = _expand_environment(json.load(f))
    models = config.get("models") or []
    if not models:
        raise ValueError(f"No model entries found in config: {config_path}")
    if model_index >= len(models):
        raise IndexError(f"model_index={model_index} is out of range for {config_path}")
    return models[model_index]


def build_chat_model(config_path: str | Path, model_index: int = 0) -> OpenAICompatibleChatClient:
    model_config = load_model_config(config_path, model_index=model_index)
    generate_args = dict(model_config.get("generate_args") or {})
    client_args = dict(model_config.get("client_args") or {})
    return OpenAICompatibleChatClient(
        model=model_config["model_name"],
        api_key=model_config.get("api_key"),
        base_url=client_args.get("base_url"),
        temperature=generate_args.get("temperature", 0.0),
        max_tokens=generate_args.get("max_tokens", 1024),
        timeout=generate_args.get("timeout", 120),
    )


async def ainvoke_text(
    llm: OpenAICompatibleChatClient,
    prompt: str,
    system_prompt: str | None = None,
    timeout: int = 120,
) -> str:
    result = await ainvoke_with_metadata(
        llm,
        prompt=prompt,
        system_prompt=system_prompt,
        timeout=timeout,
    )
    return result["content"]


async def ainvoke_with_metadata(
    llm: OpenAICompatibleChatClient,
    prompt: str,
    system_prompt: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return await asyncio.wait_for(llm.ainvoke(messages), timeout=timeout)
