"""LLM factory — loads provider config from LLMConfig.json and returns a LangChain chat model."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parent / "LLMConfig.json"


def _resolve_env(value: Any) -> Any:
    """Replace ${VAR} placeholders with environment variable values."""
    if not isinstance(value, str):
        return value
    return re.sub(
        r"\$\{([^}]+)\}",
        lambda m: os.environ.get(m.group(1), ""),
        value,
    )


def _load_config() -> tuple[str, dict]:
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    active = cfg["active"]
    provider_cfg: dict = cfg["providers"][active]
    resolved = {k: _resolve_env(v) for k, v in provider_cfg.items()}
    return active, resolved


def create_llm():
    """Instantiate and return the active LLM from LLMConfig.json."""
    provider, cfg = _load_config()
    print(f"Creating LLM for provider '{provider}' with config: {cfg}")
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": cfg["model"],
            "temperature": cfg.get("temperature", 0.7),
            "max_tokens": cfg.get("max_tokens", 2048),
        }
        if cfg.get("api_key"):
            kwargs["api_key"] = cfg["api_key"]
        if cfg.get("base_url"):
            kwargs["base_url"] = cfg["base_url"]
        return ChatOpenAI(**kwargs)

    if provider == "claude":
        from langchain_anthropic import ChatAnthropic

        kwargs = {
            "model": cfg["model"],
            "temperature": cfg.get("temperature", 0.7),
            "max_tokens": cfg.get("max_tokens", 2048),
        }
        if cfg.get("api_key"):
            kwargs["api_key"] = cfg["api_key"]
        return ChatAnthropic(**kwargs)

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": cfg["model"],
            "temperature": cfg.get("temperature", 0.7),
            "max_tokens": cfg.get("max_tokens", 2048),
        }
        if cfg.get("api_key"):
            kwargs["google_api_key"] = cfg["api_key"]
        if cfg.get("base_url"):
            kwargs["base_url"] = cfg["base_url"]
        return ChatGoogleGenerativeAI(**kwargs)

    raise ValueError(
        f"Unsupported provider '{provider}'. "
        "Valid values: openai, claude, google"
    )


# Convenience singleton — import `llm` directly if you only need one instance.
llm = create_llm()
