"""Provider presets and user settings for Verity.

The app is provider-agnostic: the answer model, embeddings and web search can
each use a different provider, including OpenAI-compatible gateways such as
OpenRouter, Groq, Mistral, DeepSeek, xAI, Together, Ollama or any custom URL.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

DEFAULT_DB_URL = "sqlite:///data/verity.sqlite"
DEFAULT_DOC_URL = "https://arxiv.org/pdf/2307.09288.pdf"
GOOGLE_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# ---------------------------------------------------------------------------
# Answer model (LLM) providers
# ---------------------------------------------------------------------------
LLM_PROVIDERS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "env": ("OPENROUTER_API_KEY",),
        "default_model": "nvidia/nemotron-3.5-super-vl:free",
        "models": [
            "nvidia/nemotron-3.5-super-vl:free",
            "openai/gpt-6.2-sol",
            "anthropic/claude-sonnet-5-6",
            "google/gemini-3.8-flash",
            "meta-llama/llama-3.3-70b-instruct",
        ],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "env": ("OPENAI_API_KEY",),
        "default_model": "gpt-6.2-sol",
        "models": ["gpt-6.2-sol", "gpt-6.3-astra", "gpt-6.1-terra", "gpt-6-luna"],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "anthropic": {
        "label": "Anthropic (Claude)",
        "base_url": "",
        "env": ("ANTHROPIC_API_KEY",),
        "default_model": "claude-sonnet-5-6",
        "models": [
            "claude-sonnet-5-6",
            "claude-opus-5-6",
            "claude-haiku-5-5",
            "claude-fable-5-2",
        ],
        "compat": "anthropic",
        "requires_key": True,
        "requires_base_url": False,
    },
    "google": {
        "label": "Google Gemini",
        "base_url": GOOGLE_OPENAI_BASE_URL,
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "default_model": "gemini-3.8-flash",
        "models": [
            "gemini-3.8-flash",
            "gemini-4-neon",
            "gemini-4-argon",
            "gemini-4-hydrogen",
            "gemini-4-carbon",
        ],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "env": ("GROQ_API_KEY",),
        "default_model": "openai/gpt-oss-120b",
        "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "mistral": {
        "label": "Mistral AI",
        "base_url": "https://api.mistral.ai/v1",
        "env": ("MISTRAL_API_KEY",),
        "default_model": "mistral-large-latest",
        "models": [
            "mistral-large-latest",
            "mistral-medium-latest",
            "mistral-small-latest",
            "codestral-latest",
        ],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "env": ("DEEPSEEK_API_KEY",),
        "default_model": "deepseek-flash",
        "models": ["deepseek-flash", "deepseek-v4-pro"],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "xai": {
        "label": "xAI (Grok)",
        "base_url": "https://api.x.ai/v1",
        "env": ("XAI_API_KEY",),
        "default_model": "grok-4.7",
        "models": ["grok-4.7"],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "together": {
        "label": "Together AI",
        "base_url": "https://api.together.ai/v1",
        "env": ("TOGETHER_API_KEY",),
        "default_model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "models": [
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "MiniMaxAI/MiniMax-M3.1-Flash",
        ],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "ollama": {
        "label": "Ollama (local / cloud)",
        "base_url": "http://localhost:11434/v1",
        "env": ("OLLAMA_API_KEY",),
        "default_model": "llama3.2",
        "models": ["llama3.2", "qwen3", "gemma3"],
        "compat": "openai",
        "requires_key": False,
        "requires_base_url": False,
    },
    "custom": {
        "label": "Custom OpenAI-compatible",
        "base_url": "",
        "env": ("CUSTOM_API_KEY",),
        "default_model": "",
        "models": [],
        "compat": "openai",
        "requires_key": False,
        "requires_base_url": True,
    },
}

# ---------------------------------------------------------------------------
# Embedding providers
# ---------------------------------------------------------------------------
EMBED_PROVIDERS: dict[str, dict[str, Any]] = {
    "local": {
        "label": "Built-in (offline, no API)",
        "base_url": "",
        "env": (),
        "default_model": "hash-768",
        "models": ["hash-768"],
        "compat": "local",
        "requires_key": False,
        "requires_base_url": False,
        "requires_model": False,
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "env": ("OPENAI_API_KEY",),
        "default_model": "text-embedding-3-small",
        "models": ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "google": {
        "label": "Google Gemini",
        "base_url": GOOGLE_OPENAI_BASE_URL,
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "default_model": "gemini-embedding-001",
        "models": ["gemini-embedding-001", "gemini-embedding-2"],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "env": ("OPENROUTER_API_KEY",),
        "default_model": "openai/text-embedding-3-small",
        "models": [
            "openai/text-embedding-3-small",
            "openai/text-embedding-3-large",
            "qwen/qwen3-embedding-8b",
        ],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "mistral": {
        "label": "Mistral AI",
        "base_url": "https://api.mistral.ai/v1",
        "env": ("MISTRAL_API_KEY",),
        "default_model": "mistral-embed",
        "models": ["mistral-embed"],
        "compat": "openai",
        "requires_key": True,
        "requires_base_url": False,
    },
    "ollama": {
        "label": "Ollama (local / cloud)",
        "base_url": "http://localhost:11434/v1",
        "env": ("OLLAMA_API_KEY",),
        "default_model": "nomic-embed-text",
        "models": ["nomic-embed-text", "mxbai-embed-large"],
        "compat": "openai",
        "requires_key": False,
        "requires_base_url": False,
    },
    "custom": {
        "label": "Custom OpenAI-compatible",
        "base_url": "",
        "env": ("CUSTOM_API_KEY",),
        "default_model": "",
        "models": [],
        "compat": "openai",
        "requires_key": False,
        "requires_base_url": True,
    },
}

# ---------------------------------------------------------------------------
# Web search providers (the corrective recovery step)
# ---------------------------------------------------------------------------
SEARCH_PROVIDERS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "label": "OpenRouter Web Search",
        "base_url": "https://openrouter.ai/api/v1",
        "env": ("OPENROUTER_API_KEY",),
        "default_model": "openai/gpt-6.2-sol",
        "models": [
            "openai/gpt-6.2-sol",
            "anthropic/claude-sonnet-5-6",
            "google/gemini-3.8-flash",
            "nvidia/nemotron-3.5-super-vl:free",
        ],
        "compat": "openrouter_web",
        "requires_key": True,
        "requires_base_url": False,
        "requires_model": True,
    },
    "tavily": {
        "label": "Tavily (API key optional)",
        "base_url": "https://api.tavily.com",
        "env": ("TAVILY_API_KEY",),
        "default_model": "",
        "models": [],
        "compat": "tavily",
        "requires_key": False,
        "requires_base_url": False,
        "requires_model": False,
    },
    "duckduckgo": {
        "label": "DuckDuckGo (no API key, best effort)",
        "base_url": "https://lite.duckduckgo.com",
        "env": (),
        "default_model": "",
        "models": [],
        "compat": "duckduckgo",
        "requires_key": False,
        "requires_base_url": False,
        "requires_model": False,
    },
    "off": {
        "label": "Off (local evidence only)",
        "base_url": "",
        "env": (),
        "default_model": "",
        "models": [],
        "compat": "off",
        "requires_key": False,
        "requires_base_url": False,
        "requires_model": False,
    },
}

ALL_PROVIDER_IDS: tuple[str, ...] = tuple(
    sorted(set(LLM_PROVIDERS) | set(EMBED_PROVIDERS) | set(SEARCH_PROVIDERS))
)


def read_secret(name: str) -> str:
    """Read a value from Streamlit secrets, then from the environment."""
    try:  # Streamlit is optional for core tests.
        import streamlit as st

        try:
            if name in st.secrets:
                value = str(st.secrets[name]).strip()
                if value:
                    return value
        except Exception:
            pass
    except Exception:
        pass
    return (os.getenv(name) or "").strip()


def env_key_for(provider_id: str, presets: dict[str, dict[str, Any]]) -> str:
    preset = presets.get(provider_id) or {}
    for env_name in preset.get("env", ()):
        value = read_secret(env_name)
        if value:
            return value
    return ""


def load_default_keys() -> dict[str, str]:
    """Collect provider API keys from Streamlit secrets and env vars."""
    presets = {**LLM_PROVIDERS, **EMBED_PROVIDERS, **SEARCH_PROVIDERS}
    keys: dict[str, str] = {}
    for provider_id in ALL_PROVIDER_IDS:
        key = env_key_for(provider_id, presets)
        if key:
            keys[provider_id] = key
    return keys


def default_workspace() -> str:
    return read_secret("VERITY_WORKSPACE") or "default"


def default_doc_url() -> str:
    return read_secret("DEFAULT_DOC_URL") or DEFAULT_DOC_URL


@dataclass
class Settings:
    """All runtime settings for one workspace."""

    llm_provider: str = "openrouter"
    llm_model: str = ""
    llm_key: str = ""
    llm_base_url: str = ""

    embed_provider: str = "local"
    embed_model: str = ""
    embed_key: str = ""
    embed_base_url: str = ""

    search_provider: str = "openrouter"
    search_model: str = ""
    search_key: str = ""
    search_base_url: str = ""

    db_url: str = DEFAULT_DB_URL
    workspace: str = field(default_factory=default_workspace)
    top_k: int = 4
    search_max_results: int = 3

    # -- resolved helpers ---------------------------------------------------
    def _presets(self, role: str) -> dict[str, dict[str, Any]]:
        return {
            "llm": LLM_PROVIDERS,
            "embed": EMBED_PROVIDERS,
            "search": SEARCH_PROVIDERS,
        }[role]

    def provider_preset(self, role: str) -> dict[str, Any]:
        presets = self._presets(role)
        provider = self.provider_id(role)
        return presets[provider]

    def provider_id(self, role: str) -> str:
        presets = self._presets(role)
        fallback = {"llm": "openrouter", "embed": "local", "search": "openrouter"}[role]
        provider = getattr(self, f"{role}_provider")
        return provider if provider in presets else fallback

    def provider_label(self, role: str) -> str:
        return str(self.provider_preset(role).get("label", self.provider_id(role)))

    def effective_model(self, role: str) -> str:
        preset = self.provider_preset(role)
        if not preset.get("requires_model", True):
            return str(preset.get("default_model", ""))
        model = (getattr(self, f"{role}_model") or "").strip()
        return model or str(preset.get("default_model", ""))

    def effective_base_url(self, role: str) -> str:
        base_url = (getattr(self, f"{role}_base_url") or "").strip()
        return base_url or str(self.provider_preset(role).get("base_url", ""))

    def effective_key(self, role: str) -> str:
        return (getattr(self, f"{role}_key") or "").strip()

    # Convenience aliases
    def effective_llm_model(self) -> str:
        return self.effective_model("llm")

    def effective_llm_base_url(self) -> str:
        return self.effective_base_url("llm")

    def effective_embed_model(self) -> str:
        return self.effective_model("embed")

    def effective_embed_base_url(self) -> str:
        return self.effective_base_url("embed")

    def effective_search_model(self) -> str:
        return self.effective_model("search")

    def effective_search_base_url(self) -> str:
        return self.effective_base_url("search")

    @property
    def embedding_signature(self) -> str:
        """Identifies the vector space of the configured embedder."""
        return f"{self.provider_id('embed')}:{self.effective_model('embed')}"

    def missing_settings(self, roles: tuple[str, ...] = ("llm", "embed", "search")) -> list[str]:
        """Return human-readable problems that block the given roles."""
        problems: list[str] = []
        role_names = {"llm": "answer model", "embed": "embedding model", "search": "web search"}
        for role in roles:
            preset = self.provider_preset(role)
            label = preset.get("label", role)
            if preset.get("requires_model", True) and not self.effective_model(role):
                problems.append(f"Choose a model for the {role_names[role]} ({label}).")
            if preset.get("requires_base_url") and not self.effective_base_url(role):
                problems.append(f"Add a base URL for the {role_names[role]} ({label}).")
            if preset.get("requires_key") and not self.effective_key(role):
                problems.append(f"Add an API key for {label} ({role_names[role]}).")
        return problems

    def is_ready(self, roles: tuple[str, ...] = ("llm", "embed", "search")) -> bool:
        return not self.missing_settings(roles)
