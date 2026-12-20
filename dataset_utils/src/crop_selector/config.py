"""Configuration loading for the crop_selector pipeline.

Loads and merges YAML configs from the configs/ directory.
All stages share a single merged config dict; each stage reads its own section.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*."""
    merged = dict(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def load_config(*extra_paths: str | Path) -> dict[str, Any]:
    """Load the default config then merge any extra YAML paths on top."""
    cfg: dict[str, Any] = {}
    # Always start with defaults for each section
    for name in ("default", "proposals", "llm", "ranking", "diversity", "eval", "verification"):
        p = _CONFIG_DIR / f"{name}.yaml"
        if p.exists():
            cfg = _deep_merge(cfg, load_yaml(p))
    for p in extra_paths:
        cfg = _deep_merge(cfg, load_yaml(p))
    return cfg


def resolve_path(rel: str | Path) -> Path:
    """Resolve a path relative to the repo root."""
    p = Path(rel)
    if p.is_absolute():
        return p
    return _REPO_ROOT / p


def get_repo_root() -> Path:
    return _REPO_ROOT


def get_api_key(cfg: dict[str, Any]) -> str:
    """Resolve an API key for remote OpenAI-compatible providers."""
    llm_cfg = cfg.get("llm", {})
    env_vars = [llm_cfg.get("api_key_env", "LLM_API_KEY"), "LLM_API_KEY", "OPENAI_API_KEY"]
    for env_var in env_vars:
        key = os.environ.get(env_var, "")
        if key:
            return key
    key_file = llm_cfg.get("api_key_file", "api_key.json")
    key_path = resolve_path(key_file)
    if key_path.exists():
        import json
        with open(key_path) as f:
            data = json.load(f)
        fields = [
            llm_cfg.get("api_key_json_field", "api_key"),
            "api_key",
            "openai_key",
        ]
        for field in fields:
            value = data.get(field, "")
            if value:
                return value
    return ""


def get_llm_client_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build client kwargs for the configured OpenAI-compatible SDK backend."""
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "ollama")
    if provider == "ollama":
        return {
            "base_url": llm_cfg.get("base_url", "http://localhost:11434/v1"),
            "api_key": llm_cfg.get("api_key", "ollama"),
        }

    api_key = get_api_key(cfg)
    if not api_key:
        raise RuntimeError("No API key found for non-ollama llm provider")

    kwargs: dict[str, Any] = {"api_key": api_key}
    base_url = llm_cfg.get("base_url")
    if base_url:
        kwargs["base_url"] = base_url
    return kwargs
