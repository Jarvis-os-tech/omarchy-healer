"""Configuration loader with NVIDIA NIM -> NVIDIA NIM Fallback(s) -> Heuristic fallback resolution."""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import dotenv_values

log = logging.getLogger(__name__)

DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

# Confirmed working NVIDIA NIM fallback models (require max_tokens=500, temp=0)
DEFAULT_NVIDIA_FALLBACK_MODELS = [
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "poolside/laguna-xs-2.1",
    "nvidia/ising-calibration-1.5-31b",
]

DEFAULT_SEARCH_ENV_PATHS: tuple[Path, ...] = (
    Path.cwd() / ".env",
    Path(__file__).resolve().parents[2] / ".env",
    Path.home() / ".config" / "omarchy-healer" / ".env",
    Path.home() / "Projects" / "Omarchy-AI" / ".env",
    Path.home() / ".env",
)


def _is_placeholder(val: str | None) -> bool:
    if not val:
        return True
    cleaned = val.strip().strip("'").strip('"')
    if not cleaned:
        return True
    lower = cleaned.lower()
    return (
        lower.startswith("your_")
        or lower.endswith("_here")
        or "your-api-endpoint.example" in lower
    )


def load_merged_env(extra_paths: list[Path] | None = None) -> dict[str, str]:
    """Merge .env files (lowest to highest priority) with os.environ taking top precedence."""
    merged: dict[str, str] = {}
    search_paths = list(DEFAULT_SEARCH_ENV_PATHS)
    if extra_paths:
        search_paths = list(extra_paths) + search_paths

    for path in reversed(search_paths):
        try:
            if path.is_file():
                for k, v in dotenv_values(path).items():
                    if v is not None and not _is_placeholder(v):
                        merged[k] = v.strip()
        except OSError:
            continue

    for k, v in os.environ.items():
        if not _is_placeholder(v):
            merged[k] = v.strip()

    return merged


def _first(env: dict[str, str], *keys: str, default: str = "") -> str:
    for key in keys:
        val = env.get(key, "").strip()
        if val and not _is_placeholder(val):
            return val
    return default


def _as_float(env: dict[str, str], key: str, default: float) -> float:
    val = _first(env, key, default="")
    if not val:
        return default
    try:
        return float(val)
    except ValueError:
        log.warning("Invalid float for %s: %r, using default %s", key, val, default)
        return default


def _as_int(
    env: dict[str, str], key: str, default: int, minimum: int | None = None, maximum: int | None = None
) -> int:
    val = _first(env, key, default="")
    if not val:
        return default
    try:
        parsed = int(val)
    except ValueError:
        log.warning("Invalid int for %s: %r, using default %s", key, val, default)
        return default
    if minimum is not None:
        parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


def _parse_fallback_models(env: dict[str, str]) -> list[str]:
    """Parse comma-separated fallback models from env, falling back to defaults."""
    raw = _first(env, "NVIDIA_NIM_FALLBACK_MODELS", default="")
    if raw:
        models = [m.strip() for m in raw.split(",") if m.strip()]
        return models
    # Use defaults if no env var set
    return DEFAULT_NVIDIA_FALLBACK_MODELS


@dataclass
class HealerConfig:
    # 1. Primary: NVIDIA NIM (OpenAI-compatible)
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = DEFAULT_NVIDIA_MODEL

    # 1b. Fallback: NVIDIA NIM (multiple models)
    nvidia_fallback_models: list[str] = field(default_factory=list)

    # 2. Autonomy & Thresholds
    max_auto_tier: int = 1
    ram_warn_percent: float = 80.0
    ram_crit_percent: float = 90.0
    disk_warn_percent: float = 85.0
    disk_crit_percent: float = 95.0
    psi_some_avg10_warn: float = 10.0
    db_path: Path = field(
        default_factory=lambda: Path.home() / ".local" / "share" / "omarchy-healer" / "incidents.db"
    )
    mcp_config_path: Path = field(
        default_factory=lambda: Path.home() / ".omp" / "agent" / "mcp.json"
    )

    @classmethod
    def from_env(cls, extra_env_paths: list[Path] | None = None) -> HealerConfig:
        env = load_merged_env(extra_env_paths)
        max_auto_tier = _as_int(env, "HEALER_MAX_AUTO_TIER", 1, minimum=0, maximum=2)

        ram_warn = _as_float(env, "HEALER_RAM_WARN_PERCENT", 80.0)
        ram_crit = _as_float(env, "HEALER_RAM_CRIT_PERCENT", 90.0)
        disk_warn = _as_float(env, "HEALER_DISK_WARN_PERCENT", 85.0)
        disk_crit = _as_float(env, "HEALER_DISK_CRIT_PERCENT", 95.0)
        db_raw = _first(env, "HEALER_DB_PATH")
        db_path = Path(db_raw).expanduser() if db_raw else (
            Path.home() / ".local" / "share" / "omarchy-healer" / "incidents.db"
        )
        mcp_raw = _first(env, "HEALER_MCP_CONFIG_PATH")
        mcp_path = Path(mcp_raw).expanduser() if mcp_raw else (
            Path.home() / ".omp" / "agent" / "mcp.json"
        )

        return cls(
            nvidia_api_key=_first(env, "NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY"),
            nvidia_base_url=_first(
                env, "NVIDIA_BASE_URL", default="https://integrate.api.nvidia.com/v1"
            ),
            nvidia_model=_first(env, "HEALER_NVIDIA_MODEL", default=DEFAULT_NVIDIA_MODEL),
            nvidia_fallback_models=_parse_fallback_models(env),
            max_auto_tier=max_auto_tier,
            ram_warn_percent=ram_warn,
            ram_crit_percent=ram_crit,
            disk_warn_percent=disk_warn,
            disk_crit_percent=disk_crit,
            db_path=db_path,
            mcp_config_path=mcp_path,
        )

    def has_nvidia_nim(self) -> bool:
        return bool(self.nvidia_api_key)

    def provider_chain_summary(self) -> list[dict[str, str]]:
        chain = [
            {
                "role": "Primary Triage & Agent (NVIDIA NIM)",
                "provider": "nvidia_nim",
                "configured": "yes" if self.has_nvidia_nim() else "no",
                "detail": f"{self.nvidia_model} ({self.nvidia_base_url})",
            }
        ]
        if self.nvidia_fallback_models:
            for i, model in enumerate(self.nvidia_fallback_models, 1):
                chain.append({
                    "role": f"Fallback {i} (NVIDIA NIM - alt model)",
                    "provider": f"nvidia_nim_fallback_{i}",
                    "configured": "yes",
                    "detail": f"{model} ({self.nvidia_base_url})",
                })
        else:
            chain.append({
                "role": "Fallback 1 (NVIDIA NIM - alt model)",
                "provider": "nvidia_nim_fallback",
                "configured": "no",
                "detail": "Not configured (set NVIDIA_NIM_FALLBACK_MODELS)",
            })
        chain.append({
            "role": "Fallback (Offline Deterministic)",
            "provider": "heuristic",
            "configured": "yes",
            "detail": "Built-in calibrated rule & playbook matcher",
        })
        return chain
