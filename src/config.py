"""Load the central YAML configuration.

Usage
-----
>>> from src.config import load_config, resolve_path
>>> cfg = load_config()
>>> data_path = resolve_path(cfg["data"]["raw_path"])

The config file location can be overridden with the ``FRAUD_CONFIG``
environment variable, which is how the Docker image and the tests point the
same code at different settings.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from src.exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

_REQUIRED_SECTIONS = (
    "project", "data", "split", "features", "model", "threshold",
    "business_costs", "walk_forward", "validation", "monitoring", "paths",
)


def resolve_path(path: str | os.PathLike) -> Path:
    """Return an absolute path; relative paths are anchored at the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Read and sanity-check the configuration.

    Raises:
        ConfigError: file missing, not valid YAML, or a section is absent.
    """
    config_path = Path(path or os.environ.get("FRAUD_CONFIG") or DEFAULT_CONFIG_PATH)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Configuration file is not valid YAML: {exc}") from exc

    if not isinstance(config, dict):
        raise ConfigError("Configuration file must contain a mapping at the top level.")

    missing = [section for section in _REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ConfigError(f"Configuration is missing sections: {missing}")

    active = config["features"]["active_set"]
    if active not in config["features"]["sets"]:
        raise ConfigError(
            f"features.active_set={active!r} is not defined under features.sets"
        )
    if config["split"]["train_end_step"] >= config["split"]["val_end_step"]:
        raise ConfigError("split.train_end_step must be smaller than split.val_end_step")

    return config


def numeric_features(config: dict[str, Any]) -> list[str]:
    """Numeric model features for the active feature set."""
    return list(config["features"]["sets"][config["features"]["active_set"]])


def categorical_features(config: dict[str, Any]) -> list[str]:
    return list(config["features"]["categorical"])
