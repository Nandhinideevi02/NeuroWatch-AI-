"""
Configuration loader for NeuroWatch AI.

This module is a FULL implementation (not a stub). It is responsible for:
    - Locating the project root reliably, regardless of the current working
      directory the script/notebook was launched from.
    - Loading config/config.yaml as the single source of truth.
    - Providing simple, dotted-path access to nested configuration values.
    - Resolving relative paths from `config.paths.*` into absolute paths.

Design notes:
    - This module deliberately does NOT know anything about DementiaNet's
      column names. `get_config()["dataset"]["column_mapping"]` may be None
      until Stage 3 populates it — callers that need it must check and raise
      a clear error themselves (see src/data/dataset_loader.py, which is a
      pending-implementation stub as of Stage 2).
    - No values are cached mutably across calls in a way that would hide
      config edits during development; a lightweight in-process cache is used
      but can be bypassed with `reload=True`.

Example:
    >>> from src.utils.config_loader import get_config, resolve_path
    >>> cfg = get_config()
    >>> cfg["whisper"]["model_size"]
    'base'
    >>> resolve_path("data_raw")
    PosixPath('/abs/path/to/NeuroWatch-AI/data/raw')
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Optional

import yaml

_CONFIG_FILENAME = "config.yaml"
_CONFIG_SUBDIR = "config"


def find_project_root(start: Optional[Path] = None) -> Path:
    """
    Walk upward from `start` (default: this file's location) until a
    directory containing `config/config.yaml` is found.

    Raises:
        FileNotFoundError: if no project root can be located.
    """
    current = (start or Path(__file__).resolve()).parent
    for candidate in [current, *current.parents]:
        if (candidate / _CONFIG_SUBDIR / _CONFIG_FILENAME).is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate NeuroWatch AI project root "
        f"(looked for '{_CONFIG_SUBDIR}/{_CONFIG_FILENAME}' in every parent "
        f"directory starting from {current})."
    )


@functools.lru_cache(maxsize=1)
def _load_config_cached(config_path_str: str) -> dict:
    config_path = Path(config_path_str)
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file at {config_path} did not parse to a dict.")
    return data


def get_config(reload: bool = False) -> dict:
    """
    Load and return the full configuration dictionary from
    <project_root>/config/config.yaml.

    Args:
        reload: if True, bypass the in-process cache and re-read the file
            from disk (useful in notebooks after editing the YAML).

    Returns:
        The parsed configuration as a plain dict.
    """
    root = find_project_root()
    config_path = root / _CONFIG_SUBDIR / _CONFIG_FILENAME
    if reload:
        _load_config_cached.cache_clear()
    return _load_config_cached(str(config_path))


def get_value(dotted_key: str, default: Any = None, reload: bool = False) -> Any:
    """
    Fetch a nested config value using dot notation.

    Example:
        >>> get_value("modeling.xgboost.max_depth")
        4
        >>> get_value("dataset.column_mapping.label_column", default=None)
        None
    """
    cfg = get_config(reload=reload)
    node: Any = cfg
    for part in dotted_key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def resolve_path(path_key: str, reload: bool = False) -> Path:
    """
    Resolve one of the entries under `config.paths.*` to an absolute Path,
    rooted at the project root. Creates the directory if it does not exist
    (safe for output-style directories; data directories are expected to
    already exist from the Stage 2 scaffold).

    Args:
        path_key: key name under the `paths` block, e.g. "data_raw",
            "outputs_figures", "models_dir".

    Raises:
        KeyError: if `path_key` is not defined under `paths` in config.yaml.
    """
    cfg = get_config(reload=reload)
    paths_block = cfg.get("paths", {})
    if path_key not in paths_block:
        raise KeyError(
            f"'{path_key}' is not defined under `paths:` in config/config.yaml. "
            f"Available keys: {sorted(paths_block.keys())}"
        )
    root = find_project_root()
    resolved = (root / paths_block[path_key]).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def get_disclaimer() -> str:
    """Convenience accessor for the medical/research disclaimer string."""
    return get_value("project.disclaimer", default=(
        "NeuroWatch AI is a research prototype for preliminary cognitive-decline "
        "screening based on speech characteristics. It is not a medical "
        "diagnostic system and should not replace evaluation by a qualified "
        "healthcare professional."
    ))
