"""
Platform-independent path and directory utilities for NeuroWatch AI.

FULL implementation (not a stub). All path handling in this project goes
through here or through config_loader.resolve_path() — no module should ever
build a path with hard-coded separators ("\\" or "/") or reference an
absolute, user-specific path.

These helpers are thin wrappers around pathlib, kept here so that:
    - There's one obvious place to add validation logic later (e.g. checking
      free disk space before writing large feature caches).
    - Windows/Linux/macOS behave identically, since pathlib.Path handles
      separators natively per-OS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

from src.utils.config_loader import find_project_root

PathLike = Union[str, Path]


def project_root() -> Path:
    """Return the absolute path to the NeuroWatch AI project root."""
    return find_project_root()


def ensure_dir(path: PathLike) -> Path:
    """
    Ensure a directory exists (creating parents as needed) and return it as
    an absolute Path.
    """
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_join(base: PathLike, *parts: str) -> Path:
    """
    Join path components safely, rejecting components that would escape
    `base` via '..' or an absolute path — a small guard against accidental
    (or malicious, e.g. from a filename derived from external metadata)
    path traversal when constructing per-sample file paths.
    """
    base_path = Path(base).resolve()
    result = base_path
    for part in parts:
        if part in ("..", "") or Path(part).is_absolute():
            raise ValueError(f"Unsafe path component rejected: {part!r}")
        result = result / part
    resolved = result.resolve()
    if base_path not in resolved.parents and resolved != base_path:
        raise ValueError(
            f"Resolved path {resolved} escapes base directory {base_path}"
        )
    return resolved


def list_files(directory: PathLike, extensions: Iterable[str]) -> list[Path]:
    """
    List files in `directory` (non-recursive) matching any of the given
    extensions (case-insensitive, without leading dot required — both
    "wav" and ".wav" are accepted).
    """
    directory = Path(directory)
    normalized = {("." + e.lstrip(".")).lower() for e in extensions}
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in normalized
    )


def relative_to_root(path: PathLike) -> Path:
    """Return `path` expressed relative to the project root, for logging/display."""
    p = Path(path).resolve()
    try:
        return p.relative_to(project_root())
    except ValueError:
        return p
