"""Discover Python source files and pytest-style test files."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path

from .config_manager import current_config

IGNORED_PARTS = {".git", ".venv", "venv", "__pycache__", "build", "dist", ".tox", ".mypy_cache"}


def python_files(repo_path: Path) -> list[Path]:
    config = current_config(repo_path).repository
    return sorted(
        path for path in repo_path.rglob("*.py")
        if not any(part in IGNORED_PARTS for part in path.relative_to(repo_path).parts)
        and not excluded(path.relative_to(repo_path).as_posix(), config.exclude_patterns)
    )


def excluded(relative: str, patterns: list[str]) -> bool:
    return any(fnmatch(relative, p) or p.startswith("**/") and fnmatch(relative, p[3:]) for p in patterns)


def under_roots(relative: str, roots: list[str]) -> bool:
    return not roots or any(relative == root.rstrip("/") or relative.startswith(root.rstrip("/") + "/") or root == "." for root in roots)


def is_test_file(path: Path, repo_path: Path, config=None) -> bool:
    relative = path.relative_to(repo_path)
    config = config or current_config(repo_path).repository
    if path.name == "__init__.py":
        return False
    return under_roots(relative.as_posix(), config.test_roots) and (
        any(fnmatch(path.name, pattern) for pattern in config.test_patterns)
        or "tests" in relative.parts
    )


def discover(repo_path: Path) -> tuple[list[str], list[str]]:
    files = python_files(repo_path)
    config = current_config(repo_path).repository
    tests = [str(path.relative_to(repo_path).as_posix()) for path in files if is_test_file(path, repo_path, config)]
    sources = [str(path.relative_to(repo_path).as_posix()) for path in files if not is_test_file(path, repo_path, config) and under_roots(path.relative_to(repo_path).as_posix(), config.source_roots)]
    return sources, tests

