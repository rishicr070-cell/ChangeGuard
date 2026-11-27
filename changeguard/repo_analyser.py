"""Open a local Git repository or clone a public Git URL into project storage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import REPOSITORIES_DIR
from .utils import ChangeGuardError, run_command, stable_id


@dataclass(frozen=True)
class Repository:
    path: Path
    source: str
    cloned: bool


def is_git_url(value: str) -> bool:
    return value.startswith(("https://", "http://", "git@")) or value.endswith(".git")


def _clone_name(url: str) -> str:
    stem = re.sub(r"\.git$", "", url.rstrip("/").split("/")[-1])
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", stem) or "repository"
    return f"{safe_stem}-{stable_id(url)}"


def open_repository(repo: str) -> Repository:
    """Return a local repository, cloning a remote URL only when needed."""
    if is_git_url(repo):
        destination = REPOSITORIES_DIR / _clone_name(repo)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            run_command(["git", "clone", "--", repo, str(destination)])
            return Repository(destination.resolve(), repo, cloned=True)
        _assert_git_repository(destination)
        return Repository(destination.resolve(), repo, cloned=False)

    path = Path(repo).expanduser().resolve()
    if not path.exists() or not path.is_dir():
        raise ChangeGuardError(f"Repository path does not exist or is not a directory: {path}")
    _assert_git_repository(path)
    return Repository(path, str(path), cloned=False)


def _assert_git_repository(path: Path) -> None:
    result = run_command(["git", "rev-parse", "--is-inside-work-tree"], cwd=path).strip()
    if result != "true":
        raise ChangeGuardError(f"Not a Git working tree: {path}")

