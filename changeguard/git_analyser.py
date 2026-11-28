"""Read Git metadata without changing the analysed repository."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .utils import ChangeGuardError, run_command


def resolve_commit(repo_path: Path, revision: str = "HEAD") -> str:
    return run_command(["git", "rev-parse", f"{revision}^{{commit}}"], cwd=repo_path).strip()


def commit_details(repo_path: Path, revision: str) -> dict[str, object]:
    sha = resolve_commit(repo_path, revision)
    fields = run_command(
        ["git", "show", "-s", "--format=%H%x1f%an%x1f%ae%x1f%aI%x1f%s", sha], cwd=repo_path
    ).strip().split("\x1f")
    changed_files = [item["path"] for item in changed_file_records(repo_path, sha)]
    return {
        "sha": fields[0],
        "author_name": fields[1],
        "author_email": fields[2],
        "authored_at": fields[3],
        "message": fields[4],
        "changed_files": changed_files,
    }


def first_parent(repo_path: Path, revision: str) -> str | None:
    """Return the first parent used as the baseline for a change, if it exists."""
    sha = resolve_commit(repo_path, revision)
    try:
        return run_command(["git", "rev-parse", f"{sha}^"], cwd=repo_path).strip()
    except ChangeGuardError:
        return None


def changed_file_records(repo_path: Path, revision: str) -> list[dict[str, str]]:
    """List changes against the first parent; this also handles merge commits."""
    sha = resolve_commit(repo_path, revision)
    parent = first_parent(repo_path, sha)
    args = ["git", "diff", "--name-status", "--root", parent, sha] if parent else ["git", "diff-tree", "--root", "--no-commit-id", "--name-status", "-r", sha]
    raw = run_command(args, cwd=repo_path)
    records: list[dict[str, str]] = []
    for line in raw.splitlines():
        parts = line.split("\t")
        status = parts[0]
        if status.startswith(("R", "C")) and len(parts) >= 3:
            records.append({"status": status[0], "old_path": parts[1], "path": parts[2]})
        elif len(parts) >= 2:
            records.append({"status": status[0], "path": parts[1]})
    return records


def file_at_revision(repo_path: Path, revision: str, path: str) -> str | None:
    """Read a tracked file without checking out or changing the repository."""
    try:
        return run_command(["git", "show", f"{revision}:{path}"], cwd=repo_path)
    except ChangeGuardError:
        return None


def history(repo_path: Path, limit: int = 50, revision: str = "HEAD") -> list[dict[str, object]]:
    """Resolve mutable refs each call; reuse only immutable, bounded history."""
    from .config_manager import current_config
    if type(limit) is not int or limit < 0:
        raise ValueError("History limit must be a nonnegative integer")
    if not limit:
        return []
    repository = str(repo_path.resolve())
    sha = resolve_commit(repo_path, revision)
    load = _cached_history if current_config(repo_path).cache.enabled else _history_records
    records = load(repository, limit, sha)
    return [{"sha": commit, "committed_at": date, "message": message, "changed_files": list(files)}
            for commit, date, message, files in records]


def _history_records(repository, limit, revision):
    repo_path = Path(repository)
    raw = run_command(
        ["git", "log", f"--max-count={limit}", "--format=%H%x1f%aI%x1f%s", revision], cwd=repo_path
    )
    entries = []
    for line in raw.splitlines():
        sha, committed_at, message = line.split("\x1f", maxsplit=2)
        files = tuple(item["path"] for item in changed_file_records(repo_path, sha))
        entries.append((sha, committed_at, message, files))
    return tuple(entries)


# No mutable report objects are shared with callers.
_cached_history = lru_cache(maxsize=128)(_history_records)

