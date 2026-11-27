"""Small, dependency-free utilities shared by ChangeGuard modules."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable
from pathlib import Path


class ChangeGuardError(RuntimeError):
    """Raised when a repository cannot be analysed safely."""


def run_command(args: Iterable[str], cwd: Path | None = None) -> str:
    """Run a command without a shell and return stdout or raise a useful error."""
    args = list(args)
    try:
        completed = subprocess.run(
            list(args),
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=True,
        )
    except FileNotFoundError as exc:
        raise ChangeGuardError(f"Required command was not found: {args[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip() or "unknown command error"
        raise ChangeGuardError(f"Command failed: {' '.join(args)}\n{detail}") from exc
    return completed.stdout


def stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def write_json(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, sort_keys=True), encoding="utf-8")

