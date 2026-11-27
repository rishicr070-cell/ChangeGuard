"""Bounded JSON cache for immutable Git snapshots; never prunes repositories."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from .config_manager import CacheConfig


class SnapshotCache:
    def __init__(self, policy: CacheConfig, repo: Path):
        self.policy = policy
        root = Path(policy.cache_dir).expanduser()
        self.root = (root if root.is_absolute() else repo / root).resolve() / "snapshots-v1"

    def path(self, key: str) -> Path:
        return self.root / (hashlib.sha256(key.encode()).hexdigest() + ".json")

    def prune(self) -> None:
        if not self.policy.enabled or not self.root.exists():
            return
        files = []
        for path in self.root.glob("*.json"):
            if path.is_symlink():
                continue
            try:
                stat = path.stat()
                if time.time() - stat.st_mtime > self.policy.max_age_days * 86400:
                    path.unlink(missing_ok=True)
                else:
                    files.append((stat.st_mtime, stat.st_size, path))
            except FileNotFoundError:
                continue
        size = sum(item[1] for item in files)
        for _, count, path in sorted(files):
            if size <= self.policy.max_size_gb * 1024**3:
                break
            path.unlink(missing_ok=True)
            size -= count

    def get(self, key: str) -> Any:
        if not self.policy.enabled:
            return None
        self.prune()
        path = self.path(key)
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            os.utime(path, None)
            return result
        except (OSError, ValueError):
            return None

    def put(self, key: str, value: Any) -> None:
        if not self.policy.enabled:
            return
        data = json.dumps(value)
        if len(data.encode()) > self.policy.max_size_gb * 1024**3:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        temp = self.root / f"{uuid.uuid4().hex}.tmp"
        try:
            temp.write_text(data, encoding="utf-8")
            temp.replace(self.path(key))
        finally:
            temp.unlink(missing_ok=True)
        self.prune()
