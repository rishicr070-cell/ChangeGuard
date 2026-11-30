"""Standard-library identity for the application source loaded by a server."""

import hashlib
from pathlib import Path


def source_identity(root: Path) -> str:
    digest = hashlib.sha256()
    files = [root / "pyproject.toml"]
    files.extend((root / "app").glob("*.py"))
    files.extend((root / "changeguard").glob("*.py"))
    files.extend(path for path in (root / "app/static").glob("*") if path.is_file())
    for path in sorted(files):
        if not path.is_file():
            continue  # Installed wheels do not include the source pyproject.toml.
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()
