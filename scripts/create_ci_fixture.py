"""Create a disposable two-commit Python repository for integration checks."""
import argparse
import json
import subprocess
from pathlib import Path


def create(root: Path) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=False)
    (root / "src").mkdir()
    (root / "tests").mkdir()
    (root / "src/__init__.py").write_text("", encoding="utf-8")
    (root / "src/maths.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (root / "tests/test_maths.py").write_text("from src.maths import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    git("init")
    git("config", "user.name", "ChangeGuard fixture")
    git("config", "user.email", "fixture@changeguard.local")
    git("add", ".")
    git("commit", "-m", "initial fixture")
    base = git("rev-parse", "HEAD")
    (root / "src/maths.py").write_text("def add(a, b):\n    return b + a\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "change addition implementation")
    return {"repo": str(root.resolve()), "base": base, "head": git("rev-parse", "HEAD")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(create(parser.parse_args().path)))
