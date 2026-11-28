"""Offline final-stage demo with explicit synthetic passing/failing commits."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from create_ci_fixture import create

from changeguard.final_evaluation import run_study


def run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    repo = directory / "fixture"
    meta = create(repo)
    (repo / "src/maths.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "synthetic arithmetic regression"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    failing = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    manifest = {
        "schema_version": 1,
        "repetitions": 1,
        "random_seeds": [42],
        "cases": [
            {
                "repo": str(repo.resolve()),
                "repository_id": "synthetic/demo",
                "evidence_kind": "synthetic_fixture",
                "commit": commit,
                "budget_seconds": 30,
                "python_executable": sys.executable,
            }
            for commit in (meta["head"], failing)
        ],
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_study(path, directory / "report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
