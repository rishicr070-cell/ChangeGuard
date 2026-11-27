"""Import real bug-reproduction labels from SWE-bench-style JSONL records.

The importer intentionally consumes a downloaded JSONL export instead of making
benchmark downloads a hidden side effect of model training. Each record supplies
real repository metadata plus ``FAIL_TO_PASS`` and ``PASS_TO_PASS`` tests.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any


def _list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(value)
                if isinstance(parsed, list):
                    return [str(item) for item in parsed]
            except (ValueError, SyntaxError, json.JSONDecodeError):
                pass
    return []


def _test_file(node_id: str) -> str | None:
    base = node_id.split("::", maxsplit=1)[0].replace("\\", "/")
    if base.endswith(".py"):
        return base
    if "." in base:
        return base.replace(".", "/") + ".py"
    return None


def benchmark_outcomes(records_path: Path, destination: Path, repository: str | None = None) -> dict[str, Any]:
    """Convert SWE-bench F2P/P2P annotations into ChangeGuard outcomes JSON.

    Labels are tied to the supplied ``base_commit``. They identify test files
    expected to fail before an issue's fix and files expected to remain passing.
    This is benchmark supervision, so reports retain its provenance.
    """
    outcomes: dict[str, dict[str, dict[str, Any]]] = {}
    imported = 0
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if repository and record.get("repo") != repository:
            continue
        sha = str(record.get("base_commit", ""))
        if not sha:
            continue
        bucket = outcomes.setdefault(sha, {})
        for node in _list(record.get("PASS_TO_PASS")):
            path = _test_file(node)
            if path:
                bucket.setdefault(path, {"outcome": "passed", "provenance": "swe_bench_pass_to_pass"})
        for node in _list(record.get("FAIL_TO_PASS")):
            path = _test_file(node)
            if path:
                bucket[path] = {"outcome": "failed", "provenance": "swe_bench_fail_to_pass"}
        imported += 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(outcomes, indent=2, sort_keys=True), encoding="utf-8")
    return {"records_imported": imported, "commit_count": len(outcomes), "outcomes_path": str(destination), "provenance": "SWE-bench annotations"}
