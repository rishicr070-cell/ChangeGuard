"""Resumable, provenance-tracked collection of real public Python projects.

Discovery is metadata only. A discovered repository is never counted as a
training repository until its test outcomes were successfully collected.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from .feature_builder import build_historical_dataset, write_dataset
from .outcome_collector import collect_outcomes
from .repo_analyser import open_repository
from .test_discovery import discover as discover_tests


def discover(destination: Path, count: int = 100) -> dict:
    if not 1 <= count <= 200:
        raise ValueError("Choose between 1 and 200 repositories.")
    records = []
    for page in range(1, (count + 99) // 100 + 1):
        url = (
            "https://api.github.com/search/repositories?"
            f"q=language:Python+pytest+in:readme+archived:false+fork:false&sort=stars&order=desc&per_page=100&page={page}"
        )
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "ChangeGuard-research"}
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with urlopen(Request(url, headers=headers), timeout=45) as response:
            payload = json.load(response)
        for item in payload["items"]:
            records.append({
                "repository_id": item["full_name"], "url": item["clone_url"],
                "license": (item.get("license") or {}).get("spdx_id"),
                "size_kb": item["size"], "stars": item["stargazers_count"],
                "status": "discovered_unverified", "install_command": "-m pip install -e . pytest",
                "test_command": "-m pytest", "test_framework_verified": False,
            })
    manifest = {
        "discovered_at": datetime.now(timezone.utc).isoformat(),
        "source": "GitHub search API; popular Python projects, not a representative random sample",
        "repositories": records[:count],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def collect(manifest_path: Path, output: Path, limit: int, commits: int, timeout: int) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "collection-status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    attempted = 0
    # Smaller repositories are more practical for a local machine. Do not
    # download giant model-weight/curated-link repositories just to hit a count.
    entries = sorted(manifest["repositories"], key=lambda entry: entry.get("size_kb", 0))
    for entry in entries:
        repo_id = entry["repository_id"]
        if status.get(repo_id, {}).get("status") == "completed":
            continue
        if attempted >= limit:
            break
        attempted += 1
        directory = output / repo_id.replace("/", "--")
        directory.mkdir(parents=True, exist_ok=True)
        try:
            repo = open_repository(entry["url"])
            _, tests = discover_tests(repo.path)
            if not tests:
                raise ValueError("No pytest-style files found; repository rejected as a training source.")
            outcomes = directory / "outcomes.json"
            summary = collect_outcomes(repo.path, commits, outcomes,
                entry["install_command"], entry["test_command"], timeout)
            rows, features = build_historical_dataset(repo.path, commits, outcomes)
            for row in rows:
                row["repository_id"] = repo_id
                row["label_provenance"] = "locally_executed_pytest"
            write_dataset(rows, features, directory / "dataset.csv", directory / "dataset.summary.json")
            status[repo_id] = {
                "status": "completed" if summary["completed_commits"] else "setup_or_collection_failed",
                "completed_commit_count": len(summary["completed_commits"]),
                "collection_failures": summary["collection_failures"],
                "dataset": str(directory / "dataset.csv"),
                "positive_rows": sum(int(row.get("label_test_failed") or 0) for row in rows),
                "row_count": len(rows),
            }
        except Exception as exc:
            status[repo_id] = {"status": "failed", "error": str(exc)}
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(repo_id, status[repo_id]["status"], flush=True)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    discovery = sub.add_parser("discover")
    discovery.add_argument("--output", type=Path, required=True)
    discovery.add_argument("--count", type=int, default=100)
    collection = sub.add_parser("collect")
    collection.add_argument("--manifest", type=Path, required=True)
    collection.add_argument("--output", type=Path, required=True)
    collection.add_argument("--limit", type=int, default=1)
    collection.add_argument("--commits", type=int, default=3)
    collection.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.action == "discover":
        result = discover(args.output, args.count)
        print(f"Discovered {len(result['repositories'])} candidates; pytest compatibility is unverified.")
    else:
        if min(args.limit, args.commits, args.timeout) < 1:
            parser.error("limit, commits, and timeout must be positive")
        collect(args.manifest, args.output, args.limit, args.commits, args.timeout)


if __name__ == "__main__":
    main()
