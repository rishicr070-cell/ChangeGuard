"""Validate generated training rows and report effective dataset scope."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r.get("repository_id"), r.get("task_id") or r.get("commit_sha"), r.get("test_id") or r["test_file"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate repository/task/test training rows found")
    if any(r["label_test_failed"] not in {"0", "1"} for r in rows):
        raise ValueError("Unknown or invalid labels found")
    per_repo = defaultdict(Counter)
    task_labels = defaultdict(set)
    for row in rows:
        per_repo[row["repository_id"]]["rows"] += 1
        per_repo[row["repository_id"]]["failed"] += int(row["label_test_failed"])
        task_labels[(row.get("repository_id"), row.get("task_id") or row.get("commit_sha"))].add(row["label_test_failed"])
    return {
        "dataset": str(path), "rows": len(rows),
        "tasks": len({(r.get("repository_id"), r.get("task_id") or r.get("commit_sha")) for r in rows}),
        "repositories": len(per_repo), "positive_rows": sum(int(r["label_test_failed"]) for r in rows),
        "tasks_with_both_classes": sum(labels == {"0", "1"} for labels in task_labels.values()),
        "per_repository": dict(per_repo), "provenance_counts": dict(Counter(r.get("label_provenance", "unknown") for r in rows)),
        "duplicate_keys": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_repository"}, indent=2))
