"""Measure whether synthetic training rows improve test selection on real bug tasks."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from .model import FEATURE_COLUMNS, _labels, _matrix, _pipelines, load_dataset
from .quality_experiment import group_key, ranking_metrics, task_balanced_weights

NATURAL = "swe_bench_natural_bug_file_aggregate"
SYNTHETIC = "swesmith_validated_synthetic_mutation"
# Use static signals available from both importers.
FEATURES = ("changed_source_file_count", "test_imports_changed_file", "dependency_distance")


def file_rows(path: Path, *, expanded: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Group observed labels by file. A file fails if any observed test case fails."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    files: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in load_dataset(path):
        source = row.get("label_provenance", "") if expanded else NATURAL
        if source not in {NATURAL, SYNTHETIC}:
            raise ValueError(f"Unexpected label provenance in {path}: {source!r}")
        if row["label_available"] != "1" or row["label_test_failed"] not in {"0", "1"}:
            raise ValueError(f"Unknown or invalid test outcome in {path}")
        if any(not row.get(field) for field in ("repository_id", "task_id", "test_file", *FEATURES)):
            raise ValueError(f"Incomplete test-file identity or static features in {path}")
        row["repository_id"] = row["repository_id"].strip().lower()
        row["label_test_failed"] = int(row["label_test_failed"])
        key = (source, *group_key(row), row["test_file"])
        if key in files:
            if expanded:
                raise ValueError(f"Duplicate test-file row in {path}: {key}")
            previous = files[key]
            if any(previous[field] != row[field] for field in (*FEATURES, "commit_sha")):
                raise ValueError(f"Conflicting test cases for one file in {path}: {key}")
            previous["label_test_failed"] = max(previous["label_test_failed"], row["label_test_failed"])
        else:
            files[key] = row
    for key, row in sorted(files.items()):
        groups[key[0]].append(row)
    return groups


def signature(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (*group_key(row), row["test_file"], row["commit_sha"], row["label_test_failed"],
         *(row[field] for field in FEATURES))
        for row in rows
    ]


def static_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return _matrix(rows)[:, [FEATURE_COLUMNS.index(field) for field in FEATURES]]


def balanced_weights(rows: list[dict[str, Any]]) -> np.ndarray:
    tasks_per_repo = Counter(repo for repo, _ in {group_key(row) for row in rows})
    weights = task_balanced_weights(rows) / [tasks_per_repo[row["repository_id"]] for row in rows]
    return weights / weights.sum()


def score(
    test: list[dict[str, Any]], predictions: np.ndarray, ranking_mask: np.ndarray,
) -> dict[str, float | None]:
    return {
        "average_precision": float(average_precision_score(_labels(test), predictions)),
        **ranking_metrics(
            [row for row, keep in zip(test, ranking_mask, strict=True) if keep],
            predictions[ranking_mask],
        ),
    }


def evaluate(baseline: Path, expanded: Path | None = None) -> dict[str, Any]:
    natural = file_rows(baseline)[NATURAL]
    repositories = sorted({row["repository_id"] for row in natural})
    if len(repositories) < 2:
        raise ValueError("Evaluation requires at least two natural-bug repositories")
    synthetic = []
    if expanded is not None:
        grouped = file_rows(expanded, expanded=True)
        if signature(grouped[NATURAL]) != signature(natural):
            raise ValueError("Expansion changed the original benchmark test-file examples")
        synthetic = grouped[SYNTHETIC]
        if not synthetic:
            raise ValueError("The expansion contains no synthetic-labelled examples")
    synthetic_repositories = {row["repository_id"] for row in synthetic}
    if synthetic_repositories.intersection(repositories):
        raise ValueError("Synthetic examples overlap with the natural-bug evaluation repositories")

    folds = []
    excluded = {}
    synthetic_weights = balanced_weights(synthetic) if synthetic else None
    for held_out in repositories:
        train = [row for row in natural if row["repository_id"] != held_out]
        test = [row for row in natural if row["repository_id"] == held_out]
        if len(set(_labels(test))) < 2:
            excluded[held_out] = "Held-out test files have only one observed outcome"
            continue
        if len(set(_labels(train))) < 2:
            excluded[held_out] = "Natural training files have only one observed outcome"
            continue
        labels_by_task: dict[tuple[str, str], set[int]] = defaultdict(set)
        for row in test:
            labels_by_task[group_key(row)].add(row["label_test_failed"])
        mixed_tasks = {key for key, classes in labels_by_task.items() if classes == {0, 1}}
        ranking_mask = np.array([group_key(row) in mixed_tasks for row in test])
        test_matrix = static_matrix(test)
        natural_weights = balanced_weights(train)
        fold: dict[str, Any] = {
            "held_out_repository": held_out,
            "test_files": len(test),
            "test_tasks": len(labels_by_task),
            "test_tasks_with_both_outcomes": len(mixed_tasks),
            "metrics": {},
        }
        arms = [("natural_only", train, natural_weights)]
        if synthetic_weights is not None:
            # Equal total weight per source, even if synthetic rows vastly outnumber natural rows.
            arms.append(("natural_plus_synthetic", train + synthetic,
                         np.concatenate([natural_weights, synthetic_weights]) / 2))
        for name, training, weights in arms:
            pipeline = _pipelines()["gradient_boosting"]
            pipeline.fit(static_matrix(training), _labels(training),
                         model__sample_weight=weights * len(training))
            fold["metrics"][name] = score(test, pipeline.predict_proba(test_matrix)[:, 1], ranking_mask)
        folds.append(fold)
    if not folds:
        raise ValueError("No natural-bug fold contains both training and held-out outcome classes")
    means = {}
    for arm, metrics in folds[0]["metrics"].items():
        means[arm] = {}
        for metric in metrics:
            values = [fold["metrics"][arm][metric] for fold in folds
                      if fold["metrics"][arm][metric] is not None]
            means[arm][metric] = float(np.mean(values)) if values else None
    delta = {}
    if synthetic:
        for metric, original in means["natural_only"].items():
            augmented = means["natural_plus_synthetic"][metric]
            delta[metric] = augmented - original if augmented is not None and original is not None else None
    return {
        "baseline_dataset": str(baseline),
        "expanded_dataset": str(expanded) if expanded is not None else None,
        "natural_repositories": len(repositories),
        "synthetic_repositories": len(synthetic_repositories),
        "natural_test_file_rows": len(natural),
        "synthetic_test_file_rows": len(synthetic),
        "features": FEATURES,
        "excluded_folds": excluded,
        "mean_metrics_by_arm": means,
        "mean_metric_change_with_synthetic": delta,
        "limitations": [
            "Holdouts contain observed file-level SWE-bench benchmark labels.",
            "Ranking recall uses tasks with both observed outcomes.",
            "Original and synthetic graphs are extracted at different points in the patch lifecycle.",
        ],
        "folds": folds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--expanded", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.baseline, args.expanded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["mean_metrics_by_arm"], indent=2))
