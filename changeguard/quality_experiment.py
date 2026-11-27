"""Grouped, validation-tuned experiments; never promote a model using test scores."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from .calibration import calibrate_model
from .model import (
    FEATURE_COLUMNS,
    _best_f1_threshold,
    _dependency_scores,
    _labelled,
    _labels,
    _matrix,
    _pipelines,
    _score_metrics,
    load_dataset,
)


def group_key(row):
    return (row.get("repository_id"), row.get("task_id") or row["commit_sha"])


def grouped_split(rows):
    ordered = sorted(rows, key=lambda row: row.get("committed_at", ""))
    keys = list(dict.fromkeys(group_key(row) for row in ordered))
    validation = set(keys[max(1, int(len(keys) * .8)):])
    return ([r for r in ordered if group_key(r) not in validation],
            [r for r in ordered if group_key(r) in validation])


def task_balanced_weights(rows):
    # Each task receives equal mass; each observed class within a task receives
    # equal mass. Huge suites cannot dominate small repositories.
    totals = Counter(group_key(r) for r in rows)
    classes = Counter((group_key(r), int(r["label_test_failed"])) for r in rows)
    distinct = {key: len({int(r["label_test_failed"]) for r in rows if group_key(r) == key}) for key in totals}
    weights = np.array([1 / (distinct[group_key(r)] * classes[(group_key(r), int(r["label_test_failed"]))]) for r in rows])
    return weights / weights.mean()


def ranking_metrics(rows, scores):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[group_key(row)].append(index)
    result = {}
    for fraction in (.1, .25, .5):
        recalls = []
        for indices in groups.values():
            labels = _labels([rows[i] for i in indices])
            if labels.sum():
                count = max(1, int(np.ceil(len(indices) * fraction)))
                order = np.argsort(-scores[indices], kind="stable")[:count]
                recalls.append(float(labels[order].sum() / labels.sum()))
        result[f"mean_task_recall_at_{int(fraction*100)}pct_tests"] = float(np.mean(recalls)) if recalls else None
    return result


def run(dataset: Path, output: Path):
    rows = _labelled(load_dataset(dataset))
    repositories = sorted({r["repository_id"] for r in rows})
    if len(repositories) < 3:
        raise ValueError("At least three repositories are required.")
    output.mkdir(parents=True, exist_ok=True)
    report = {"dataset": str(dataset), "row_count": len(rows), "repository_count": len(repositories),
              "evaluation": "repository held out; chronological grouped validation; no test-set tuning",
              "limitations": ["Benchmark labels are not actual arbitrary-commit CI outcomes.",
                              "Ranking budgets are fractions of tests, not seconds; real durations are missing.",
                              "Feature importance is validation-only; no final-test feature selection."], "folds": []}
    for held_out in repositories:
        training, validation = grouped_split([r for r in rows if r["repository_id"] != held_out])
        test = [r for r in rows if r["repository_id"] == held_out]
        if any(len(set(_labels(part))) < 2 for part in (training, validation, test)):
            continue
        x, xv, xt = _matrix(training), _matrix(validation), _matrix(test)
        y, yv, yt = _labels(training), _labels(validation), _labels(test)
        weights = task_balanced_weights(training)
        dependency = _dependency_scores(test)
        fold = {"held_out_repository": held_out, "models": {}, "baselines": {
            "dependency_only": {"metrics": _score_metrics(yt, dependency),
                                "ranking": ranking_metrics(test, dependency)},
            "random_seed_42": {"ranking": ranking_metrics(test, np.random.default_rng(42).random(len(test)))},
        }}
        for name, template in _pipelines().items():
            if name == "logistic_regression":
                params = [{"model__C": c, "model__class_weight": None} for c in (.1, 1., 10.)]
            elif name == "random_forest":
                params = [{"model__min_samples_leaf": leaf, "model__class_weight": None, "model__n_estimators": 150} for leaf in (2, 10, 30)]
            else:
                params = [{"model__max_depth": depth, "model__min_samples_leaf": 10, "model__learning_rate": .05} for depth in (1, 2, 3)]
            best = None
            for parameters in params:
                pipeline = clone(template).set_params(**parameters)
                pipeline.fit(x, y, model__sample_weight=weights)
                score = average_precision_score(yv, pipeline.predict_proba(xv)[:, 1])
                if best is None or score > best[0]:
                    best = (score, pipeline, parameters)
            _, pipeline, parameters = best
            calibrated, calibration = calibrate_model(pipeline, xv, yv, method="platt")
            threshold = _best_f1_threshold(yv, calibrated.predict_proba(xv)[:, 1])
            scores = calibrated.predict_proba(xt)[:, 1]
            importance = permutation_importance(pipeline, xv, yv, scoring="average_precision", n_repeats=3, random_state=42)
            fold["models"][name] = {"parameters": parameters, "validation_pr_auc": best[0],
                "threshold_from_validation": threshold, "metrics": _score_metrics(yt, scores, threshold),
                "ranking": ranking_metrics(test, scores),
                "validation_permutation_importance": dict(zip(FEATURE_COLUMNS, importance.importances_mean.tolist(), strict=False))}
            # Fold artifacts are explicitly scoped to their training repositories.
            # Keep the established global models intact until results justify promotion.
            joblib.dump({"pipeline": calibrated, "features": FEATURE_COLUMNS, "threshold": threshold,
                "held_out_repository": held_out, "training_provenance": "benchmark; task-balanced experiment"},
                output / f"{held_out.replace('/', '--')}-{name}.joblib")
        report["folds"].append(fold)
        (output / "quality-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Evaluated {held_out}", flush=True)
    report["mean_metrics"] = {
        name: {metric: float(np.mean([fold["models"][name]["metrics"][metric] for fold in report["folds"]]))
               for metric in ("precision", "recall", "f1", "pr_auc", "roc_auc")}
        for name in _pipelines()
    } if report["folds"] else {}
    (output / "quality-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.output)
