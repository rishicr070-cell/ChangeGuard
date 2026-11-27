"""Phase 4 temporal model training, baselines, and hybrid scoring.
Phase 6 extension: probability calibration and comprehensive evaluation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

FEATURE_COLUMNS = [
    "changed_source_file_count", "test_imports_changed_file", "test_is_direct_candidate",
    "test_is_indirect_candidate", "dependency_distance", "historical_cochange_frequency",
    "historical_similar_change_failures", "recent_failure_rate", "expected_test_duration_seconds",
    "changed_file_history_count", "commit_message_similarity_to_prior_failure", "is_newly_added_file",
    "has_historical_test_data", "coverage_for_changed_code",
]


def _number(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if value is None or value == "" or str(value).lower() in {"none", "null", "nan"}:
        return np.nan
    return float(value)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    # A missing history or coverage signal means "no observed evidence" in the
    # current snapshot. Represent it as zero instead of allowing an all-empty
    # feature column to disappear differently in each cross-project fold.
    return np.nan_to_num(
        np.asarray([[_number(row.get(column)) for column in FEATURE_COLUMNS] for row in rows], dtype=float),
        nan=0.0,
    )


def _labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(float(row["label_test_failed"])) for row in rows], dtype=int)


def _best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose an operating threshold on validation data, never on test data."""
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return 0.5
    candidates = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 37)))
    return float(max(candidates, key=lambda threshold: f1_score(labels, scores >= threshold, zero_division=0)))


def _score_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float | None]:
    predictions = (scores >= threshold).astype(int)
    output: dict[str, float | None] = {
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 6),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 6),
        "regression_recall": round(float(recall_score(labels, predictions, zero_division=0)), 6),
    }
    if len(np.unique(labels)) == 2:
        output["roc_auc"] = round(float(roc_auc_score(labels, scores)), 6)
        output["pr_auc"] = round(float(average_precision_score(labels, scores)), 6)
    else:
        output["roc_auc"] = None
        output["pr_auc"] = None
    return output


def _dependency_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    scores = []
    for row in rows:
        if int(float(row["test_is_direct_candidate"])):
            scores.append(1.0)
        elif int(float(row["test_is_indirect_candidate"])):
            scores.append(1 / (max(1, int(float(row["dependency_distance"]))) + 1))
        else:
            scores.append(0.0)
    return np.asarray(scores)


def _history_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    values = []
    for row in rows:
        values.append(
            np.log1p(max(0.0, _number(row.get("historical_cochange_frequency"))))
            + np.log1p(max(0.0, _number(row.get("historical_similar_change_failures"))))
            + np.nan_to_num(_number(row.get("recent_failure_rate")), nan=0.0)
        )
    maximum = max(values, default=0.0)
    return np.asarray([value / maximum if maximum else 0.0 for value in values])


def _coverage_scores(rows: list[dict[str, Any]]) -> np.ndarray | None:
    values = [_number(row.get("coverage_for_changed_code")) for row in rows]
    return (
        None
        if all(np.isnan(value) for value in values)
        else np.clip(np.nan_to_num(np.asarray(values), nan=0.0), 0.0, 1.0)
    )


def _pipelines() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))]),
        "random_forest": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1))]),
        "gradient_boosting": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", GradientBoostingClassifier(random_state=42))]),
    }


def _fit(pipeline: Pipeline, matrix: np.ndarray, labels: np.ndarray) -> Pipeline:
    """Balance Gradient Boosting, which does not have a class_weight option."""
    if isinstance(pipeline.named_steps["model"], GradientBoostingClassifier):
        pipeline.fit(matrix, labels, model__sample_weight=compute_sample_weight("balanced", labels))
    else:
        pipeline.fit(matrix, labels)
    return pipeline


def _labelled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("label_available", "0")).lower() in {"1", "1.0", "true"}]


def train_and_compare(dataset_path: Path, models_dir: Path, reports_dir: Path) -> dict[str, Any]:
    """Train on older commits and evaluate only on the latest chronological test split."""
    all_rows = load_dataset(dataset_path)
    labelled_rows = _labelled(all_rows)
    if not labelled_rows:
        raise ValueError("Dataset has no historical test-outcome labels. Rebuild it with --outcomes before Phase 4 training.")
    train_rows = [row for row in labelled_rows if row["split"] == "train"]
    validation_rows = [row for row in labelled_rows if row["split"] == "validation"]
    test_rows = [row for row in labelled_rows if row["split"] == "test"]
    if not train_rows or not validation_rows or not test_rows:
        raise ValueError("The labelled dataset needs chronological train, validation, and test rows.")
    y_train, y_test = _labels(train_rows), _labels(test_rows)
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training rows need both passed and failed test outcomes to train classifiers.")

    dependency_scores = _dependency_scores(test_rows)
    history_scores = _history_scores(test_rows)
    validation_dependency_scores = _dependency_scores(validation_rows)
    validation_history_scores = _history_scores(validation_rows)
    results: dict[str, Any] = {
        "dataset": str(dataset_path),
        "row_counts": {"all": len(all_rows), "labelled": len(labelled_rows), "train": len(train_rows), "validation": len(validation_rows), "test": len(test_rows)},
        "models": {}, "baselines": {},
        "limitations": [
            "Scores are historical estimates, not a guarantee that a selected test will detect a regression.",
            "Coverage-only scoring remains unavailable until coverage-to-changed-code data is collected.",
            "Probability calibration is deferred to Phase 6 and will use validation-period data only.",
        ],
    }
    dependency_threshold = _best_f1_threshold(_labels(validation_rows), validation_dependency_scores)
    history_threshold = _best_f1_threshold(_labels(validation_rows), validation_history_scores)
    results["baselines"]["dependency_only"] = {"threshold_from_validation": dependency_threshold, "metrics": _score_metrics(y_test, dependency_scores, dependency_threshold)}
    results["baselines"]["history_only"] = {"threshold_from_validation": history_threshold, "metrics": _score_metrics(y_test, history_scores, history_threshold)}
    coverage_scores = _coverage_scores(test_rows)
    validation_coverage_scores = _coverage_scores(validation_rows)
    results["baselines"]["coverage_only"] = (
        {"threshold_from_validation": _best_f1_threshold(_labels(validation_rows), validation_coverage_scores), "metrics": _score_metrics(y_test, coverage_scores, _best_f1_threshold(_labels(validation_rows), validation_coverage_scores))}
        if coverage_scores is not None and validation_coverage_scores is not None
        else {"status": "unavailable", "reason": "No coverage evidence exists in the dataset."}
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    x_train, x_validation, x_test = _matrix(train_rows), _matrix(validation_rows), _matrix(test_rows)
    model_scores: dict[str, np.ndarray] = {}
    validation_model_scores: dict[str, np.ndarray] = {}
    for name, pipeline in _pipelines().items():
        _fit(pipeline, x_train, y_train)
        validation_scores = pipeline.predict_proba(x_validation)[:, 1]
        scores = pipeline.predict_proba(x_test)[:, 1]
        threshold = _best_f1_threshold(_labels(validation_rows), validation_scores)
        artifact = models_dir / f"{name}.joblib"
        joblib.dump({"pipeline": pipeline, "features": FEATURE_COLUMNS, "threshold": threshold}, artifact)
        model_scores[name] = scores
        validation_model_scores[name] = validation_scores
        results["models"][name] = {"artifact": str(artifact), "threshold_from_validation": threshold, "metrics": _score_metrics(y_test, scores, threshold)}

    hybrid_scores = 0.7 * model_scores["gradient_boosting"] + 0.2 * dependency_scores + 0.1 * history_scores
    validation_hybrid_scores = 0.7 * validation_model_scores["gradient_boosting"] + 0.2 * validation_dependency_scores + 0.1 * validation_history_scores
    hybrid_threshold = _best_f1_threshold(_labels(validation_rows), validation_hybrid_scores)
    results["models"]["changeguard_hybrid"] = {"formula": "0.7 * gradient_boosting + 0.2 * dependency + 0.1 * history", "threshold_from_validation": hybrid_threshold, "metrics": _score_metrics(y_test, hybrid_scores, hybrid_threshold)}
    reports_dir.mkdir(parents=True, exist_ok=True)
    result_path = reports_dir / "phase4-model-comparison.json"
    result_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    results["report_path"] = str(result_path)
    return results


def train_cross_project(dataset_path: Path, reports_dir: Path, models_dir: Path | None = None) -> dict[str, Any]:
    """Leave-one-repository-out evaluation for benchmark-supervised rows.

    Every held-out repository is kept entirely out of the corresponding model's
    training set. This is an evaluation report, not the final deployed model.
    """
    rows = _labelled(load_dataset(dataset_path))
    repositories = sorted({row.get("repository_id", "") for row in rows if row.get("repository_id")})
    if len(repositories) < 2:
        raise ValueError("Cross-project evaluation needs labelled rows from at least two repositories.")
    folds: list[dict[str, Any]] = []
    aggregate: dict[str, list[dict[str, float | None]]] = {name: [] for name in ["dependency_only", "history_only", "logistic_regression", "random_forest", "gradient_boosting", "changeguard_hybrid"]}
    for held_out in repositories:
        train_rows = [row for row in rows if row.get("repository_id") != held_out]
        test_rows = [row for row in rows if row.get("repository_id") == held_out]
        y_train, y_test = _labels(train_rows), _labels(test_rows)
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2 or not test_rows:
            continue
        dependency = _dependency_scores(test_rows)
        history = _history_scores(test_rows)
        metrics: dict[str, Any] = {
            "dependency_only": _score_metrics(y_test, dependency),
            "history_only": _score_metrics(y_test, history),
        }
        predictions: dict[str, np.ndarray] = {}
        for name, pipeline in _pipelines().items():
            _fit(pipeline, _matrix(train_rows), y_train)
            scores = pipeline.predict_proba(_matrix(test_rows))[:, 1]
            predictions[name] = scores
            metrics[name] = _score_metrics(y_test, scores)
        hybrid = 0.7 * predictions["gradient_boosting"] + 0.2 * dependency + 0.1 * history
        metrics["changeguard_hybrid"] = _score_metrics(y_test, hybrid)
        for name, values in metrics.items():
            aggregate[name].append(values)
        folds.append({"held_out_repository": held_out, "train_rows": len(train_rows), "test_rows": len(test_rows), "metrics": metrics})

    mean_metrics: dict[str, dict[str, float | None]] = {}
    for name, reports in aggregate.items():
        if not reports:
            continue
        mean_metrics[name] = {
            key: round(float(np.mean([value[key] for value in reports if value[key] is not None])), 6)
            if any(value[key] is not None for value in reports)
            else None
            for key in ("precision", "recall", "f1", "regression_recall", "roc_auc", "pr_auc")
        }
    result = {
        "dataset": str(dataset_path),
        "evaluation": "leave-one-repository-out; the held-out repository is absent from its training fold",
        "provenance": "SWE-bench supervision when using build-swe-bench-dataset output",
        "repository_count": len(repositories),
        "task_count": len({row.get("task_id") for row in rows if row.get("task_id")}),
        "evaluated_fold_count": len(folds),
        "folds": folds,
        "mean_metrics_by_model": mean_metrics,
        "limitations": [
            "This benchmark evaluation is separate from locally collected CI outcomes.",
            "No probability calibration is applied; Phase 6 calibrates using a dedicated validation period.",
            "A deployed global model must be retrained on the full approved multi-repository corpus after evaluation.",
        ],
    }
    if result["task_count"] and result["task_count"] < 50:
        result["prototype_warning"] = "Fewer than 50 benchmark tasks were used. Treat these measurements as a pipeline pilot, not a deployable global-model claim."
    if not folds:
        raise ValueError(
            "No valid cross-project folds were found. Each held-out repository needs both failing and passing labelled tests. "
            "Increase the number of benchmark tasks or collect local CI outcomes."
        )
    global_artifacts: dict[str, str] = {}
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        x_all, y_all = _matrix(rows), _labels(rows)
        for name, pipeline in _pipelines().items():
            _fit(pipeline, x_all, y_all)
            artifact = models_dir / f"global-{name}.joblib"
            joblib.dump({"pipeline": pipeline, "features": FEATURE_COLUMNS, "training_provenance": "SWE-bench benchmark supervision"}, artifact)
            global_artifacts[name] = str(artifact)
        result["global_model_artifacts"] = global_artifacts
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "phase4-cross-project-comparison.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    result["report_path"] = str(path)
    return result


# Phase 6 implementation is shared with the CLI and evaluation tools.
def train_with_calibration(dataset_path, models_dir, reports_dir, calibration_method="isotonic", calibration_cv=None):
    from .phase6 import train
    return train(dataset_path, models_dir, reports_dir, calibration_method, calibration_cv)


def evaluate_cross_project_with_calibration(dataset_path, reports_dir, models_dir=None, calibration_method="isotonic"):
    from .phase6 import cross_project
    return cross_project(dataset_path, reports_dir, models_dir, calibration_method)

