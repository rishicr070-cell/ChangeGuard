"""Probability calibration and evaluation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from .artifacts import load_artifact


@dataclass(frozen=True)
class CalibrationResult:
    """Result of probability calibration."""
    method: str  # "isotonic", "platt", or "none"
    brier_score: float
    ece: float  # Expected Calibration Error
    reliability_diagram: dict[str, list[float]]  # bin_edges, bin_centers, bin_counts, bin_accuracies, bin_confidences
    calibrated_model_path: str | None = None
    evaluation_scope: str = "calibration_fit_diagnostics_not_independent_test"


@dataclass(frozen=True)
class EvaluationMetrics:
    """Comprehensive evaluation metrics for a model."""
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    pr_auc: float | None
    brier_score: float
    ece: float
    regression_recall: float
    precision_at_k: dict[int, float]  # k -> precision
    recall_at_k: dict[int, float]
    recall_at_budget: dict[float, float]  # budget_seconds -> recall
    reliability_diagram: dict = field(default_factory=dict)
    ranking_group_count: int = 0
    budget_unavailable_reason: str | None = None


class ProbabilityCalibratedModel:
    """Wrap a fitted classifier with a calibrator learned on validation scores."""

    def __init__(self, pipeline, calibrator, method: str):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.method = method

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.pipeline.predict_proba(X)[:, 1]
        if self.method == "isotonic":
            calibrated = self.calibrator.predict(raw)
        else:
            calibrated = self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        calibrated = np.clip(calibrated, 0.0, 1.0)
        return np.column_stack([1.0 - calibrated, calibrated])


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, dict[str, list[float]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram data.

    Returns:
        ece: Expected Calibration Error
        diagram: Dict with bin_edges, bin_centers, bin_counts, bin_accuracies, bin_confidences
    """
    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    y_true = np.asarray(y_true)
    if not len(y_true) or not np.isin(y_true, [0, 1]).all():
        raise ValueError("Nonempty binary labels are required")
    y_prob = checked_probabilities(y_prob, len(y_true))
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_counts = []
    bin_accuracies = []
    bin_confidences = []

    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if i == n_bins - 1:  # Include right edge for last bin
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        count = np.sum(mask)
        bin_counts.append(int(count))

        if count > 0:
            accuracy = np.mean(y_true[mask])
            confidence = np.mean(y_prob[mask])
            bin_accuracies.append(float(accuracy))
            bin_confidences.append(float(confidence))
            ece += (count / total) * abs(accuracy - confidence)
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append(float(bin_centers[i]))

    diagram = {
        "bin_edges": bin_edges.tolist(),
        "bin_centers": bin_centers.tolist(),
        "bin_counts": bin_counts,
        "bin_accuracies": bin_accuracies,
        "bin_confidences": bin_confidences,
    }

    return float(ece), diagram


def calibrate_model(
    pipeline,
    X_val: np.ndarray,
    y_val: np.ndarray,
    method: str = "isotonic",
    cv: int | None = None,
) -> tuple[Any, CalibrationResult]:
    """Calibrate a trained model's probabilities using validation data.

    Args:
        pipeline: Fitted sklearn pipeline with predict_proba method
        X_val: Validation features
        y_val: Validation labels
        method: "isotonic" or "platt" (sigmoid)
        cv: Unsupported legacy option; a supplied value raises a clear error.
            Calibration uses the supplied held-out temporal validation rows.

    Returns:
        calibrated_pipeline: Pipeline with calibrated probabilities
        CalibrationResult with metrics
    """
    if cv is not None:
        raise ValueError("cv is unsupported: calibration uses a dedicated temporal validation set. Omit --cv.")
    if method not in {"isotonic", "platt", "none"}:
        raise ValueError(f"Unsupported calibration method: {method}")
    if len(y_val) == 0 or not np.isin(y_val, [0, 1]).all() or len(np.unique(y_val)) < 2:
        raise ValueError("Calibration rows need both passed and failed test outcomes.")

    # The base pipeline was fitted on the train period by the caller. Fit only
    # a light calibrator to its held-out validation probabilities. This avoids
    # the accidental re-fitting of a base classifier on validation outcomes.
    raw_validation = checked_probabilities(pipeline.predict_proba(X_val)[:, 1], len(y_val))
    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw_validation, y_val)
    elif method == "platt":
        calibrator = LogisticRegression(random_state=42).fit(raw_validation.reshape(-1, 1), y_val)
    else:
        # No calibration - return original with dummy result
        y_prob = pipeline.predict_proba(X_val)[:, 1]
        brier = brier_score_loss(y_val, y_prob)
        ece, diagram = expected_calibration_error(y_val, y_prob)
        return pipeline, CalibrationResult(
            method="none",
            brier_score=float(brier),
            ece=ece,
            reliability_diagram=diagram,
            calibrated_model_path=None,
        )

    calibrated = ProbabilityCalibratedModel(pipeline, calibrator, method)

    # Evaluate calibration quality
    y_prob_cal = calibrated.predict_proba(X_val)[:, 1]
    brier = brier_score_loss(y_val, y_prob_cal)
    ece, diagram = expected_calibration_error(y_val, y_prob_cal)

    return calibrated, CalibrationResult(
        method=method,
        brier_score=float(brier),
        ece=ece,
        reliability_diagram=diagram,
        calibrated_model_path=None,  # Set by caller after saving
    )


def checked_probabilities(values, count):
    values = np.asarray(values, dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite, in [0,1], and aligned with labels.")
    return values


def evaluate_model_comprehensive(pipeline, X_test, y_test, test_durations=None,
        k_values=None, budget_values=None, *, groups=None, rows=None, threshold=.5,
        strategy="risk_aware"):
    """Independent metrics; rankings and budget selection are computed per task."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    from .selector import TestCandidate, greedy_knapsack_selection
    y_test = np.asarray(y_test)
    if not len(y_test) or not np.isin(y_test, [0, 1]).all():
        raise ValueError("Nonempty binary test labels are required.")
    scores = checked_probabilities(pipeline.predict_proba(X_test)[:, 1], len(y_test))
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid classification threshold")
    predictions = scores >= threshold
    groups = list(groups) if groups is not None else ["single_task"] * len(y_test)
    if len(groups) != len(y_test):
        raise ValueError("Task groups must align with test labels.")
    grouped = {}
    for index, key in enumerate(groups):
        grouped.setdefault(str(key), []).append(index)
    k_values = [1, 5, 10, 20, 50, 100] if k_values is None else k_values
    budget_values = [30., 60., 120., 300., 600.] if budget_values is None else budget_values
    if any(k <= 0 or int(k) != k for k in k_values):
        raise ValueError("K values must be positive integers.")
    durations = None if test_durations is None else np.asarray(test_durations, dtype=float)
    unavailable = None
    if durations is None or durations.shape != scores.shape or not np.isfinite(durations).all() or (durations <= 0).any():
        durations = None
        unavailable = "Missing or invalid observed durations; time-budget metrics were not computed."
    p_at_k, r_at_k, r_budget = {}, {}, {}
    for k in k_values:
        precision, recall = [], []
        for indices in grouped.values():
            idx = np.asarray(indices)
            selected = idx[np.argsort(-scores[idx], kind="stable")[:k]]
            precision.append(float(y_test[selected].mean()))
            if y_test[idx].sum():
                recall.append(float(y_test[selected].sum()/y_test[idx].sum()))
        p_at_k[k] = float(np.mean(precision))
        r_at_k[k] = float(np.mean(recall)) if recall else None
    if durations is not None:
        for budget in budget_values:
            recalls = []
            for indices in grouped.values():
                candidates = []
                for i in indices:
                    row = rows[i] if rows is not None else {}
                    candidates.append(TestCandidate(str(i), float(scores[i]), float(durations[i]),
                        int(row.get("dependency_distance") or -1),
                        bool(int(row.get("test_is_direct_candidate") or 0)),
                        bool(int(row.get("test_is_indirect_candidate") or 0)),
                        float(row.get("coverage_for_changed_code") or 0),
                        float(row["recent_failure_rate"]) if row.get("recent_failure_rate") not in (None, "") else None,
                        int(float(row.get("historical_cochange_frequency") or 0)), []))
                selection = greedy_knapsack_selection(candidates, budget, strategy=strategy)
                if y_test[indices].sum():
                    recalls.append(float(sum(y_test[int(c.test_file)] for c in selection.selected_tests)/y_test[indices].sum()))
            r_budget[budget] = float(np.mean(recalls)) if recalls else None
    ece, diagram = expected_calibration_error(y_test, scores)
    return EvaluationMetrics(
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, scores)) if len(np.unique(y_test)) == 2 else None,
        pr_auc=float(average_precision_score(y_test, scores)) if len(np.unique(y_test)) == 2 else None,
        brier_score=float(brier_score_loss(y_test, scores)), ece=ece,
        regression_recall=float(recall_score(y_test, predictions, zero_division=0)),
        precision_at_k=p_at_k, recall_at_k=r_at_k, recall_at_budget=r_budget,
        reliability_diagram=diagram, ranking_group_count=len(grouped), budget_unavailable_reason=unavailable)


def bootstrap_confidence_intervals(pipeline, X, y, metric_fn, n_bootstrap=300,
        confidence=.95, random_state=42, *, groups=None, threshold=.5):
    """Resample intact tasks (or repository clusters supplied by the caller)."""
    if groups is None:
        raise ValueError("Cluster groups are required; row bootstrap is not supported.")
    if not 0 < confidence < 1 or n_bootstrap < 1:
        raise ValueError("Invalid bootstrap confidence or sample count")
    y = np.asarray(y)
    probabilities = checked_probabilities(pipeline.predict_proba(X)[:, 1], len(y))
    clusters = {}
    for index, group in enumerate(groups):
        clusters.setdefault(str(group), []).append(index)
    if len(groups) != len(y) or len(clusters) < 2:
        raise ValueError("At least two aligned clusters are needed for an interval.")
    rng = np.random.default_rng(random_state)
    keys = list(clusters)
    metrics = []
    for _ in range(n_bootstrap):
        indices = np.concatenate([clusters[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        value = metric_fn(y[indices], probabilities[indices] >= threshold, probabilities[indices])
        if np.isfinite(value):
            metrics.append(value)
    if not metrics:
        raise ValueError("No finite bootstrap metrics")
    alpha = (1-confidence)/2
    return tuple(float(n) for n in np.quantile(metrics, [alpha, 1-alpha]))


def save_calibrated_model(
    calibrated_pipeline,
    calibration_result: CalibrationResult,
    model_dir: Path,
    model_name: str,
) -> Path:
    """Save calibrated model with calibration metadata."""
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / f"{model_name}_calibrated.joblib"

    # Save with calibration metadata
    from .model import FEATURE_COLUMNS
    joblib.dump({
        "pipeline": calibrated_pipeline,
        "features": FEATURE_COLUMNS,
        "calibration": {
            "method": calibration_result.method,
            "brier_score": calibration_result.brier_score,
            "ece": calibration_result.ece,
            "reliability_diagram": calibration_result.reliability_diagram,
        },
    }, artifact)

    return artifact


def load_calibrated_model(path: Path) -> tuple[Any, dict[str, Any]]:
    """Load calibrated model and return pipeline and calibration metadata."""
    data = load_artifact(path)
    return data["pipeline"], data.get("calibration", {})


def run_ablation_study(base_pipeline, X_train, y_train, X_val, y_val, X_test,
        y_test, feature_names, ablate_features=None, *, calibration_method="platt",
        groups=None, rows=None, test_durations=None):
    """Identical training, calibration, and threshold policy in every ablation."""
    from sklearn.base import clone

    from .model import _best_f1_threshold, _fit
    definitions = {
        "dependency": ["dependency_distance", "test_is_direct_candidate", "test_is_indirect_candidate", "test_imports_changed_file"],
        "history": ["historical_cochange_frequency", "historical_similar_change_failures", "recent_failure_rate", "changed_file_history_count", "commit_message_similarity_to_prior_failure"],
        "coverage": ["coverage_for_changed_code"],
        "meta": ["changed_source_file_count", "is_newly_added_file", "has_historical_test_data", "expected_test_duration_seconds"],
    }
    names = list(definitions) if ablate_features is None else ablate_features
    if any(name not in definitions for name in names):
        raise ValueError("Unknown ablation feature group")
    variants = {"full": list(range(len(feature_names)))}
    for name in names:
        variants[f"no_{name}"] = [i for i, feature in enumerate(feature_names) if feature not in definitions[name]]
    results = {}
    for name, columns in variants.items():
        if not columns:
            continue
        pipeline = clone(base_pipeline)
        _fit(pipeline, X_train[:, columns], y_train)
        calibrated, _ = calibrate_model(pipeline, X_val[:, columns], y_val, method=calibration_method)
        threshold = _best_f1_threshold(y_val, calibrated.predict_proba(X_val[:, columns])[:, 1])
        results[name] = evaluate_model_comprehensive(calibrated, X_test[:, columns], y_test,
            groups=groups, rows=rows, test_durations=test_durations, threshold=threshold)
    return results
