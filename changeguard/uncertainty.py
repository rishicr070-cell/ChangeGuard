"""Phase 7: Uncertainty quantification and out-of-distribution detection.

Enables the model to report low confidence and fall back to safe
dependency/coverage selection when facing out-of-distribution repositories.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class DistributionGuard:
    """Training-only distribution detector; anomaly scores are not confidence."""
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("Distribution detector requires finite training observations")
        self.detector = make_pipeline(StandardScaler(), IsolationForest(
            n_estimators=100, contamination=.01, random_state=42, n_jobs=1))
        self.detector.fit(X)
        return self

    def assess(self, X):
        scores = self.detector.decision_function(X)
        return {"is_ood": scores < 0, "distribution_score": scores}


@dataclass(frozen=True)
class UncertaintyResult:
    """Uncertainty quantification result for a prediction."""
    predicted_prob: float
    epistemic_uncertainty: float | None
    aleatoric_uncertainty: float | None
    total_uncertainty: float | None
    is_ood: bool  # Out-of-distribution flag
    confidence: float | None
    fallback_recommended: bool
    predictive_entropy: float | None = None


class MCDropoutUncertainty:
    """Monte Carlo Dropout for epistemic uncertainty estimation."""

    def __init__(self, model, n_samples: int = 30):
        if not isinstance(n_samples, int) or n_samples < 2:
            raise ValueError("At least two dropout samples are required")
        self.model = model
        self.n_samples = n_samples

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict with uncertainty using MC Dropout."""
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("MC Dropout requires the optional 'torch' dependency.") from exc
        preds = []
        states = {module: module.training for module in self.model.modules()}
        try:
            self.model.eval()
            for module in self.model.modules():
                if isinstance(module, torch.nn.modules.dropout._DropoutNd):
                    module.train()
            parameter = next(self.model.parameters(), None)
            device = parameter.device if parameter is not None else "cpu"
            X_tensor = torch.as_tensor(X, dtype=torch.float32, device=device)
            for _ in range(self.n_samples):
                with torch.no_grad():
                    preds.append(self.model(X_tensor).cpu().numpy().reshape(len(X), -1))
        finally:
            for module, state in states.items():
                module.training = state
        preds = np.array(preds)  # (n_samples, n_instances, n_classes)

        mean_pred = preds.mean(axis=0)
        # Epistemic uncertainty = variance across samples
        epistemic = preds.var(axis=0).mean(axis=1)  # Average over classes

        return mean_pred, epistemic


class DeepEnsembleUncertainty:
    """Deep Ensemble for epistemic uncertainty."""

    def __init__(self, models: list):
        if len(models) < 2:
            raise ValueError("Ensemble disagreement requires at least two models")
        self.models = models

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = []
        for model in self.models:
            pred = model.predict_proba(X)[:, 1]
            preds.append(pred)
        preds = np.array(preds)  # (n_models, n_instances)

        mean_pred = preds.mean(axis=0)
        epistemic = preds.var(axis=0)

        return mean_pred, epistemic


class CalibratedUncertaintyEstimator:
    """Uncertainty estimation using calibration and OOD detection."""

    def __init__(
        self,
        pipeline,
        calibration_data: tuple[np.ndarray, np.ndarray] | None = None,
        ood_method: str = "isolation_forest",
        ood_contamination: float = 0.1,
    ):
        if ood_method not in {"isolation_forest", "lof"}:
            raise ValueError("Unknown OOD detection method")
        self.pipeline = pipeline
        self.ood_method = ood_method
        self.ood_detector = None

        if calibration_data is not None:
            X_cal, y_cal = calibration_data
            self._fit_ood_detector(X_cal, ood_method, ood_contamination)

    def _fit_ood_detector(self, X: np.ndarray, method: str, contamination: float):
        """Fit OOD detector on calibration data."""
        if len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("OOD training requires at least two finite observations")
        if method == "isolation_forest":
            self.ood_detector = IsolationForest(contamination=contamination, random_state=42)
            self.ood_detector.fit(X)
        elif method == "lof":
            self.ood_detector = LocalOutlierFactor(novelty=True, contamination=contamination, n_neighbors=min(20, len(X)-1))
            self.ood_detector.fit(X)
        else:
            self.ood_detector = None

    def is_ood(self, X: np.ndarray) -> np.ndarray:
        """Check if inputs are out-of-distribution."""
        if self.ood_detector is None:
            return np.zeros(X.shape[0], dtype=bool)

        if self.ood_method == "isolation_forest":
            scores = self.ood_detector.decision_function(X)
            return scores < 0  # Negative scores = anomalies
        elif self.ood_method == "lof":
            scores = self.ood_detector.decision_function(X)
            return scores < 0
        return np.zeros(X.shape[0], dtype=bool)

    def predict_with_uncertainty(
        self,
        X: np.ndarray,
        temperature: float = 1.0,
    ) -> list[UncertaintyResult]:
        """Predict with full uncertainty quantification."""
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        from .calibration import checked_probabilities
        # Get calibrated probabilities
        probs = checked_probabilities(self.pipeline.predict_proba(X)[:, 1], len(X))

        # Temperature scaling for sharper/softer probabilities
        logits = np.log(probs / (1 - probs + 1e-8) + 1e-8)
        scaled_probs = 1 / (1 + np.exp(-logits / temperature))

        # Aleatoric uncertainty: entropy of prediction
        # For binary: -p*log(p) - (1-p)*log(1-p)
        eps = 1e-8
        aleatoric = -(scaled_probs * np.log(scaled_probs + eps) + (1 - scaled_probs) * np.log(1 - scaled_probs + eps))
        # Normalize to [0, 1] (max entropy for binary is log(2))
        aleatoric = aleatoric / np.log(2)

        # OOD detection
        is_ood = self.is_ood(X)

        # Binary entropy is predictive ambiguity, not a decomposition into
        # epistemic/aleatoric uncertainty or probability of being correct.
        fallback = is_ood

        results = []
        for i in range(len(probs)):
            results.append(UncertaintyResult(
                predicted_prob=float(scaled_probs[i]),
                epistemic_uncertainty=None,
                aleatoric_uncertainty=None,
                total_uncertainty=None,
                is_ood=bool(is_ood[i]),
                confidence=None,
                fallback_recommended=bool(fallback[i]),
                predictive_entropy=float(aleatoric[i]),
            ))

        return results


def calibrate_temperature(
    pipeline,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> float:
    """Find optimal temperature for calibration."""
    from scipy.optimize import minimize_scalar

    probs = pipeline.predict_proba(X_val)[:, 1]

    def nll(t):
        logits = np.log(probs / (1 - probs + 1e-8) + 1e-8)
        scaled = 1 / (1 + np.exp(-logits / t))
        eps = 1e-15
        return -np.mean(y_val * np.log(scaled + eps) + (1 - y_val) * np.log(1 - scaled + eps))

    result = minimize_scalar(nll, bounds=(0.01, 10.0), method="bounded")
    return result.x


def select_with_fallback(candidates, uncertainty_results, budget_seconds, fallback_policy="dependency_only"):
    """Fallback policies replace every flagged score and preserve metadata."""
    from dataclasses import replace

    from .selector import greedy_knapsack_selection
    if fallback_policy not in {"dependency_only", "coverage_only", "random"}:
        raise ValueError("Unknown fallback policy")
    if len(candidates) != len(uncertainty_results):
        raise ValueError("A prediction uncertainty result is required for every candidate.")
    rescored, reasons = [], {}
    for candidate, uncertainty in zip(candidates, uncertainty_results, strict=False):
        if uncertainty.fallback_recommended:
            if fallback_policy == "dependency_only":
                score = .9 if candidate.is_direct_candidate else .5/max(1, candidate.dependency_distance) if candidate.is_indirect_candidate else 0.
            elif fallback_policy == "coverage_only":
                score = candidate.coverage_fraction
            else:
                score = candidate.risk_score
            reason = f"[FALLBACK: {fallback_policy}]"
            candidate = replace(candidate, risk_score=score, scoring_mode=fallback_policy,
                explanation_parts=candidate.explanation_parts + [reason])
            reasons[candidate.test_file] = reason
        rescored.append(candidate)
    policy = "random" if reasons and fallback_policy == "random" else "risk_aware"
    result = greedy_knapsack_selection(rescored, budget_seconds, strategy=policy)
    return result.selected_tests, [f"{c.test_file}: {reasons[c.test_file]}" for c in result.selected_tests if c.test_file in reasons]
