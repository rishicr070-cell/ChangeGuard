"""Read completed local model deployment receipts without loading pickle files."""
import json
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import MODELS_DIR, PROJECT_ROOT, REPORTS_DIR

BASELINE_NAMES = {"logistic_regression", "random_forest", "gradient_boosting"}
CALIBRATED_NAMES = {name + "_calibrated" for name in BASELINE_NAMES} | {"changeguard_hybrid_calibrated"}


def absolute(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def model_names(receipt: dict, key: str, expected: set[str]) -> list[str]:
    names = receipt[key]
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names) or len(names) != len(expected) or set(names) != expected:
        raise ValueError(f"Invalid deployment model list: {key}")
    return names


def candidate_model_directory() -> Path:
    """New training runs never write into deployed inference artifacts."""
    return MODELS_DIR / "candidates" / uuid4().hex / "calibrated"


def protect_active_directory(directory: Path) -> None:
    receipt = active_model_deployment()
    if receipt:
        active = absolute(receipt["model_dir"])
        requested = Path(directory).resolve()
        if requested == active or requested == active.parent / "baselines":
            raise ValueError("Training cannot overwrite active models; choose a new candidate model directory")


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def active_model_deployment(root: Path = MODELS_DIR) -> dict[str, Any]:
    root = Path(root)
    try:
        receipt = json.loads((root / "active-deployment.json").read_text(encoding="utf-8"))
        directory = absolute(receipt["model_dir"])
        if not directory.is_relative_to(root.resolve()) or not directory.is_dir():
            return {}
        names = model_names(receipt, "calibrated_models", CALIBRATED_NAMES)
        baseline_names = model_names(receipt, "baseline_models", BASELINE_NAMES)
        summary = receipt["summary"]
        if not isinstance(summary, dict) or type(summary["repository_count"]) is not int or summary["repository_count"] < 1:
            return {}
        if not re.fullmatch(r"[0-9a-f]{64}", summary["dataset_sha256"]):
            return {}
        report = absolute(receipt["evaluation_report"])
        if not report.is_relative_to(REPORTS_DIR.resolve()) or not report.is_file():
            return {}
        for name in names:
            path = (directory / (name + ".joblib")).resolve()
            if not path.is_relative_to(directory) or not path.is_file():
                return {}
        for name in baseline_names:
            path = (directory.parent / "baselines" / (name + ".joblib")).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                return {}
        return {**receipt, "model_dir": str(directory), "evaluation_report": str(report)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def default_model_directory() -> str:
    receipt = active_model_deployment()
    return str(receipt["model_dir"]) if receipt else str(MODELS_DIR)


def activate(receipt_path: Path) -> dict[str, Any]:
    """Validate a finished local experiment before switching any defaults."""
    import hashlib

    import joblib
    import numpy as np

    from .model import FEATURE_COLUMNS, _matrix, load_dataset
    from .scope_training import shared_signal_rows

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    calibrated_names = model_names(receipt, "calibrated_models", CALIBRATED_NAMES)
    baseline_names = model_names(receipt, "baseline_models", BASELINE_NAMES)
    directory = absolute(receipt["model_dir"])
    if not directory.is_relative_to(MODELS_DIR.resolve()):
        raise ValueError("Deployment must stay within the configured model directory")
    dataset, report_path = absolute(receipt["dataset"]), absolute(receipt["evaluation_report"])
    if not report_path.is_relative_to(REPORTS_DIR.resolve()):
        raise ValueError("Evaluation receipt must be in the configured reports directory")
    rows = load_dataset(dataset)
    repositories = {row["repository_id"] for row in rows}
    if len(repositories) != receipt["summary"]["repository_count"]:
        raise ValueError("Dataset repository count differs from the deployment receipt")
    data_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if data_hash != receipt["summary"]["dataset_sha256"]:
        raise ValueError("Dataset content changed after training")
    evaluation = json.loads(report_path.read_text(encoding="utf-8"))
    if evaluation["dataset_sha256"] != data_hash:
        raise ValueError("Evaluation used a different dataset")
    held_out = []
    for fold in evaluation["folds"]:
        sets = [set(fold[key]) for key in ("training_repositories", "calibration_repositories", "test_repositories")]
        if any(sets[a] & sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Repository leakage in the evaluation receipt")
        if any(not group for group in sets) or set.union(*sets) != repositories:
            raise ValueError("Incomplete repository partitions in the evaluation receipt")
        if any(len(fold[key]) != len(group) for key, group in zip(("training_repositories", "calibration_repositories", "test_repositories"), sets, strict=True)):
            raise ValueError("Duplicate repository identities in the evaluation receipt")
        held_out.extend(fold["test_repositories"])
    if len(held_out) != len(repositories) or set(held_out) != repositories:
        raise ValueError("Held-out folds do not cover each repository exactly once")
    sample = [row for row in rows if row["label_provenance"] == "swe_bench_natural_bug_file_aggregate"]
    sample += [rows[index] for index in np.linspace(0, len(rows)-1, 200, dtype=int)]
    checked = []
    final_fit = None
    final_calibration = None
    hashes = {}
    # Validate every artifact path and optional recorded fingerprint before any
    # pickle is loaded. Activation only accepts trusted, locally trained bundles.
    for folder, names in ((directory, calibrated_names), (directory.parent / "baselines", baseline_names)):
        for name in names:
            path = (folder / (name + ".joblib")).resolve()
            if not path.is_relative_to(MODELS_DIR.resolve()) or not path.is_file():
                raise ValueError("Model artifact is missing or escapes the configured model directory")
            expected = receipt.get("artifact_sha256", {}).get(str(path.relative_to(MODELS_DIR)))
            if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Model artifact differs from its recorded fingerprint")
    for folder, names in ((directory, calibrated_names), (directory.parent / "baselines", baseline_names)):
        for name in names:
            path = folder / (name + ".joblib")
            if not path.resolve().is_relative_to(MODELS_DIR.resolve()):
                raise ValueError("Model artifact escapes the configured model directory")
            bundle = joblib.load(path)
            if bundle["features"] != FEATURE_COLUMNS or bundle["dataset_sha256"] != data_hash:
                raise ValueError(f"Artifact schema/dataset mismatch: {name}")
            prediction = bundle["pipeline"].predict_proba(_matrix(sample))
            projected = bundle["pipeline"].predict_proba(_matrix(shared_signal_rows(sample)))
            if prediction.shape != (len(sample), 2) or projected.shape != prediction.shape or not np.isfinite(prediction).all() or ((prediction < 0) | (prediction > 1)).any() or not np.allclose(prediction.sum(axis=1), 1):
                raise ValueError(f"Invalid probabilities: {name}")
            if not np.allclose(prediction, projected):
                raise ValueError(f"Artifact depends on source-specific missing features: {name}")
            if folder == directory:
                fitted, calibration = set(bundle["training_repositories"]), set(bundle["calibration_repositories"])
                if fitted & calibration or fitted | calibration != repositories:
                    raise ValueError(f"Deployment fitting/calibration scope mismatch: {name}")
                if not fitted or not calibration or (final_fit is not None and (fitted != final_fit or calibration != final_calibration)):
                    raise ValueError(f"Inconsistent fitting/calibration scope: {name}")
                final_fit, final_calibration = fitted, calibration
            elif set(bundle["training_repositories"]) != final_fit:
                raise ValueError(f"Baseline fitting scope mismatch: {name}")
            hashes[str(path.relative_to(MODELS_DIR))] = hashlib.sha256(path.read_bytes()).hexdigest()
            checked.append(name)
    if len(checked) != 7:
        raise ValueError("Expected three baseline and four calibrated model variants")
    receipt.update(model_dir=str(directory), dataset=str(dataset), evaluation_report=str(report_path), artifact_sha256=hashes,
                   activation_checks={"artifacts_checked": checked, "prediction_rows": len(sample),
                                      "held_out_repositories_checked": len(held_out), "source_feature_invariance": True})
    active = MODELS_DIR / "active-deployment.json"
    atomic_json(active, receipt)
    return receipt
