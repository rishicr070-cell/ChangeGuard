"""Protect deployed inference artifacts and frozen evaluation evidence."""
import json
from pathlib import Path

import pytest

from changeguard import cli, deployment, scope_training


def test_cli_evaluation_has_no_implicit_model_export(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(cli, "_execute", lambda args: captured.append(args) or 0)
    assert cli.main(["evaluate-calibrated", "--dataset", str(tmp_path / "data.csv")]) == 0
    assert captured[-1].model_dir is None
    explicit = tmp_path / "export"
    assert cli.main(["evaluate-calibrated", "--dataset", "data.csv", "--model-dir", str(explicit)]) == 0
    assert captured[-1].model_dir == explicit
    assert cli.main(["train-calibrated", "--dataset", "data.csv"]) == 0
    assert captured[-1].model_dir.is_relative_to(deployment.MODELS_DIR / "candidates")


@pytest.mark.parametrize("names", [["../outside"], ["logistic_regression_calibrated"] * 4])
def test_activation_rejects_invalid_model_names_before_pickle_load(tmp_path, monkeypatch, names):
    import joblib
    receipt = tmp_path / "deployment.json"
    receipt.write_text(json.dumps({"calibrated_models": names}), encoding="utf-8")
    monkeypatch.setattr(joblib, "load", lambda path: pytest.fail("Invalid artifact list reached pickle loading"))
    with pytest.raises(ValueError, match="model list"):
        deployment.activate(receipt)


def test_invalid_active_report_falls_back_without_crashing(tmp_path):
    directory = tmp_path / "calibrated"
    directory.mkdir()
    receipt = {"model_dir": str(directory), "calibrated_models": sorted(deployment.CALIBRATED_NAMES),
        "baseline_models": sorted(deployment.BASELINE_NAMES), "summary": {"repository_count": 100, "dataset_sha256": "a" * 64}}
    for name in deployment.CALIBRATED_NAMES:
        (directory / f"{name}.joblib").touch()
    active = tmp_path / "active-deployment.json"
    for report in (None, str(tmp_path / "outside.json")):
        if report:
            receipt["evaluation_report"] = report
            Path(report).write_text("{}")
        active.write_text(json.dumps(receipt), encoding="utf-8")
        assert deployment.active_model_deployment(tmp_path) == {}


def test_active_artifacts_cannot_be_training_destinations(monkeypatch, tmp_path):
    active = tmp_path / "deployed" / "calibrated"
    monkeypatch.setattr(deployment, "active_model_deployment", lambda: {"model_dir": str(active)})
    for destination in (active, active.parent / "baselines"):
        with pytest.raises(ValueError, match="overwrite active"):
            deployment.protect_active_directory(destination)
    deployment.protect_active_directory(tmp_path / "candidate")


def test_changed_protocol_does_not_overwrite_frozen_snapshot(tmp_path, monkeypatch):
    dataset = tmp_path / "rows.csv"
    dataset.write_text("unused")
    rows = [{"repository_id": f"owner/repo{repo}", "task_id": f"task{repo}", "test_file": f"test_{label}.py",
             "label_available": "1", "label_test_failed": str(label)} for repo in range(50) for label in (0, 1)]
    monkeypatch.setattr(scope_training, "load_dataset", lambda path: rows)
    import hashlib
    summary = {"dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "row_count": 100, "repository_count": 50}
    dataset.with_suffix(".summary.json").write_text(json.dumps(summary))
    reports = tmp_path / "reports"
    reports.mkdir()
    snapshot = reports / "training-protocol.py"
    snapshot.write_text("frozen original")
    (reports / "fold-platt-0.json").write_text(json.dumps({"protocol_sha256": "old"}))
    with pytest.raises(ValueError, match="different training protocol"):
        scope_training.train(dataset, reports_dir=reports, export=False)
    assert snapshot.read_text() == "frozen original"


def test_split_validation_rejects_unknown_duplicate_and_exhaustive_cohorts():
    rows = [{"repository_id": str(repo), "label_test_failed": label} for repo in range(5) for label in (0, 1)]
    for held_out, count in ((["unknown"], 1), (["1", "1"], 1), (["1"], 4)):
        with pytest.raises(ValueError):
            scope_training.repository_partitions(rows, held_out, count)


def test_importer_does_not_silently_drop_unresolvable_failures():
    from changeguard.scope_dataset import file_labels
    with pytest.raises(ValueError, match="failing test identity"):
        file_labels({"FAIL_TO_PASS": ["unresolvable"], "PASS_TO_PASS": ["tests/test_ok.py::test_ok"]})


def test_failed_activation_never_rewrites_models_or_active_receipt(tmp_path, monkeypatch):
    import hashlib

    import joblib
    import numpy as np

    from changeguard.model import FEATURE_COLUMNS

    models, reports = tmp_path / "models", tmp_path / "reports"
    directory = models / "candidate" / "calibrated"
    directory.mkdir(parents=True)
    reports.mkdir()
    (directory.parent / "baselines").mkdir()
    monkeypatch.setattr(deployment, "MODELS_DIR", models)
    monkeypatch.setattr(deployment, "REPORTS_DIR", reports)
    active = models / "active-deployment.json"
    active.write_text('{"previous":"untouched"}')
    dataset = tmp_path / "data.csv"
    dataset.write_text("repository_id,label_test_failed,label_provenance\na,0,observed\nb,1,observed\nc,0,observed\nd,1,observed\n")
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    folds = [{"training_repositories": [other for other in "abcd" if other not in (repo, "abcd"[(i+1) % 4])],
              "calibration_repositories": ["abcd"[(i+1) % 4]], "test_repositories": [repo]} for i, repo in enumerate("abcd")]
    report = reports / "cross-project.json"
    report.write_text(json.dumps({"dataset_sha256": digest, "folds": folds}))
    receipt = {"model_dir": str(directory), "dataset": str(dataset), "evaluation_report": str(report),
               "summary": {"repository_count": 4, "dataset_sha256": digest},
               "calibrated_models": sorted(deployment.CALIBRATED_NAMES), "baseline_models": sorted(deployment.BASELINE_NAMES)}
    path = directory.parent / "deployment.json"
    path.write_text(json.dumps(receipt))
    artifacts = []
    for folder, names in ((directory, deployment.CALIBRATED_NAMES), (directory.parent / "baselines", deployment.BASELINE_NAMES)):
        for name in names:
            artifact = folder / (name + ".joblib")
            artifact.write_bytes(b"original")
            artifacts.append(artifact)

    class Predictor:
        def __init__(self, invalid=False):
            self.invalid = invalid

        def predict_proba(self, matrix):
            return np.ones((len(matrix), 1)) if self.invalid else np.tile([.2, .8], (len(matrix), 1))

    def load(artifact):
        return {"pipeline": Predictor(Path(artifact).name == "random_forest.joblib"), "features": FEATURE_COLUMNS,
                "dataset_sha256": digest, "training_repositories": list("abc"), "calibration_repositories": ["d"]}

    monkeypatch.setattr(joblib, "load", load)
    with pytest.raises(ValueError, match="Invalid probabilities"):
        deployment.activate(path)
    assert active.read_text() == '{"previous":"untouched"}'
    assert all(artifact.read_bytes() == b"original" for artifact in artifacts)
