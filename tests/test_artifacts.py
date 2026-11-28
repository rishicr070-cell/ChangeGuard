"""Serialized artifacts remain readable after training module reorganization."""

import sys

import joblib

from changeguard.artifacts import load_artifact
from changeguard.calibrated_training import HybridProbabilityModel


def test_legacy_serialized_class_path_resolves_without_rewriting_artifact(tmp_path, monkeypatch):
    path = tmp_path / "legacy.joblib"
    original = b"cchangeguard.phase6\nHybridProbabilityModel\n."
    path.write_bytes(original)
    monkeypatch.delitem(sys.modules, "changeguard.phase6", raising=False)
    assert load_artifact(path) is HybridProbabilityModel
    assert path.read_bytes() == original


def test_current_artifact_round_trip(tmp_path):
    path = tmp_path / "current.joblib"
    joblib.dump({"class": HybridProbabilityModel, "features": ["dependency_distance"]}, path)
    assert load_artifact(path) == {
        "class": HybridProbabilityModel,
        "features": ["dependency_distance"],
    }
