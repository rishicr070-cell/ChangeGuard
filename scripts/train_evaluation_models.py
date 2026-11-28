"""Fit provenance-bearing study artifacts without replacing deployed models."""

import argparse
import hashlib
from pathlib import Path

import joblib

from changeguard.calibrated_training import (
    HybridProbabilityModel,
    calibrate_fitted,
    fit_bundle,
    temporal_partition,
)
from changeguard.model import _labelled, _matrix, _pipelines, load_dataset


def train(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = _labelled(load_dataset(dataset))
    training, calibration = temporal_partition(rows)
    for name, template in _pipelines().items():
        bundle, _, fitted = fit_bundle(template, training, calibration, "platt")
        bundle["source_dataset_sha256"] = hashlib.sha256(dataset.read_bytes()).hexdigest()
        joblib.dump(bundle, output / f"{name}_calibrated.joblib")
        if name == "gradient_boosting":
            hybrid, _, _ = calibrate_fitted(
                HybridProbabilityModel(fitted, _matrix(training)), training, calibration, "platt"
            )
            hybrid["source_dataset_sha256"] = bundle["source_dataset_sha256"]
            joblib.dump(hybrid, output / "changeguard_hybrid_calibrated.joblib")
        print(f"Prepared study artifact: {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.dataset, args.output)
