"""Load trusted local model bundles, including older serialized class paths."""

import sys
from pathlib import Path
from typing import Any

import joblib


def load_artifact(path: Path) -> Any:
    """Load a trusted bundle without invalidating existing fitted estimators.

    Joblib records Python module paths. Keep the former class location as an
    in-memory import alias so existing artifacts retain their original bytes
    and hashes after the training module is renamed. New exports use the
    current feature-based module name. This does not make untrusted pickle safe.
    """
    from . import calibrated_training

    sys.modules.setdefault("changeguard.phase6", calibrated_training)
    return joblib.load(path)
