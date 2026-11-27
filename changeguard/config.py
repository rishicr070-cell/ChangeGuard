"""Project paths and configuration constants."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CHANGEGUARD_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()
REPOSITORIES_DIR = DATA_DIR / "repositories"
REPORTS_DIR = Path(os.environ.get("CHANGEGUARD_REPORTS_DIR", PROJECT_ROOT / "reports")).expanduser().resolve()
MODELS_DIR = Path(os.environ.get("CHANGEGUARD_MODELS_DIR", PROJECT_ROOT / "models")).expanduser().resolve()
METADATA_DIR = DATA_DIR / "metadata"
DATASETS_DIR = DATA_DIR / "datasets"
DEFAULT_HISTORY_LIMIT = 50

