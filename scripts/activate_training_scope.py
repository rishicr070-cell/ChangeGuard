"""Switch defaults only after validating all expanded model artifacts."""
import argparse
import json
from pathlib import Path

from changeguard.deployment import activate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("receipt", type=Path)
args = parser.parse_args()
receipt = activate(args.receipt)
print(json.dumps({"active_model_dir": receipt["model_dir"], "repositories": receipt["summary"]["repository_count"],
                  "fitting": receipt["base_fit_repositories"], "calibration": receipt["calibration_repositories"],
                  "checks": receipt["activation_checks"]}, indent=2))
