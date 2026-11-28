"""Collect real prior evidence, then write a new resolved final-study manifest."""

import argparse
import json
import subprocess
from pathlib import Path

from changeguard.coverage_collector import collect_coverage
from changeguard.git_analyser import first_parent
from changeguard.outcome_collector import collect_outcomes
from changeguard.repo_analyser import open_repository
from changeguard.utils import stable_id, write_json


def prepare(source, directory, models=None, resume=False):
    data = json.loads(source.read_text(encoding="utf-8"))
    if directory.exists() and any(directory.iterdir()) and not resume:
        raise ValueError("Use a new evidence directory")
    directory.mkdir(parents=True, exist_ok=True)
    existing = (
        json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if resume and (directory / "manifest.json").exists()
        else None
    )
    requested_cases = data["cases"]
    if existing:
        if any(existing.get(key) != data.get(key) for key in ("repetitions", "random_seeds")):
            raise ValueError("Resume requires the same study repetitions and random seeds")
        cases = {(case["repository_id"], case["commit"]): case for case in existing["cases"]}
        for case in requested_cases:
            key = case["repository_id"], case["commit"]
            prior = cases.get(key)
            if prior and any(
                prior.get(field) != case.get(field)
                for field in ("repo", "install_command", "test_command")
            ):
                raise ValueError("Collection commands changed; use a new evidence directory")
            cases[key] = {**(prior or {}), **case}
        data["cases"] = list(cases.values())
    requested = {(case["repository_id"], case["commit"]) for case in requested_cases}
    for case in data["cases"]:
        if (case["repository_id"], case["commit"]) not in requested:
            continue
        repo = open_repository(case["repo"]).path
        base = first_parent(repo, case["commit"])
        target = directory / stable_id(case["repository_id"] + case["commit"])
        target.mkdir(exist_ok=resume)
        errors = []
        if base:
            try:
                summary = collect_outcomes(
                    repo,
                    3,
                    target / "outcomes.json",
                    case["install_command"],
                    case.get("test_command", "-m pytest"),
                    180,
                    base,
                )
                case["outcomes_path"] = str((target / "outcomes.json").resolve())
                errors.extend(summary.get("collection_failures", []))
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append({"stage": "outcomes", "error": str(exc)})
            try:
                cached = (
                    json.loads((target / "coverage.json").read_text(encoding="utf-8"))
                    if resume and (target / "coverage.json").exists()
                    else {}
                )
                mapping = (
                    cached
                    if cached.get("coverage_mappings")
                    else collect_coverage(
                        repo,
                        base,
                        case.get("test_command", "-m pytest"),
                        case.get("coverage_timeout", 300),
                        install_command=case["install_command"],
                        context_granularity="file",
                    )
                )
                write_json(target / "coverage.json", mapping)
                case["coverage_path"] = str((target / "coverage.json").resolve())
                if not mapping.get("coverage_mappings"):
                    errors.append(
                        {
                            "stage": "coverage",
                            "error": "No observed source-line coverage mappings were produced",
                        }
                    )
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append({"stage": "coverage", "error": str(exc)})
        if models:
            case["ml_model"] = str((models / "gradient_boosting_calibrated.joblib").resolve())
            case["hybrid_model"] = str((models / "changeguard_hybrid_calibrated.joblib").resolve())
        write_json(target / "collection-status.json", {"errors": errors, "parent_sha": base})
        write_json(directory / "manifest.json", data)
        print(f"Prepared evidence: {case['repository_id']}; issues={len(errors)}", flush=True)
    return directory / "manifest.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    prepare(args.manifest, args.output, args.models, args.resume)
