"""CI entry point: compare an entire base/head change and run a frozen plan."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def comparison_commit(repo: Path, head: str, base: str | None) -> tuple[str, str | None, str]:
    head_sha = git(repo, "rev-parse", "--verify", f"{head}^{{commit}}")
    if not base:
        parents = git(repo, "rev-list", "--parents", "-n", "1", head_sha).split()
        base = parents[1] if len(parents) > 1 else None
    if not base:
        return head_sha, None, head_sha
    base_sha = git(repo, "rev-parse", "--verify", f"{base}^{{commit}}")
    tree = git(repo, "rev-parse", f"{head_sha}^{{tree}}")
    # A detached synthetic commit gives the existing parent-based analyser the
    # complete PR diff. Its tree is exactly head; no branch or checkout is changed.
    env = {**os.environ, "GIT_AUTHOR_NAME": "ChangeGuard CI", "GIT_AUTHOR_EMAIL": "ci@changeguard.local",
        "GIT_COMMITTER_NAME": "ChangeGuard CI", "GIT_COMMITTER_EMAIL": "ci@changeguard.local"}
    synthetic = subprocess.run(["git", "-c", "commit.gpgSign=false", "commit-tree", tree, "-p", base_sha],
        cwd=repo, env=env, input=f"ChangeGuard comparison {base_sha}..{head_sha}\n", text=True, capture_output=True, check=True).stdout.strip()
    return head_sha, base_sha, synthetic


def cli(args: list[str], allowed: tuple[int, ...] = (0,)) -> int:
    result = subprocess.run([sys.executable, "-m", "changeguard.cli", *args], check=False)
    if result.returncode not in allowed:
        raise RuntimeError(f"ChangeGuard {args[0]} failed with exit code {result.returncode}")
    return result.returncode


def summary(report: dict[str, Any]) -> str:
    execution = report.get("execution", {})
    run = execution.get("selected_run", {})
    comparison = execution.get("comparison") or {}
    recall = comparison.get("regression_recall")
    saved = comparison.get("time_saved_seconds")
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")
    rows = {"Status": report.get("status"), "PR head": report.get("head_sha"),
        "PR base": report.get("base_sha") or "Root commit", "Analysis commit": report.get("analysis_commit_sha"),
        "Selected files": report.get("selected_count", "Unavailable"),
        "Estimated seconds": report.get("estimated_seconds", "Unavailable"),
        "Measured selected seconds": run.get("wall_time_seconds", "Not measured"),
        "Stop reason": run.get("stop_reason", "Unavailable"),
        "Observed failure recall": f"{recall:.1%}" if recall is not None else "Not measured",
        "Actual time saved (seconds)": f"{saved:.3f}" if saved is not None else "Not measured"}
    return "## ChangeGuard measured test selection\n\n| Measurement | Result |\n|---|---|\n" + "\n".join(f"| {label} | {cell(value)} |" for label, value in rows.items()) + "\n\nRuntime estimates are not guarantees. Recall requires a valid paired run with observed failures.\n"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--repo", type=Path, required=True)
    result.add_argument("--head", default="HEAD")
    result.add_argument("--base")
    result.add_argument("--budget-seconds", type=float, default=120)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--collect-coverage", action="store_true")
    result.add_argument("--compare-full", action="store_true")
    result.add_argument("--python", type=Path)
    result.add_argument("--model-dir", type=Path)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"status": "failed", "error": None}
    code = 2
    try:
        repo = args.repo.resolve()
        head, base, synthetic = comparison_commit(repo, args.head, args.base)
        report.update(head_sha=head, base_sha=base, analysis_commit_sha=synthetic)
        coverage = output / "coverage.json"
        if args.collect_coverage and base:
            cli(["collect-coverage", "--repo", str(repo), "--commit", base, "--output", str(coverage)])
        plan = output / "recommendation.json"
        options = ["recommend", "--repo", str(repo), "--commit", synthetic, "--budget-seconds", str(args.budget_seconds), "--output", str(plan)]
        if coverage.exists():
            options += ["--coverage", str(coverage)]
        if args.model_dir:
            options += ["--model-dir", str(args.model_dir)]
        cli(options)
        recommendation = json.loads(plan.read_text(encoding="utf-8"))
        report.update(selected_count=len(recommendation["selected_tests"]), estimated_seconds=recommendation["total_estimated_time"])
        options = ["run-selected", "--repo", str(repo), "--commit", synthetic, "--recommendation", str(plan), "--output", str(output / "execution.json")]
        if args.compare_full:
            options.append("--compare-full")
        if args.python:
            options += ["--python", str(args.python)]
        code = cli(options, (0, 1, 2))
        report["execution"] = json.loads((output / "execution.json").read_text(encoding="utf-8"))
        run = report["execution"]["selected_run"]
        if code == 0 and run["stop_reason"] != "plan_completed":
            code = 2  # An incomplete plan must not become a green CI result.
        if args.compare_full:
            paired = report["execution"].get("comparison") or {}
            if not paired.get("comparison_valid"):
                code = 2
            elif report["execution"].get("full_run", {}).get("exit_code") == 1 and code == 0:
                code = 1
        report["status"] = {0: "passed", 1: "tests_failed", 2: "incomplete_or_error"}[code]
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
    finally:
        (output / "ci-result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        markdown = summary(report)
        (output / "summary.md").write_text(markdown, encoding="utf-8")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
                stream.write(markdown)
        if os.environ.get("GITHUB_OUTPUT"):
            with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
                stream.write(f"report_dir={output.as_posix()}\nselected_count={report.get('selected_count', 0)}\nstatus={report['status']}\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
