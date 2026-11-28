"""Build and exercise Docker: CLI, writable data, real execution and UI health."""
import argparse
import json
import shutil
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path


def run(*args: str) -> str:
    result = subprocess.run(list(args), check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args[:4])} exited {result.returncode}:\n{result.stdout[-6000:]}\n{result.stderr[-6000:]}")
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="changeguard:smoke-check")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = {"build": "not_run", "cli": "not_run", "execution": "not_run", "ui": "not_run"}
    container = "changeguard-smoke-" + uuid.uuid4().hex[:12]
    output = root / "output/deployment/docker-verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    started = False
    try:
        if not shutil.which("docker"):
            raise RuntimeError("Docker CLI/engine is unavailable. Install/start Docker or run the GitHub Docker check.")
        run("docker", "info")
        if not args.skip_build:
            subprocess.run(["docker", "build", "--tag", args.image, str(root)], check=True)
            report["build"] = "passed"
        else:
            report["build"] = "provided_image"
        assert "recommend" in run("docker", "run", "--rm", args.image, "-m", "changeguard.cli", "--help")
        report["cli"] = "passed"
        fixture_code = (root / "scripts/create_ci_fixture.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
        fixture_code += '\nimport sys\nfrom changeguard.ci import main\nmeta=create(Path("/tmp/fixture"))\ncode=main(["--repo",meta["repo"],"--base",meta["base"],"--head",meta["head"],"--budget-seconds","30","--compare-full","--python",sys.executable,"--output-dir","/var/lib/changeguard/reports/smoke"])\nassert code==0\nr=json.loads(Path("/var/lib/changeguard/reports/smoke/ci-result.json").read_text())\nassert r["selected_count"]==1\nassert r["execution"]["comparison"]["comparison_valid"]\n'
        run("docker", "run", "--rm", args.image, "-c", fixture_code)
        report["execution"] = "passed"
        final_code = fixture_code.split('\nimport sys\nfrom changeguard.ci import main', 1)[0]
        final_code += '\nimport sys\nfrom changeguard.final_evaluation import run_study\nmeta=create(Path("/tmp/fixture"))\np=Path("/var/lib/changeguard/reports/final-manifest.json")\np.write_text(json.dumps({"schema_version":1,"repetitions":1,"random_seeds":[42],"cases":[{"repository_id":"synthetic/docker","evidence_kind":"synthetic_fixture","repo":meta["repo"],"commit":meta["head"],"budget_seconds":30,"python_executable":sys.executable}]}))\nreport=run_study(p,Path("/var/lib/changeguard/reports/final"))\nassert report["readiness"]["valid_repositories"]==1\nassert Path("/var/lib/changeguard/reports/final/time-saved.svg").is_file()\n'
        run("docker", "run", "--rm", args.image, "-c", final_code)
        report["final_reporting"] = "passed"
        run("docker", "run", "--detach", "--name", container, "--publish", "127.0.0.1::8501", args.image)
        started = True
        address = run("docker", "port", container, "8501/tcp").splitlines()[0]
        deadline = time.monotonic() + 60
        while True:
            try:
                with urllib.request.urlopen(f"http://{address}/health", timeout=2) as response:
                    assert json.load(response)["status"] == "ready"
                break
            except (OSError, AssertionError):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Container UI did not become healthy") from None
                time.sleep(1)
        with urllib.request.urlopen(f"http://{address}/", timeout=5) as response:
            assert b"workspace.js" in response.read()
        with urllib.request.urlopen(f"http://{address}/assets/workspace.js", timeout=5) as response:
            assert response.status == 200
        report["ui"] = "passed"
        return 0
    except (OSError, RuntimeError, AssertionError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
        print(f"Docker verification incomplete: {exc}")
        if started:
            print(run("docker", "logs", container))
        return 2
    finally:
        if started:
            subprocess.run(["docker", "rm", "--force", container], check=False)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
