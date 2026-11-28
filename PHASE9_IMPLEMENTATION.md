# Phase 9: CI, integration and deployment

## Current implementation

- `action.yml` is an actual composite action. It installs ChangeGuard from its
  own source rather than assuming the target project contains ChangeGuard.
- `changeguard/ci.py` resolves head and base safely and creates a detached
  comparison commit whose tree is exactly head and whose parent is base. This
  lets the existing analyser inspect every commit in a PR without changing a
  branch or checkout. The report records original head/base and comparison SHA.
- Optional coverage runs on base. Selection and execution share the immutable
  comparison commit. Execution uses the adaptive runner, not shell-expanded
  pytest filenames. Test failures, infrastructure failures and incomplete plans
  produce nonzero CI status. With full comparison enabled, full-suite assertion
  failures also fail CI even when selection missed them.
- JSON, HTML, Markdown summary and GitHub outputs use actual observed metrics.
  Unavailable recall stays unavailable. Artifacts upload even after failure.
- `.github/workflows/changeguard.yml` handles PR and manual triggers. Optional
  comments run in a separate job enabled by `CHANGEGUARD_PR_COMMENTS=true`, with
  no target code execution in the job holding PR write permission.
- `github_action.yml` is a consumer template pinned to a published, immutable
  ChangeGuard commit. It can be copied into another project's workflows directory.
- `.github/workflows/ci.yml` runs Windows/Linux tests, lint, a typed deployment
  boundary check, package validation, browser tests, real composite-action
  integration and Docker build/runtime checks on pull requests as well as pushes.

## Configuration and cache

Configuration merges individual keys: defaults < user YAML < target repository
YAML < explicit `--config` YAML < explicit CLI arguments. Unknown keys, invalid
types, unsupported language/frameworks and invalid budget bounds are rejected.
Source/test roots, patterns, exclusions, test/install commands, budgets, model
directory/calibration, fallback policy and predictive-ambiguity threshold are
connected to analysis/execution. Telemetry remains unimplemented and enabling it
fails explicitly rather than uploading anything.

`CHANGEGUARD_DATA_DIR`, `CHANGEGUARD_MODELS_DIR` and `CHANGEGUARD_REPORTS_DIR`
are honoured. Snapshot cache entries are immutable-SHA/config/repository keyed,
atomically written JSON. Age and byte limits prune only files inside the owned
`snapshots-v1` namespace. Disabled caching performs no cache reads or writes.
Clone reuse and in-memory AST caching already exist separately; environment and
coverage caches are not claimed as implemented. The broad legacy research code
is linted, but strict type checking currently covers the deployment/configuration
boundary; repository-wide strict type annotation remains separate work.

## Docker

```powershell
docker compose up --build -d
# Open http://localhost:8501. Use CHANGEGUARD_PORT to choose a different port.
docker compose logs -f
docker compose down
```

The multi-stage image includes the packaged frontend and API dependencies, runs
as a non-root user, uses writable persistent storage, and has a UI health check.
Compose publishes only on localhost and preserves data in a named volume.
Local trained models are not included in the image; populate its models volume
if needed. Fresh images use the explicit fallback path.

```powershell
docker build -t changeguard .
docker run --rm changeguard -m changeguard.cli --help
python scripts/docker_smoke.py
```

`requirements-runtime.lock` pins runtime dependencies and hashes for Python 3.12.
Regenerate with `uv pip compile pyproject.toml --extra ui --extra evaluation --python-version 3.12
--generate-hashes --output-file requirements-runtime.lock`.

The smoke script builds the image, checks the CLI, executes a real fixture with
a selected/full comparison inside the container, starts the UI, and checks health
and static assets. It writes `output/phase9/docker-verification.json`; absent
Docker is recorded as not verified, never passed. Hosted workflow logs are the
source of truth for Docker verification on a GitHub runner.
