# ChangeGuard

ChangeGuard is a local-first, history-aware regression test selection project for
Python repositories. It recommends explainable test files under a time budget,
executes approved plans with adaptive deadlines, and measures paired selected/full
suite outcomes. Its web workspace connects analysis, planning, execution, models,
and reports.

Start the redesigned frontend and backend together:

```powershell
python -m pip install -e ".[ui]"
python -m app.main
```

Open **http://localhost:8501**. No separate backend command or frontend build is
needed. See [FRONTEND.md](FRONTEND.md) for the full workflow and UI verification.

## CI and Docker

The public source lives at [rishicr070-cell/ChangeGuard](https://github.com/rishicr070-cell/ChangeGuard).
See [PHASE9_IMPLEMENTATION.md](PHASE9_IMPLEMENTATION.md) for configuration,
the reusable GitHub Action, measured CI reports, and Docker verification.

```powershell
docker compose up --build -d
```

The container starts the UI and API together at http://localhost:8501. Local
training datasets and binary models are not bundled; fresh installations report
their absence and use dependency fallback. See [MODEL_CARD.md](MODEL_CARD.md).

## Final evaluation (Phase 10)

See [PHASE10_REVIEW.md](PHASE10_REVIEW.md) for confirmed issues, corrections,
the frozen three-repository study, independent model provenance and output formats.
The final runner compares full-suite, random, dependency, coverage, history,
ML-only and production hybrid methods without treating missing evidence as success.

```powershell
python -m pip install -e ".[evaluation]"
python scripts/run_final_demo.py --output output/final-demo-01
```

The demo is explicitly synthetic. For real evidence, follow the collection and
study commands in the review. Final reports export JSON, CSV, HTML, Markdown and
standalone research charts. See [DEMO.md](DEMO.md) and [VIVA.md](VIVA.md).

The completed study's [measured results](evaluation/phase10/RESULTS.md) include
all trials, portable provenance and charts. Failure-detection quality remains
unestablished in the all-passing runtime cohort; the separate classification
benchmark still shows weak model quality.

## Phase 1 command

```powershell
python -m changeguard.cli analyse --repo "C:\path\to\python-repo" --commit HEAD
```

To clone and inspect a public repository:

```powershell
python -m changeguard.cli analyse --repo https://github.com/org/repository.git --commit HEAD
```

The command prints a JSON report. Use `--output reports/analysis.json` to save it.
Remote cloning requires `git` and network access. Local analysis requires a Git
repository. Target tests are never run by this command.

## What Phase 1 reports

- Resolved repository and commit metadata
- Python source and pytest-style test files
- Files changed by the selected commit
- Recent Git history and changed files per commit
- Static file-level import dependencies
- Explainable source-to-test links from imports and conservative filename heuristics
- A local JSON metadata snapshot under `data/metadata/`

## Project status

Implemented: core analysis, real labelled dataset building, outcome and coverage
collection, seven selection strategies, calibrated ML evaluation, adaptive test
execution, and a connected web workspace. The current benchmark spans 12
repositories; universal prediction quality is not established. GitHub PR
integration and non-Python support need separate validation.

## Phase 2 change report

```powershell
python -m changeguard.cli change-report --repo "C:\path\to\python-repo" --commit HEAD --output reports\change-report.json
```

This compares the commit with its first parent, identifies changed Python symbols
and imports, then traces static dependency paths to direct and indirect test
candidates. It never runs the target tests.

## Phase 3 historical dataset

```powershell
python -m changeguard.cli build-dataset --repo "C:\path\to\python-repo" --history-limit 50
```

This writes a chronological CSV under `data/datasets/` and a JSON summary beside
it. It never runs target tests. To provide previously collected outcomes, use
`--outcomes path\to\outcomes.json`; see `changeguard.feature_builder.load_outcomes`
for the expected JSON shape. Without these outcomes, Phase 3 marks all labels as
unknown and activates the conservative dependency-only fallback for future phases.

## Phase 4 model training

Phase 4 trains Logistic Regression, Random Forest, and Gradient Boosting only
when the Phase 3 dataset contains real historical passed/failed test outcomes. It
also evaluates dependency-only, history-only, coverage-only, and hybrid
ChangeGuard approaches on the newest chronological split.

```powershell
python -m changeguard.cli train --dataset data\datasets\labelled-history.csv
```

Models are stored under `models/`. The comparison report is written to
`reports/phase4-model-comparison.json`. A dataset without labels stops with a
clear error instead of fabricating model results.

## Historical outcome collection

This command is opt-in: it creates disposable Git worktrees, installs a target
repository's dependencies in a separate virtual environment, and runs its
pytest suite for selected historical commits. It records observed test outcomes
and durations; it does not invent failures when setup fails.

```powershell
python -m changeguard.cli collect-outcomes --repo "https://github.com/pallets/flask.git" --history-limit 5 --output data\outcomes\flask.json
```

Different repositories may need a repository-specific `--install-command` or
`--test-command`.

## Real benchmark outcome ingestion

For cross-project training, ChangeGuard can import a downloaded SWE-bench-style
JSONL export. Its `FAIL_TO_PASS` and `PASS_TO_PASS` annotations are provenance
labelled as benchmark supervision; they must not be presented as locally executed
CI results.

```powershell
python -m changeguard.cli import-benchmark-outcomes --records data\benchmarks\swe-bench.jsonl --repository pallets/flask --output data\outcomes\flask-swebench.json
```

## Development

Phase 7 adds `run-selected`, adaptive execution deadlines and measured full-suite
comparisons. See [PHASE7_IMPLEMENTATION.md](PHASE7_IMPLEMENTATION.md) for commands,
environment setup, reports and measurement limitations.

```powershell
python -m pytest -q
```

## Web UI and REST API

Phase 6 calibrated artifacts, independent evaluation, structured explanations,
distribution checks and reliability charts are documented in
[PHASE6_FIXES.md](PHASE6_FIXES.md). Use `models/phase6-v2` for the verified
calibrated bundles. Failure probability is distinct from correctness confidence.

Phase 5 now supports seven budgeted selection strategies, prior changed-line
coverage, measured duration sources, explicit low-history fallback, and model
artifact validation. See [PHASE5_FIXES.md](PHASE5_FIXES.md) for behaviour,
compatibility changes, and CLI examples. Recommendation score summaries are not
measured regression recall or precision. Evidence collection is an explicit action
in the workspace; initial/root commits have no parent coverage and use fallback.

Launch the replacement web workspace (frontend and API in one process):

```powershell
python -m app.main
# Optional alternative port:
python -m app.main --port 8502
```

The new frontend calls same-origin `/api` routes in `app/web.py`. The old
Streamlit UI has been removed. The legacy API remains available for scripts
that already use its endpoints; it is not needed to launch the web workspace:

```powershell
uvicorn app.api:app --reload
```

Advanced Phase 7 experiments (GNN, code embeddings, and learning-to-rank) are
optional and deliberately isolated from the core CLI. Install their heavy
dependencies only when needed:

```powershell
python -m pip install -r requirements-advanced.txt
```

## Research position

ChangeGuard is not presented as the first regression test selection system. The
project explores an open, reproducible Python-focused integration of change and
dependency analysis, history, budgeted selection, explanation, calibrated confidence,
and temporal/cross-project evaluation.

