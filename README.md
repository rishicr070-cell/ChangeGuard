# ChangeGuard

**Explainable regression-test selection, adaptive execution, and measured evaluation for Python repositories.**

[![CI](https://github.com/rishicr070-cell/ChangeGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/rishicr070-cell/ChangeGuard/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

ChangeGuard helps developers decide **which test files to run after a code change when testing time is limited**. It combines Git change analysis, Python import dependencies, earlier test outcomes, prior source coverage, and optional calibrated ML predictions. An adaptive runner executes the saved plan, tracks actual time, and can compare its results with a fresh full-suite run.

The project includes a browser workspace, Python CLI, FastAPI backend, data/training tools, reproducible experiments, reusable GitHub Action, and Docker deployment. The workflow supports explicit dependency fallback when trained models or historical evidence are absent.

> **Evidence status:** the expanded local corpus covers **100 Python repositories**, **1,317 tasks** and **19,409 test-file labels**. It combines natural-bug annotations with publisher-validated synthetic bug mutations. Five repository-held-out folds give calibrated F1 of roughly 0.48–0.50; the dependency baseline remains competitive. Universal prediction accuracy is not established. The separate runtime study has no natural failing target commits, so its failure-detection recall remains unavailable. See [model scope](MODEL_CARD.md) and [runtime measurements](evaluation/study/RESULTS.md).

## Contents

- [Problem and intended use](#problem-and-intended-use)
- [Capabilities](#capabilities)
- [Quick start](#quick-start)
- [Browser workspace](#browser-workspace)
- [Architecture and request lifecycle](#architecture-and-request-lifecycle)
- [Analysis, evidence, and features](#analysis-evidence-and-features)
- [Models and selection policies](#models-and-selection-policies)
- [Datasets and labels](#datasets-and-labels)
- [Collecting evidence and training](#collecting-evidence-and-training)
- [Execution and measurement](#execution-and-measurement)
- [Evaluation and published results](#evaluation-and-published-results)
- [Command-line reference](#command-line-reference)
- [API reference](#api-reference)
- [Configuration and storage](#configuration-and-storage)
- [Docker and GitHub integration](#docker-and-github-integration)
- [Repository guide](#repository-guide)
- [Engineering contribution and novelty](#engineering-contribution-and-novelty)
- [Testing and development](#testing-and-development)
- [Limitations and research directions](#limitations-and-research-directions)
- [Troubleshooting](#troubleshooting)
- [Documentation and license](#documentation-and-license)

## Problem and intended use

A change to a shared Python module may affect tests several imports away. Running every test can be expensive; selecting tests only by filename can miss indirect effects. Earlier failures, coverage and execution costs provide additional evidence, but are often incomplete on unfamiliar repositories.

ChangeGuard turns these signals into an inspectable test-file plan under an estimated time budget. Developers review the reasons, execute the plan deliberately, and measure the outcome. It supports local investigation, CI experiments, and reproducible ML evaluation.

For example, after changing a serializer, a plan can include its directly related tests and tests importing dependent modules. With valid history, coverage and a compatible model, ranking can also account for earlier failures and observed costs. The application reports whether it used ML or fallback and where duration estimates came from.

Targets must be **Git repositories containing Python code and pytest-compatible tests**. Inspection accepts a local Git path or a cloneable public GitHub URL. Dependency setup, historical compatibility, external services and test conventions vary. Accepting a URL does not guarantee successful execution or accurate predictions on that repository.

## Capabilities

| Area | Implemented behavior |
|---|---|
| Repository inspection | Resolve commits, discover source/tests, inspect Git history and Python imports |
| Change impact | Compare against the first parent, identify changed files/symbols, trace direct and indirect test relationships |
| Evidence | Collect earlier pytest outcomes/durations and source coverage; import explicitly labelled benchmark supervision |
| Prediction | Train conventional classifiers, calibrate probabilities, validate artifact schemas, detect some distribution shifts |
| Planning | Seven reproducible policies, explicit cost estimates, explanations and estimated-budget validation |
| Execution | Saved-plan validation, disposable worktrees, isolated environments, adaptive estimates and process-tree deadlines |
| Measurement | Actual outcomes, missed failures, disagreement checks, time savings, timelines and incomplete-run reasons |
| Workspace | Analyze, plan, execute, collect, train, evaluate, inspect reports and cancel jobs |
| Reproduction | Frozen manifests, immutable revisions, provenance hashes, CSV/JSON/HTML/Markdown reports and SVG charts |
| Delivery | Python package, composite GitHub Action, persistent Docker workspace and automated checks |

## Quick start

### Requirements

- Python **3.10+** and Git on `PATH`. CI tests Python 3.10/3.12 on Windows/Linux.
- Network access for dependencies, public clones or benchmark downloads.
- Target-specific dependencies for execution and evidence collection.
- Node.js/npm only for frontend development checks; Docker only for containers.

A CPU is sufficient for the standard application and tabular models. Optional neural experiments need extra libraries and may benefit from a GPU. Clones, historical environments and coverage can require substantial disk space; no universal hardware minimum has been validated.

### Install and launch

On Windows, double-click **`Start_ChangeGuard.bat`** in the project folder to
start the frontend/backend and open the browser automatically. Keep its console
open; press Ctrl+C to stop. It uses `.venv` when available, installs missing
dependencies on first startup, and reopens an already-running workspace.
For another port, run `Start_ChangeGuard.bat --port 8502`.
If a server is running older application code, the launcher asks you to stop its
console with Ctrl+C and relaunch; it will not silently reuse the outdated server.

```powershell
git clone https://github.com/rishicr070-cell/ChangeGuard.git
cd ChangeGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[ui,evaluation]"
python -m app.main
```

Open **http://localhost:8501**. Frontend and backend start together; there is no separate frontend build or backend command. Use `python -m app.main --port 8502` for another port.

If PowerShell activation is unavailable, use `.\.venv\Scripts\python.exe` instead of `python`. On Linux/macOS activate with `source .venv/bin/activate`, then run the same Python commands. Linux is tested in CI; macOS is outside the current matrix.

The public checkout excludes local datasets, target clones, trained Joblib binaries and execution history. Static analysis and dependency recommendations remain available. Collect evidence and train compatible artifacts to enable evidence-backed predictions.

### First analysis, plan, and execution

Replace the path below with a real Git repository. Run commands from the ChangeGuard environment:

```powershell
python -m changeguard.cli analyse --repo "D:\Projects\your-python-repo" --commit HEAD --output reports/repository.json
python -m changeguard.cli change-report --repo "D:\Projects\your-python-repo" --commit HEAD --output reports/change.json
python -m changeguard.cli recommend --repo "D:\Projects\your-python-repo" --commit HEAD --budget-seconds 120 --output reports/plan.json
python -m changeguard.cli run-selected --repo "D:\Projects\your-python-repo" --commit HEAD --recommendation reports/plan.json --output reports/execution.json
```

To inspect a public target:

```powershell
python -m changeguard.cli analyse --repo https://github.com/pallets/flask.git --commit HEAD
```

Inspection and recommendation do not execute target tests. `run-selected` does. Open JSON in an editor or the workspace Reports view; execution also writes a sibling browser-readable HTML report.

## Browser workspace

The frontend uses HTML, CSS, vanilla JavaScript and SVG. FastAPI serves it and its same-origin API in one process. There is no Streamlit or React runtime.

| View | Input/action | Output |
|---|---|---|
| Overview | Inspect assets and activity | Dataset scope, model inventory and job state |
| Change analysis | Repository and Git revision | Resolved commit, changes, symbols, graph and affected tests |
| Test planner | Budget, policy, model/evidence paths | Explained test-file plan, estimated costs, warnings and saved immutable context |
| Execution | Saved plan, environment and comparison options | Outcomes, stop reason, timings, logs, timeline and downloads |
| Model lab | Labelled CSV, collection/training/evaluation options | Progress, artifacts, held-out metrics and reliability evidence |
| Reports & activity | Search, inspect, restore or cancel | Persisted job results, logs, JSON/HTML downloads and restored context |

Changing planning inputs invalidates stale execution context; the backend independently validates the saved revision. Jobs expose real logs and cancellation. Collection failures retain partial results/warnings rather than displaying unconditional success. Environment setup, evidence collection, training and full-suite comparison are separate from the selected-execution budget. See [FRONTEND.md](FRONTEND.md).

## Architecture and request lifecycle

```text
Browser: app/static/index.html + workspace.js + workspace.css
    | create job / poll status / download artifacts
FastAPI: app/web.py
    | validates requests; returns job IDs
Persistent queue: app/jobs.py
    | launches python -m changeguard.cli ...
Analysis -> evidence validation -> scoring -> budgeted selection
    | saved immutable plan
Adaptive runner -> optional fresh full-suite comparison
    | JSON / HTML / logs / model and evaluation artifacts
Job API -> browser renders evidence and measured results
```

1. The browser sends an action to `POST /api/jobs`.
2. FastAPI/Pydantic validates types, bounds and action requirements. The queue persists a job and returns HTTP 202.
3. A worker launches the matching CLI subprocess. Repository resolution pins the target to a SHA; snapshot-based features avoid treating dirty working-tree content as historical source.
4. Analysis constructs change/dependency information. Planning joins eligible earlier evidence, validates models, scores candidates, applies fallback when required and saves the plan.
5. Execution validates repository/revision/files/costs, prepares a disposable checkout/environment and runs approved selected files.
6. The browser polls job status and reads results/logs/downloads. Jobs persist on disk; this is not a distributed task service.

**`app.web:app` is the current UI and job API.** `app.api:app` is a separate direct compatibility API for scripts; it is not needed to start the workspace. Both call the same core tooling.

| Layer | Technologies |
|---|---|
| Browser | HTML, CSS, vanilla JavaScript, SVG |
| Backend | FastAPI, Pydantic, Uvicorn, subprocess jobs |
| Analysis | Git CLI, Python AST, immutable snapshots, import graphs |
| Data/ML | CSV/JSON, NumPy, pandas, scikit-learn, Joblib, datasets import tooling |
| Test evidence | pytest, JUnit XML, coverage.py/pytest-cov |
| Reporting | JSON, CSV, HTML, Markdown, Matplotlib SVG |
| Optional research | PyTorch, PyTorch Geometric, Transformers, LightGBM |
| Delivery/checks | Docker, GitHub Actions, pytest, Ruff, scoped mypy, Playwright |

## Analysis, evidence, and features

`repo_analyser.py` opens/clones targets. `git_analyser.py` resolves commits/history. `git_snapshot.py` reads historical Git objects. `dependency_analyser.py` builds AST import relationships, and `change_analyser.py` compares the requested commit with its first parent.

Imports are best-effort dependencies, not a complete dynamic call graph. Plugins, dynamic imports, data files, generated code, environment variables and external services can affect tests without an import edge. Static discovery can include helper files inside test directories; the controlled runtime study restricts eligibility to files observed in the configured full-suite inventory.

### Evidence rules

| Evidence | Eligibility before prediction |
|---|---|
| Imports/change impact | Requested revision's source snapshot |
| Co-change activity | Earlier Git history, excluding the target commit |
| Prior test failures | Eligible ancestor observations; missing outcomes remain unknown |
| Durations | Earlier observations or valid coverage costs, aggregated to test files with disclosed provenance |
| Changed-line coverage | Matching repository identity and first-parent revision; stale/target mappings are not prior evidence |
| Benchmark labels | Explicitly identified supervision, not locally observed arbitrary-commit CI |

### Conventional model features

The ordered schema in `changeguard/model.py` contains:

| Feature | Meaning |
|---|---|
| `changed_source_file_count` | Number of changed Python source files |
| `test_imports_changed_file` | Direct changed-module import indicator |
| `test_is_direct_candidate` | Direct impact indicator |
| `test_is_indirect_candidate` | Transitive impact indicator |
| `dependency_distance` | Static graph distance from the change |
| `historical_cochange_frequency` | Prior source/test co-change activity |
| `historical_similar_change_failures` | Prior related failure evidence where available |
| `recent_failure_rate` | Failure frequency from eligible earlier observations |
| `expected_test_duration_seconds` | Observed or missing cost signal |
| `changed_file_history_count` | Earlier relevant file-change activity |
| `commit_message_similarity_to_prior_failure` | Prior failure-message similarity where available |
| `is_newly_added_file` | New-file indicator |
| `has_historical_test_data` | Presence of eligible history |
| `coverage_for_changed_code` | Valid prior changed-line overlap |

Availability differs by source. The benchmark mostly contains static signals; coverage, duration and real CI histories remain sparse or absent. Missing numeric values are represented consistently, which does not create evidence. Model feature order/schema is checked before inference.

## Models and selection policies

### Conventional predictors

| Predictor | Implementation and role |
|---|---|
| Logistic Regression | Balanced classes, scaling and fixed seed; linear baseline |
| Random Forest | 300 trees, balanced classes and fixed seed; nonlinear baseline |
| Gradient Boosting | Balanced sample weights and fixed seed; boosted nonlinear baseline |
| Calibrated hybrid | Gradient Boosting plus dependency/history mixture, calibrated as a whole |

The hybrid's fixed underlying mixture is **70% classifier probability, 20% dependency score and 10% normalized history score**. These are implementation choices, not a learned graph architecture or proof of optimality.

Platt/isotonic calibration fits a later calibration window after the base estimator is fitted on earlier groups. The base is not refitted on calibration rows afterward. Threshold selection and calibration diagnostics are separate from independent test measurements.

An Isolation Forest guard fitted on training features can detect distribution shift and cause fallback. Low history, missing/corrupt bundles, incompatible feature schemas and unsuitable probabilities also trigger disclosed safeguards. Fewer than three eligible history observations normally prevents ML use. Experimental `--allow-cold-start` does not establish quality; distribution safeguards still apply.

**There are four conventional exported predictor bundles, not seven independently trained production predictors.** Seven is the number of selection policies. Models are local artifacts, not bundled in the public source.

### Optional research

| Module | Experiment | Evidence boundary |
|---|---|---|
| `gnn_model.py` | Heterogeneous graph helpers; current builder uses commit/file/test nodes and import/change/co-change edges | Some features are placeholders; complete ownership/call/coverage graphs and predictive benefit are not established |
| `code_embeddings.py` | Pretrained transformer code embeddings, default CodeBERT, and feature-combination helpers | Not a validated ChangeGuard failure predictor by itself |
| `learning_to_rank.py` | LightGBM LambdaMART, neural ranking and ranking losses | Needs separate grouped data, training, evaluation and promotion |
| `uncertainty.py` | Distribution/entropy tools and neural uncertainty helpers | Ambiguity is not correctness confidence; unknown quantities remain unavailable |

Install only needed extras: `python -m pip install -e ".[gnn]"`, `".[embeddings]"`, or `".[ltr]"`. Opening the UI does not train or activate these experiments.

### Selection policies

| Policy | Behavior |
|---|---|
| `hybrid` | Combined evidence ranking with production fallback safeguards |
| `risk_aware` | Risk/cost-aware greedy selection with direct-impact priority |
| `top_k` | At most K ranked files within estimated budget |
| `random` | Seeded random baseline over the candidate pool |
| `dependency_only` | Static impact baseline |
| `coverage_only` | Valid prior changed-line coverage baseline |
| `history_only` | Earlier failure/co-change baseline |

Selection is a greedy heuristic, not a guaranteed optimal knapsack solution. Unknown durations use a disclosed 10-second-per-file estimate unless configured otherwise or replaced by appropriate observed costs. Rounded-zero observations receive a labelled conservative fallback. Empty plans are possible when no positive evidence or affordable candidates exist.

Explanations expose signals, ranking, cost source, model/calibration status, low-history/distribution warnings and justified failure probabilities. Ranking scores, failure probabilities, predictive ambiguity and probability of being correct are different quantities. Recommendation-only precision/recall remain `null`; detection metrics require execution outcomes. See [TEST_SELECTION.md](TEST_SELECTION.md).

## Datasets and labels

### Expanded training corpus

The active local deployment uses `data/datasets/scope-100-reviewed.csv`: 100 canonical upstream repositories, 1,317 tasks, 19,409 file-level examples and 4,022 failing-file examples. The audit found zero duplicate repository/task/test-file keys. The corpus contains 335 aggregated natural-bug examples from the original 12 repositories and 19,074 validated mutation examples from 88 additional repositories.

[SWE-smith Python](https://huggingface.co/datasets/SWE-bench/SWE-smith-py) supplies publisher-validated bug-inducing patches and observed failing/passing test identities. The importer downloads hash-verified data, reads pinned upstream source snapshots without installing or executing them, verifies that mutations apply, and derives post-mutation dependency features. Invalid patches and unresolved test inventories are excluded. These are synthetic faults in real projects, not locally collected arbitrary-commit CI outcomes.

Models use five shared static signals so missing history in one source cannot identify its origin. Earlier local CI history, dynamic coverage and durations remain separate evidence. Evaluation keeps fitting, calibration and test repositories disjoint: each of five folds holds out 20 repositories, fits on 65 and calibrates on 15. Final exported classifiers fit on 80 repositories and calibrate on a separate 20. Mutation generation dates are unavailable; this is not a chronological study.

The local active receipt is `models/active-deployment.json`; it selects `models/scope-100-reviewed/calibrated/` and the matching evaluation report. Three uncalibrated baselines are saved separately. All seven exported variants passed probability and feature-invariance checks. Public checkouts do not include these ignored local assets.

```powershell
python -m changeguard.scope_dataset download --tasks-per-repo 12
python -m changeguard.scope_dataset build --target 100
python scripts/audit_dataset.py data/datasets/scope-100.csv --output reports/scope-100-rebuild/dataset-audit.json
python -m changeguard.scope_training --dataset data/datasets/scope-100.csv --folds 5 --report-dir reports/scope-100-rebuild --model-dir models/scope-100-rebuild/calibrated
python scripts/activate_training_scope.py models/scope-100-rebuild/deployment.json
```

Activation validates the dataset hash, seven artifacts, probability outputs, source-feature invariance and repository split boundaries before switching defaults. Restart the workspace after activation. Explicit model-directory settings continue to be respected.

The deployed `scope-100-reviewed.csv` preserves the reviewed subset of the original import: 10 ambiguous mutation tasks were removed (144 rows). Fresh imports use the stricter identity checks and may produce different counts. Use a new candidate/report directory for each experiment. Workspace training creates a separate candidate automatically; evaluation does not export models unless `--model-dir` is explicitly supplied. Training cannot overwrite the active model directory or its evaluation evidence. Cached folds must match both the dataset and the training protocol.

### Original natural-bug reference benchmark

| Item | Count |
|---|---:|
| Downloaded SWE-bench Lite tasks | 300 |
| Tasks with usable resolved rows | 294 |
| Repositories | 12 |
| Labelled commit/test rows | 22,779 |
| Positive/failing rows | 961 |
| Tasks retaining both observed classes | 251 |

Repositories are Astropy, Django, Matplotlib, Seaborn, Flask, Requests, Xarray, Pylint, pytest, scikit-learn, Sphinx and SymPy. The local CSV is `data/datasets/swe-bench-expanded.csv`; its summary records exclusions and counts.

[SWE-bench](https://github.com/SWE-bench/SWE-bench) is an existing software-engineering benchmark. ChangeGuard derives features from its revisions/patches and resolves `FAIL_TO_PASS` / `PASS_TO_PASS` identifiers into supervision. These labels describe benchmark tasks, not necessarily actual CI outcomes for arbitrary future commits. Ambiguous/unresolvable test identifiers are excluded rather than guessed.

Rows carry repository/task/commit identity, timestamp, test file, feature values, label availability and `label_test_failed`. Only available labels enter supervised training. Missing outcomes never become passing labels. Severe class imbalance makes raw accuracy misleading.

### Other evidence

- A manifest lists **200 candidate repositories**. Discovery is not successful collection or a trained 200-repository corpus.
- Real historical pytest pilots remain separate from benchmark supervision. Setup failures/timeouts are not passing examples.
- Prior coverage/durations can be joined with temporal/revision checks; they are not complete across the benchmark.
- The runtime cohort uses pinned ItsDangerous, Blinker and Packaging revisions. Earlier outcomes/parent coverage supply historical signals; target reference runs provide comparison identities/outcomes.
- Synthetic fixtures demonstrate integration and failure handling, separately labelled from natural failures.

`data/`, `models/`, `reports/` and `output/` are Git-ignored. Data collection requires network access, target-specific setup and storage. See [DATASETS.md](DATASETS.md).

## Collecting evidence and training

### Historical outcomes and coverage

```powershell
python -m changeguard.cli collect-outcomes --repo "D:\Projects\your-python-repo" --commit HEAD --history-limit 10 --install-command "-m pip install -e . pytest" --test-command "-m pytest" --timeout 900 --output data/outcomes/target.json
python -m changeguard.cli collect-coverage --repo "D:\Projects\your-python-repo" --commit "HEAD^" --output data/coverage/target-parent.json
python -m changeguard.cli build-dataset --repo "D:\Projects\your-python-repo" --history-limit 50 --outcomes data/outcomes/target.json --coverage data/coverage/target-parent.json --output data/datasets/target.csv
```

Customize installation/testing for the target; coverage also uses its configuration. `HEAD^` coverage is eligible when planning `HEAD`; each historical prediction needs its own valid prior evidence. Root commits have no parent coverage. Review collector summaries, persistent failures and environment-sensitive tests before training.

Coverage defaults to file-level execution contexts, matching the file-level selector and avoiding one context per parameterized case. Use `--context-granularity test` when individual-case coverage attribution is required. The workspace collects four revisions by default: the target is excluded from prediction, leaving up to three prior observations. Failed collection or unavailable history still triggers the documented fallback.

Historical case durations receive a configurable `budget.process_overhead_seconds` allowance (default 1 second per file). The adaptive runner learns startup overhead separately from test-body slowdown. Before running the plan, pytest collection identifies active files under the configured marker/options; excluded files and collection preparation time are reported explicitly. Static discovery follows configured test filename patterns and retains helper modules in the dependency graph without proposing them as test executables.

### Benchmark construction

```powershell
python -m changeguard.cli download-swe-bench-lite --limit-per-repository 300 --output data/benchmarks/swe-bench-lite-all.jsonl
python -m changeguard.cli build-swe-bench-dataset --records data/benchmarks/swe-bench-lite-all.jsonl --output data/datasets/swe-bench-expanded.csv
python scripts/audit_dataset.py data/datasets/swe-bench-expanded.csv --output reports/dataset-audit.json
```

To import an existing benchmark export's annotations:

```powershell
python -m changeguard.cli import-benchmark-outcomes --records data/benchmarks/swe-bench-lite-all.jsonl --repository pallets/flask --output data/outcomes/flask-benchmark.json
```

### Training and independent evaluation

```powershell
python -m changeguard.cli train --dataset data/datasets/swe-bench-expanded.csv
python -m changeguard.cli train-cross-project --dataset data/datasets/swe-bench-expanded.csv
python -m changeguard.cli train-calibrated --dataset data/datasets/swe-bench-expanded.csv --method platt --model-dir models/calibrated --report-dir reports/calibrated
python -m changeguard.cli evaluate-calibrated --dataset data/datasets/swe-bench-expanded.csv --method platt --model-dir models/calibrated --report-dir reports/calibrated
```

`train` performs uncalibrated temporal comparison; `train-cross-project` performs uncalibrated repository-held-out comparison. Calibrated training uses chronological train/calibration/test windows. Calibrated cross-project evaluation holds out repositories and can export deployable bundles.

Connected tasks/commits stay together. Dates are normalized before ordering and overlapping fitting windows are rejected. Runtime ML studies require training/calibration provenance older than the target and disjoint from its repository. Provenance includes repositories, dates, row counts/hashes; final target labels do not tune thresholds or calibration.

Use artifacts with prior evidence:

```powershell
python -m changeguard.cli recommend --repo "D:\Projects\your-python-repo" --commit HEAD --budget-seconds 120 --model-dir models/calibrated --outcomes data/outcomes/target.json --coverage data/coverage/target-parent.json --output reports/plan.json
```

Only load trusted Joblib artifacts: pickle-based formats can execute code. A compatibility loader preserves older serialized class locations without rewriting original bytes/hashes. See [MODEL_TRAINING.md](MODEL_TRAINING.md).

Corpus discovery and bounded collection are separate commands:

```powershell
python -m changeguard.corpus discover --output data/corpus/python-200.json --count 200
python -m changeguard.corpus collect --manifest data/corpus/python-200.json --output data/corpus/collected --limit 5 --commits 3 --timeout 300
```

Inspect manifest requirements and collection status. A repository list does not guarantee usable failures or generalization.

## Execution and measurement

The runner checks immutable commit identity, unique existing file paths and positive costs, then prepares a disposable worktree. Default execution installs dependencies in an isolated virtual environment. `--python` explicitly reuses a prepared interpreter and skips installation.

```powershell
python -m changeguard.cli run-selected --repo "D:\Projects\your-python-repo" --commit HEAD --recommendation reports/plan.json --outcomes data/outcomes/target.json --compare-full --full-timeout 600 --setup-timeout 300 --output reports/comparison.json
```

Eligible earlier observations supply median/p95 costs. The runner adds a planning margin, measures each file's wall time, adapts slowdown estimates and skips remaining files that no longer fit. It bounds launched processes by the remaining deadline and terminates their process trees on timeout. OS scheduling/termination latency is measured; this is not a hard real-time guarantee.

Ordinary adaptive execution prioritizes approved direct impacts and risk per conservative cost. Controlled studies preserve each method's ranking, including random order. The runner never silently adds unapproved files.

| Measurement | Meaning |
|---|---|
| Setup time | Preparation outside the selected-execution budget |
| Selected wall time | Actual selected execution, including per-file startup |
| Stop reason / remaining files | Completion, estimate/deadline exhaustion or infrastructure failure |
| Deadline overrun | Measured latency beyond the deadline |
| Detected/missed failures | IDs compared with a valid completed full reference |
| Reduction / savings | Observed comparison, retaining negative savings |
| Failure recall | Available only if a valid reference contains failures |
| Outcome disagreement | Potential ordering, flakiness, environment or validity issue |

Full comparison is separate and may exceed the selected budget. Invalid/incomplete references or inconsistent identities/outcomes prevent misleading metrics. A failing test does not prove the target commit introduced a regression; that requires a suitable parent baseline.

Execution CLI exits with 1 for selected assertion failure and 2 for selected infrastructure failure. Deadline incompleteness is explained in the report; CI applies stricter handling for incomplete plans and full-reference failures. See [EXECUTION.md](EXECUTION.md).

## Evaluation and published results

### Repository-held-out classification

Mean calibrated metrics across 12 held-out repository folds:

| Model | F1 | PR-AUC | Brier score |
|---|---:|---:|---:|
| Logistic Regression | 0.0753 | 0.0567 | 0.0337 |
| Random Forest | 0.0804 | 0.0780 | 0.0337 |
| Gradient Boosting | 0.0662 | 0.0635 | 0.0337 |
| Calibrated hybrid | 0.0873 | 0.0762 | 0.0336 |

These scores remain weak. Low Brier/ECE alone does not establish useful ranking under imbalance. Universal prediction quality and ML superiority over dependency analysis are not demonstrated.

### Measured execution

The registered study completed **54 valid trials**, seven methods and three held-out repositories, with two repetitions, random seeds 17/42/91 and 10-second selection budgets:

| Method | Repository-macro execution time saved |
|---|---:|
| Full suite | 0.00% |
| Random | -49.56% |
| Dependency only | 96.88% |
| Coverage only | 68.43% |
| History only | 100.00% |
| ML only | -30.11% |
| Hybrid | -1.11% |

**Every target reference suite passed.** Detection recall is unknown. History-only selected no files, so its apparent savings are not evidence of safe detection. Per-file startup can make selection slower than small suites. Analysis/scoring/setup are excluded from these execution savings. Three repositories produce wide uncertainty and weak generalization evidence.

[RESULTS.md](evaluation/study/RESULTS.md) records cohort SHAs, intervals and interpretation. [Trial CSV](evaluation/study/trial-results.csv), [model metrics](evaluation/study/benchmark-model-metrics.csv), [protocol/provenance](evaluation/study/protocol.json), and charts are versioned. Original measurement commit/hash identities are retained; reorganization does not create new performance evidence.

### Reproduce a controlled study

```powershell
python scripts/train_evaluation_models.py --dataset data/datasets/swe-bench-expanded.csv --output output/evaluation/models
python scripts/prepare_final_study.py --manifest examples/final-study.json --output output/evaluation/evidence --models output/evaluation/models
python -m changeguard.final_evaluation --manifest output/evaluation/evidence/manifest.json --output output/evaluation/study
```

Use a new study directory. Preparation supports `--resume` for unchanged inputs/commands. Reports record frozen manifest bytes, source/model/evidence hashes, SHAs, Python/OS, installation details and every attempt/exclusion. Missing methods remain visible. Repeats are averaged within commits and then repositories; intervals resample repository clusters.

Rerender without executing tests, or run a separately labelled synthetic demonstration:

```powershell
python -m changeguard.final_evaluation --render-existing output/evaluation/study/final-evaluation.json --output output/evaluation/rerender
python scripts/run_final_demo.py --output output/demo
```

The demo uses the current prepared interpreter and synthetic passing/failing fixtures, not natural failure evidence. See [EVALUATION.md](EVALUATION.md), [DEMO.md](DEMO.md), and [VIVA.md](VIVA.md).

## Command-line reference

`changeguard` and `python -m changeguard.cli` share the same entry point. Use `--help` on commands for complete options; `--config` selects an explicit YAML file.

| Command | Purpose |
|---|---|
| `analyse` | Repository, commit, discovery, imports and history |
| `change-report` | Changed symbols and affected tests |
| `collect-outcomes` | Historical pytest/JUnit results and costs |
| `collect-coverage` | Observed source-to-test contexts |
| `build-dataset` | Chronological feature rows with optional outcomes/coverage |
| `download-swe-bench-lite` | Bounded benchmark JSONL download |
| `import-benchmark-outcomes` | Explicit annotation import |
| `build-swe-bench-dataset` | Benchmark feature/label construction |
| `train` | Uncalibrated temporal classifier comparison |
| `train-cross-project` | Uncalibrated held-out repository comparison |
| `train-calibrated` | Chronological probability calibration/evaluation |
| `evaluate-calibrated` | Calibrated held-out evaluation and artifact export |
| `recommend` | Explained budgeted test-file plan |
| `run-selected` | Saved-plan execution and optional full comparison |
| `config init` | Repository or `--global` configuration |
| `config show` | Effective settings, optionally for `--repo` |

Separate module commands include `changeguard.corpus`, `changeguard.quality_experiment`, `changeguard.final_evaluation` and `changeguard.ci`.

Planner options include `--strategy`, `--top-k`, `--min-risk`, `--seed`, `--model-dir`, `--model-name`, `--dataset`, `--outcomes`, `--coverage`, `--unknown-duration-seconds`, and experimental `--allow-cold-start`. Execution supports `--install-command`, `--test-command`, `--setup-timeout`, `--full-timeout`, `--python`, and `--no-adaptive`.

## API reference

The workspace exposes interactive OpenAPI documentation at **http://localhost:8501/docs**.

| Method and route | Purpose |
|---|---|
| `GET /` | Browser workspace |
| `GET /health` | Health/readiness |
| `GET /api/workspace` | Repository/dataset/model inventory and defaults |
| `POST /api/jobs` | Submit `analyse`, `recommend`, `execute`, `collect`, `train`, or `evaluate` |
| `GET /api/jobs` | Recent persisted jobs |
| `GET /api/jobs/{id}` | Status, results, context and logs |
| `POST /api/jobs/{id}/cancel` | Request cancellation |
| `GET /api/jobs/{id}/files/{name}` | Allowed artifact download |
| `GET /api/reports` | Report inventory |
| `GET /api/report?path=...` | Allowed report inside storage root |

Example request body:

```json
{
  "action": "recommend",
  "repo": "https://github.com/pallets/flask.git",
  "commit": "HEAD",
  "budget_seconds": 120,
  "strategy": "hybrid",
  "unknown_duration_seconds": 10
}
```

Poll the returned job ID's route. Training/evaluation need an existing labelled dataset path; execution needs a saved plan job ID. OpenAPI and `JobRequest` describe every request field and bound.

The optional direct compatibility server starts with `uvicorn app.api:app --host 127.0.0.1 --port 8000`. Its routes are `/analyse`, `/change-report`, `/build-dataset`, `/collect-outcomes`, `/collect-coverage`, `/recommend`, `/train`, `/train-cross-project`, `/train-calibrated`, `/evaluate-calibrated`, `/download-swe-bench-lite`, `/build-swe-bench-dataset`, `/reports`, `/reports/{report_name}`, and `/models`. Consult its own `/docs`; these are distinct from the workspace job API. Blocking CLI calls run in worker threads, with a 600-second request cap and process-tree cleanup on timeout. Prefer workspace jobs for long collection/training tasks.

## Configuration and storage

Key-level precedence is **defaults < user `~/.changeguard.yml` < target repository `.changeguard.yml` < explicit `--config` < explicit CLI arguments**. Invalid keys/types, unsupported language/frameworks and invalid budgets are rejected.

```powershell
python -m changeguard.cli config init
python -m changeguard.cli config show --repo "D:\Projects\your-python-repo"
```

See [.changeguard.example.yml](.changeguard.example.yml):

| Section | Settings |
|---|---|
| `repository` | Relative roots, patterns, exclusions, install/test commands |
| `budget` | Default/minimum/maximum budgets |
| `model` | Directory, calibration, fallback policy, ambiguity threshold |
| `cache` | Enablement, directory, age and size limits |
| `telemetry` | Disabled; enabling unsupported telemetry is rejected |
| `language` / `framework` | Currently Python / pytest |

Install/test commands are arguments after the Python interpreter, such as `-m pip install -e . pytest`; they are not shell pipelines.

| Location | Contents |
|---|---|
| `data/repositories/`, `data/metadata/` | Cached clones and inspection metadata |
| `data/datasets/` | Feature CSVs and build summaries |
| `data/outcomes/`, `data/coverage/` | Collected/imported evidence |
| `models/` | Trusted local bundles; a validated active deployment takes precedence, otherwise the workspace prefers `models/calibrated/` |
| `reports/` | Analysis, plans, training and execution results |
| `reports/workspace/` | Persisted job state, logs and artifacts |
| `output/` | Local studies, diagnostic attempts and verification artifacts |
| `evaluation/study/` | Versioned portable measurements/provenance |

`CHANGEGUARD_DATA_DIR`, `CHANGEGUARD_MODELS_DIR`, and `CHANGEGUARD_REPORTS_DIR` override storage roots. Immutable snapshot caches are keyed by repository/SHA/configuration and atomically written, with pruning restricted to owned files. Clone reuse, AST and bounded Git-history caches reduce repeated work. Environment/coverage caches are not claimed as implemented.

This service executes target installation/test code and loads local artifacts. Use trusted repositories/models and an appropriately controlled environment. Worktrees and virtual environments isolate source/dependencies; they are not a security sandbox. The workspace is intended for localhost use and has no multi-user authentication/authorization layer.

## Docker and GitHub integration

### Docker

```powershell
docker compose up --build -d
docker compose logs -f
docker compose down
```

Compose publishes on localhost:8501, uses a persistent named volume and preserves stored assets across restarts. Set `CHANGEGUARD_PORT` for another host port. The image has a non-root runtime, health check, packaged frontend/API and hash-pinned Python 3.12 dependencies. Host models/data are not automatically included; fresh containers use fallback until compatible assets are supplied.

```powershell
docker build -t changeguard .
docker run --rm changeguard -m changeguard.cli --help
python scripts/docker_smoke.py
```

The smoke script checks actual build, CLI, selected/full execution, UI/assets and final reporting. Its receipt is `output/deployment/docker-verification.json`; missing Docker is not a passing verification. See [DEPLOYMENT.md](DEPLOYMENT.md).

### GitHub Action

`action.yml` is reusable. Copy [github_action.yml](github_action.yml) into a target's `.github/workflows/`, preserving a validated immutable action revision. Check out the target first and configure repository path, base/head, budget and optional full comparison.

The CI driver constructs a detached comparison commit with the head tree and base parent, covering multi-commit PR changes without modifying branches. Selection/execution share its SHA; base coverage is optional. JSON/HTML/Markdown summaries expose actual metrics, missing evidence, incompleteness and failures. Artifacts upload even after failure.

`.github/workflows/changeguard.yml` handles this project's PR/manual integration. Optional comments require `CHANGEGUARD_PR_COMMENTS=true` and run separately from target execution. Ordinary local public-clone use needs no GitHub token; corpus API discovery can encounter authentication/rate limits.

## Repository guide

```text
app/
  main.py                   UI + API launcher
  web.py                    Workspace routes and static serving
  jobs.py                   Persistent subprocess orchestration
  api.py                    Direct compatibility REST API
  static/                   Browser markup, styling and behavior
changeguard/
  cli.py                    Command-line entry point
  repo_analyser.py          Repository opening/cloning
  git_analyser.py           Revision resolution/history
  git_snapshot.py           Immutable historical source
  dependency_analyser.py    AST import graph
  change_analyser.py        Changed symbols and impact traversal
  test_discovery.py         Configured source/test discovery
  history_analyser.py       Historical relationship helpers
  feature_builder.py        Commit/test feature construction
  outcome_collector.py      Historical pytest/JUnit collection
  coverage_collector.py     Source coverage collection
  file_coverage_plugin.py   File-level pytest coverage contexts
  line_coverage.py          Revision/changed-line overlap checks
  benchmark_ingester.py     Benchmark outcome import
  benchmark_builder.py      Benchmark features/labels
  corpus.py                 Repository discovery/collection
  model.py                  Features, estimators and baselines
  calibrated_training.py    Temporal/held-out calibration and training
  calibration.py            Metrics, diagnostics and ablations
  artifacts.py              Trusted/compatible model loading
  uncertainty.py            Distribution and uncertainty helpers
  explainer.py              Structured explanations
  selector.py               Scoring and budgeted policies
  runner.py                 Environments, scheduling and deadlines
  evaluator.py              Selected/full comparison
  evaluation_provenance.py  Grouping and training boundary validation
  final_evaluation.py       Registered runtime studies and exports
  quality_experiment.py     Separate quality experiments
  gnn_model.py              Optional graph research
  code_embeddings.py        Optional representation research
  learning_to_rank.py       Optional ranking research
  config.py                 Storage constants/environment overrides
  config_manager.py         Validated settings merging
  cache.py                  Owned persistent snapshot cache
  ci.py                     PR/CI integration and reports
  utils.py                  Shared command/error/JSON helpers
scripts/                    Dataset audit, preparation, demos, smoke checks
tests/                      Pipeline, selection, calibration, execution, web and deployment
frontend/                   Browser tests and development tools
examples/                   Pinned study manifest
evaluation/study/           Portable results, charts and provenance
.github/workflows/          Automated checks and integration
```

Top-level `model.py` is a standalone research prototype with a different input schema and exports; it is not the application's training entry point. Use `changeguard.cli` for the supported workflow. `pyproject.toml` defines dependencies, extras and tooling; `setup.py` supports packaging. `requirements-runtime.lock` pins container dependencies; `requirements-advanced.txt` lists research extras.

## Engineering contribution and novelty

Regression-test selection is an established field. [pytest-testmon](https://www.testmon.org/) already selects affected tests from observed dependencies/coverage. ChangeGuard does not claim to invent affected-test selection, calibration, GNNs or deadline scheduling, and superiority over existing tools has not been established.

The project's contribution is an inspectable integration of:

1. **Revision-aware evidence fusion:** static impact, earlier outcomes, parent coverage and duration provenance joined with explicit identity/temporal validation.
2. **Explained abstention:** evidence, calibration and distribution status are exposed, with visible fallback for unsuitable ML.
3. **Adaptive measured execution:** validated saved plans, observed costs, process deadlines, stop reasons, missed-failure accounting and negative savings retained.
4. **Auditable experiments:** immutable cohorts, hashes, leakage-resistant grouping, independent baseline order, matched comparisons and repository-level uncertainty.
5. **End-to-end delivery:** one core workflow available through browser, CLI, API, GitHub Action and Docker.

These are defensible engineering/experimental contributions. A new algorithm or reliable predictive improvement needs stronger independent evidence. GNN code alone is not novelty.

An accurate resume description is: **“Built an explainable Python regression-test selection system integrating calibrated risk models, temporal evidence validation, adaptive pytest execution, a FastAPI web workspace, GitHub Actions and reproducible held-out evaluation.”** Quote measured scope and limitations instead of invented accuracy/speedup figures.

## Testing and development

```powershell
python -m pip install -e ".[ui,test,quality,evaluation]"
python -m pytest
python -m ruff check changeguard tests app scripts
python -m mypy --follow-imports=silent changeguard/config.py changeguard/config_manager.py changeguard/cache.py changeguard/ci.py
```

Browser development checks:

```powershell
cd frontend
npm ci
npx playwright install chromium
npm test
npm run check
```

Node is unnecessary for normal launch. Playwright exercises analysis, planning/execution, model/report interactions and saved logs in a real browser.

CI runs Windows/Linux Python tests, Ruff, scoped mypy, package build/metadata validation, browser tests, a real action fixture and Docker build/runtime checks. Strict typing currently covers the deployment/configuration boundary rather than every research module. Published verification receipts remain tied to exact tested commits; the badge links current runs.

[Implementation verification](https://github.com/rishicr070-cell/ChangeGuard/actions/runs/46127081852)
for commit `189f548c8799045084ed02eb43c91c579a7b5c4e` passed all nine CI jobs:
153 Python tests in each Windows/Linux matrix job, five browser tests, quality,
packaging, action integration and actual Docker build/runtime checks.

Contributions should reproduce the issue, preserve data/metric semantics, include appropriate checks and document material limitations. Do not turn infrastructure errors into passing labels, tune on final test outcomes, or replace unavailable metrics with flattering numbers. Keep datasets, binaries and credentials out of commits.

## Limitations and research directions

- **Quality:** held-out classifier scores remain weak; richer real CI evidence is needed.
- **Scope:** 12 benchmark repositories and three runtime targets are not all GitHub software; a discovery manifest is not a trained corpus.
- **Labels:** benchmark bug-fix annotations differ from arbitrary-commit CI; failure attribution needs parent comparisons.
- **Signals:** coverage/duration/flakiness/ownership/dynamic relationships remain sparse or incomplete.
- **Analysis:** dynamic imports and external state can escape static graphs; discovery can include helpers unless eligibility is constrained.
- **Granularity:** runtime selection is file-level, and repeated process/fixture startup can erase savings.
- **Budgets:** estimates/p95 are not guaranteed upper bounds; setup/reference execution is separate and deadline latency is measured.
- **Evaluation:** no natural failing target commits in the runtime cohort; detection recall remains unknown.
- **Research modules:** graph/embedding/ranking experiments need separate completion, fitting and independent ablations.
- **Deployment:** no hosted multi-user auth, distributed workers or adversarial-code sandbox.

Research directions include diverse independently held-out natural failures, repeated runs for flakiness, richer prior evidence, function-level selection, lower-overhead execution, and validated ranking/graph models. Judge success by failures detected versus actual time, not the number of models or discovered repositories. See [MODEL_QUALITY.md](MODEL_QUALITY.md).

## Troubleshooting

| Symptom | Check |
|---|---|
| Repository path does not exist | Replace example paths with a real Git directory or public URL; quote spaces |
| Package/module missing | Install with the same interpreter; use `python -m pip` in `.venv` |
| Port occupied | Use `python -m app.main --port 8502` |
| No models shown | Binaries are excluded; train bundles and select their directory |
| Fallback despite models | Inspect history count, schema, distribution status and warnings |
| Empty plan | Inspect roots, relevance, costs and budget; do not fabricate zero costs |
| No pytest-style tests found | Choose a repository with Python tests or correct its discovery configuration; extra budget cannot create missing tests |
| Coverage rejected | Check repository identity and first-parent revision; recollect incompatible mappings |
| Historical setup fails | Customize dependencies/commands and external services; read collector summaries |
| Negative time savings | Inspect per-file startup, fixtures and actual cost; retain the measured result |
| Recall unavailable | Reference has no failures or is incomplete/invalid; inspect comparison reasons |
| Long collection/evaluation | Inspect progress/logs; environments and historical suites are real work |
| Docker unavailable | Start/install Docker or inspect hosted checks; absence is not a verified pass |
| Stale UI plan | Restore the intended result or regenerate after changing inputs |

## Documentation and license

| Document | Scope |
|---|---|
| [FRONTEND.md](FRONTEND.md) | Workspace behavior and communication |
| [CODE_REVIEW.md](CODE_REVIEW.md) | Request connections, confirmed corrections and verification scope |
| [TEST_SELECTION.md](TEST_SELECTION.md) | Ranking, costs and safeguards |
| [MODEL_TRAINING.md](MODEL_TRAINING.md) | Models, calibration and inference |
| [DATASETS.md](DATASETS.md) | Data sources, collection and labels |
| [MODEL_CARD.md](MODEL_CARD.md) | Scope, quality and deployment constraints |
| [MODEL_QUALITY.md](MODEL_QUALITY.md) | Experiments and evidence gaps |
| [EXECUTION.md](EXECUTION.md) | Adaptive execution/comparison |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Configuration, CI and Docker |
| [EVALUATION.md](EVALUATION.md) | Registered studies and safeguards |
| [RESULTS.md](evaluation/study/RESULTS.md) | Published measured outcomes |
| [PROJECT_GUIDE.md](PROJECT_GUIDE.md) | Technical handoff and responsibilities |
| [DEMO.md](DEMO.md) / [VIVA.md](VIVA.md) | Demo flow and technical discussion |

Source is distributed under the [MIT License](LICENSE). Third-party repositories, benchmark records, dependencies and pretrained models retain their own licenses and attribution requirements.
