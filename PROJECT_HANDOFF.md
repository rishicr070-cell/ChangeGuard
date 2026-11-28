# ChangeGuard - Complete Project Handoff

> Historical snapshot. Phase counts, test counts and pending-work lists below
> describe an earlier implementation. Start with README.md, PHASE9_IMPLEMENTATION.md
> and PHASE10_REVIEW.md for the current product, verification and limitations.

## 1. Project identity

**Post-audit note (latest):** The core Phase 1-4 pipeline is verified. The
experimental Phase 5/6 commands now compile, are import-safe without research
extras, and have targeted regression coverage, but they still need real
multi-repository coverage collection and end-to-end evaluation before they can
be described as completed research results. Phase 7 remains optional research
scaffolding, not a trained/deployed capability.

**Name:** ChangeGuard

**Problem:** Running every test after every Git change can be slow. ChangeGuard is a Python-focused, local-first regression-test-selection system. Given a repository and a commit, its intended final behaviour is to rank tests most likely to expose a regression, explain why, and choose a high-value subset within a CI time budget.

**Current truth:** ChangeGuard is a working research prototype. It can analyse Python Git repositories, construct labelled datasets, collect local pytest outcomes, build real SWE-bench benchmark data, and train/evaluate three global ML classifiers. It is **not yet a production-quality model for every GitHub repository**.

**Current supported scope:** Python repositories with Git history and pytest-style test layouts. Non-Python languages, arbitrary test frameworks, private repositories without local access, and universal GitHub support are not implemented.

## 2. Architecture and data flow

1. User supplies a local Git path or public Git URL and a commit.
2. `repo_analyser.py` opens/clones the repository.
3. `git_analyser.py` resolves the commit and reads changed files and history.
4. `test_discovery.py` discovers Python source and pytest-style test files.
5. `dependency_analyser.py` builds an AST import graph and explainable source-to-test links.
6. `change_analyser.py` compares a commit with its first parent, identifies changed classes/functions/imports, and traces direct/indirect test impact.
7. `feature_builder.py` produces chronological commit-test feature rows from history and previously collected outcomes.
8. `outcome_collector.py` can execute selected historical commits in isolated Git worktrees and record pytest/JUnit results and test durations.
9. `benchmark_builder.py` converts SWE-bench Lite tasks into provenance-labelled cross-project training rows.
10. `model.py` trains Logistic Regression, Random Forest, and Gradient Boosting; evaluates dependency/history/hybrid baselines; and saves model artifacts.
11. Future phases will add coverage, calibrated probabilities, budgeted test selection, UI, and CI/PR integration.

## 3. Repository layout

- `changeguard/` - active implementation.
- `changeguard/cli.py` - command-line entry point.
- `changeguard/model.py` - active ML feature schema, training, evaluation, and persistence.
- `model.py` at repository root - a separate Claude-authored reference prototype; it is not connected to the CLI because it expects a different schema. Preserve it unless deliberately merged later.
- `tests/test_phase1.py` - automated regression tests for implemented functionality.
- `data/repositories/` - cached/cloned public repositories; ignored by Git.
- `data/outcomes/` - local historical pytest/JUnit results; ignored by Git.
- `data/benchmarks/` - exported SWE-bench records; ignored by Git.
- `data/datasets/` - generated CSV datasets and summaries; ignored by Git.
- `models/` - trained Joblib model artifacts; ignored by Git.
- `reports/` - JSON outputs and metric reports.
- `requirements.txt` - core dependencies: pytest, scikit-learn, datasets.

## 4. Completed work by phase

### Phase 0 - project redesign and research framing (complete)

- Reframed the original technical-debt idea into ChangeGuard, a stronger AIML project.
- Defined a defensible novelty direction: combine static change impact, Git-history evidence, observed CI evidence, coverage evidence, explainability, uncertainty/calibration, and a CI time-budget optimiser.
- Important novelty position: **GNN alone is not the novelty.** The novelty is the end-to-end, leakage-aware, explainable decision system and its measured comparison against simpler baselines.

### Phase 1 - repository inspection and static dependency analysis (complete)

- Opens local Git repositories.
- Clones public Git repositories when given an HTTPS Git URL.
- Resolves a requested commit (default `HEAD`).
- Extracts commit metadata, changed paths, and recent Git history.
- Discovers Python source files and pytest-style tests.
- Builds a file-level AST import dependency graph.
- Links test files to source files by imports.
- Adds conservative filename links, explicitly marked as heuristic evidence.
- Produces a structured JSON analysis report.
- Does **not** run a target repository's tests during ordinary `analyse`.

CLI:

```powershell
python -m changeguard.cli analyse --repo "C:\path\to\repo" --commit HEAD --output reports\analysis.json
```

### Phase 2 - change-aware impact report (complete)

- Compares the selected commit to its first parent.
- Correctly handles merge commits using the first-parent diff.
- Detects modified Python functions/classes and import changes.
- Finds direct test candidates and indirect candidates using reverse dependency traversal.
- Calculates dependency distance from changed source to test.
- Emits explanations for why each candidate test was selected.
- Still static only: it does not execute target tests.

CLI:

```powershell
python -m changeguard.cli change-report --repo "C:\path\to\repo" --commit HEAD --output reports\change-report.json
```

### Phase 3 - historical feature dataset (complete implementation)

- Builds one chronological row per commit-test pair.
- Ensures historical signals are derived only from earlier commits, avoiding future leakage.
- Current feature columns:
  - `changed_source_file_count`
  - `test_imports_changed_file`
  - `test_is_direct_candidate`
  - `test_is_indirect_candidate`
  - `dependency_distance`
  - `historical_cochange_frequency`
  - `historical_similar_change_failures`
  - `recent_failure_rate`
  - `expected_test_duration_seconds`
  - `changed_file_history_count`
  - `commit_message_similarity_to_prior_failure`
  - `is_newly_added_file`
  - `has_historical_test_data`
  - `coverage_for_changed_code`
- Supports unknown labels safely. If outcomes were not collected, it does not invent failures and the future selector can fall back to dependency evidence.
- Aggregates JUnit test-case outcomes to their test file when the local dataset needs file-level features.

CLI:

```powershell
python -m changeguard.cli build-dataset --repo "C:\path\to\repo" --history-limit 50 --outcomes data\outcomes\repo.json
```

### Phase 4A - historical outcome collection (complete implementation)

- Creates disposable Git worktrees for historical commits.
- Creates an isolated virtual environment per worktree.
- Installs project dependencies with a configurable install command.
- Runs pytest with JUnit XML output and records passed/failed state and duration per test case.
- Detects test setup/environment errors rather than falsely labelling them as product regressions.
- Detects and excludes persistent failures that fail in every collected commit (for example, environment-dependent async tests). This avoids training the model to predict an infrastructure failure.
- Implemented and piloted on Flask. A 10-commit run found one identical persistent async failure; it was correctly excluded. Remaining labels were all passing, so no local failure classifier was trained from that data. This is correct scientific behaviour.

CLI:

```powershell
python -m changeguard.cli collect-outcomes --repo "https://github.com/pallets/flask.git" --history-limit 10 --output data\outcomes\flask-10.json
```

### Phase 4B - benchmark-supervised global data (complete baseline)

- Added SWE-bench Lite downloader using Hugging Face `datasets`.
- Added explicit benchmark provenance: `FAIL_TO_PASS` is labelled failed/risk-positive and `PASS_TO_PASS` is labelled passing/risk-negative.
- Parses both pytest-style and unittest-style benchmark test identifiers.
- Checks out each task's historical base commit in a temporary worktree.
- Builds source/test dependency features at that historical revision.
- Preserves test-case-level labels instead of incorrectly collapsing all labels in a file.
- Added Git co-change features using only commits *before* the task base revision:
  - count of previous modifications to currently changed source files;
  - number of previous commits where a test file and changed source file co-changed.
- No task fix commit or future history is used for those history features, preventing target leakage.

Commands used:

```powershell
python -m changeguard.cli download-swe-bench-lite --output data\benchmarks\swe-bench-lite-5.jsonl --limit-per-repository 5
python -m changeguard.cli build-swe-bench-dataset --records data\benchmarks\swe-bench-lite-5.jsonl --output data\datasets\swe-bench-global-57.csv
```

### Phase 4C - ML models and cross-project evaluation (complete baseline)

Implemented models:

1. Logistic Regression - interpretable linear baseline.
2. Random Forest - nonlinear bagged-tree classifier.
3. Gradient Boosting - nonlinear boosted-tree classifier.

Implemented non-ML/combined comparators:

4. Dependency-only baseline.
5. History-only baseline.
6. Coverage-only baseline interface (currently unavailable because no coverage labels yet).
7. ChangeGuard hybrid score: `0.7 * gradient_boosting + 0.2 * dependency + 0.1 * history`.

Training safeguards:

- Model training requires both passed and failed labels; it stops with a clear error otherwise.
- Class imbalance is addressed with balanced class weights/sample weights.
- Missing evidence is represented consistently as no observed evidence.
- Single-repository training uses chronological train/validation/test splits and chooses operating thresholds only on validation data.
- Global evaluation uses leave-one-repository-out folds: a held-out repository is completely absent from that fold's training data.
- After evaluation, each classifier is retrained on the approved full benchmark corpus and stored as a Joblib artifact.

Global artifacts currently saved:

- `models/global-logistic_regression.joblib`
- `models/global-random_forest.joblib`
- `models/global-gradient_boosting.joblib`

Latest completed global benchmark:

- 6,377 labelled test-case rows.
- 50 real SWE-bench Lite issue-fix tasks.
- 11 Python repositories.
- 11 leave-one-repository-out evaluation folds.
- Dataset output: `data/datasets/swe-bench-global-57.csv`.
- Evaluation output: `reports/phase4-cross-project-comparison.json`.

Latest mean evaluation metrics (not rounded into marketing claims):

| Method | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dependency-only | 0.0413 | 0.6435 | 0.0716 | 0.0449 | 0.5673 |
| History-only | 0.0138 | 0.1323 | 0.0234 | 0.0322 | 0.4813 |
| Logistic Regression | 0.0358 | 0.5638 | 0.0604 | 0.0530 | 0.4869 |
| Random Forest | 0.0358 | 0.6960 | 0.0673 | 0.0414 | 0.4426 |
| Gradient Boosting | 0.0359 | 0.7021 | 0.0674 | 0.0398 | 0.4748 |
| Hybrid | 0.0302 | 0.6158 | 0.0566 | 0.0479 | 0.5025 |

Interpretation: The current global baseline finds many failing tests (recall) but has low precision and is not production-ready. The dependency-only baseline currently outperforms the ML models on F1/ROC-AUC. This is an important honest research finding, not a failure to hide. It proves richer evidence is required before claiming broad generalisation.

CLI:

```powershell
python -m changeguard.cli train-cross-project --dataset data\datasets\swe-bench-global-57.csv
```

### Testing and quality checks completed

- `pytest.ini` scopes tests to the project `tests/` folder so cloned external repositories are not accidentally collected.
- 25 automated tests pass.
- Tests cover repository discovery, static graph construction, safe non-execution analysis, changed-symbol detection, temporal leakage safety, all three model training paths, cross-project holding-out, JUnit parsing, persistent-failure filtering, benchmark import, source patch parsing, unittest identifier resolution, Git-history leakage safety, and CLI output preservation.

Verification command:

```powershell
python -m pytest -q
```

Latest verified result: `25 passed` (executed in bounded groups during the latest audit).

## 5. Commands currently available

```text
analyse
change-report
build-dataset
train
train-cross-project
collect-outcomes
import-benchmark-outcomes
download-swe-bench-lite
build-swe-bench-dataset
```

Run `python -m changeguard.cli --help` for syntax.

## 6. What is NOT done / do not claim

- Do not claim ChangeGuard works accurately for every GitHub repository.
- Do not claim all seven approaches are trained predictive models; coverage-only has no coverage data and dependency/history are scoring baselines.
- Do not claim the benchmark annotations are locally executed CI runs.
- Do not claim strong accuracy from the current result; precision is still very low.
- Do not present the root-level `model.py` as the deployed model.
- No GNN is trained or implemented.
- No frontend/UI exists yet.
- No GitHub Action, pull-request bot, hosted API, authentication, database, or multi-user deployment exists.
- No non-Python language support exists.
- No dynamic coverage-to-changed-line feature is collected.
- No calibrated probability/confidence guarantee exists.
- No test-budget optimiser has been implemented yet.

## 7. Remaining work by planned phase

### Phase 5 - coverage-aware impact + budgeted selection (next priority)

Goal: improve precision and make the system useful in CI.

1. Add a coverage collector that runs a repository's tests with `coverage.py` or `pytest-cov`.
2. Record test-to-executed-file/line mappings, test durations, and environment metadata.
3. For each new commit, calculate changed lines and which tests covered those lines in prior successful runs.
4. Populate `coverage_for_changed_code` with real evidence instead of missing values.
5. Add a coverage-only evaluation baseline.
6. Build a selector that receives a time budget (for example 60 seconds) and ranks/selects tests by predicted risk, coverage value, and runtime.
7. Implement greedy knapsack/submodular selection or an integer-programming alternative; compare against run-all, dependency-only, and random selection.
8. Report regression recall at fixed budget, time saved, selected test count, and precision.
9. Add explanation text for each selected test: dependency path, coverage of changed lines, history evidence, model probability, and estimated cost.

Deliverable: `recommend` CLI command such as:

```powershell
python -m changeguard.cli recommend --repo "C:\path\to\repo" --commit HEAD --budget-seconds 120
```

### Phase 6 - stronger datasets, calibration, and credible evaluation

Goal: make the ML claim scientifically defensible.

1. Expand benchmark corpus beyond 50 tasks and 11 repositories (target 200+ diverse tasks first, then 500+ if computing permits).
2. Add diverse Python projects: web frameworks, data science, CLI, testing tools, ORMs, libraries, monorepos, and small/large projects.
3. Collect local CI histories from repositories where installation/test commands are known to work.
4. Include real failed CI transitions, not only stable commits.
5. Store data provenance, repository commit SHA, command used, OS/Python/dependency version, collection date, and errors.
6. Split data by time and repository; never randomly split rows from the same task/commit into train/test.
7. Deduplicate near-identical test cases/tasks across splits.
8. Add probability calibration (isotonic regression or Platt scaling) fitted only on validation data.
9. Report calibration quality (Brier score, reliability diagram, expected calibration error).
10. Tune score thresholds only on validation sets and select per user goal: high recall, balanced F1, or fixed CI budget.
11. Add confidence intervals/bootstrapping across repositories.
12. Run ablations: dependency only; history only; coverage only; ML without coverage; ML with coverage; hybrid; no-history vs history.
13. Track class imbalance, PR-AUC, recall@budget, precision@k, time saved, and missed-regression rate.

### Phase 7 - advanced technical novelty (optional, choose only after Phase 5/6)

Potential research-quality upgrades:

1. Heterogeneous graph model (not merely a generic GNN): nodes for commits, files, functions/classes, tests, and developers; edges for imports, calls, co-change, coverage, and ownership. Compare it rigorously with the tabular baseline.
2. Code embeddings: encode changed diff hunks and test source with a code model; combine with structural/history features. Train only with enough data and frozen/validated embeddings initially.
3. Learning-to-rank: rank test candidates per commit rather than independently classifying each test. Use ranking losses and evaluate NDCG/recall@k/recall@budget.
4. Online/continual learning: update history features and retrain periodically without leaking outcomes from the current change.
5. Uncertainty-aware abstention: when a repository/language/layout is out-of-distribution, report low confidence and fall back to a safe dependency/coverage selection.
6. Causal/robustness checks: distinguish correlation from true test usefulness; test performance under repository shift.
7. Multi-objective selection: optimise regression recall, execution time, flakiness risk, and test diversity together.
8. Flaky-test model: identify tests that are intermittently failing and prevent them from distorting regression-risk labels.

Do not begin a GNN before richer coverage/outcome data and a stronger tabular baseline exist. Otherwise it will be a resume buzzword with weak evidence.

### Phase 8 - UI and product experience

1. Build a Streamlit frontend first for fast demonstration.
2. Inputs: local path or public GitHub URL, branch/commit/PR diff, install/test command, and CI time budget.
3. Results view: changed files/symbols, dependency graph, ranked tests, expected durations, selection rationale, confidence, coverage evidence, and fallback status.
4. Add report download as JSON/CSV/PDF.
5. Add clear warnings when using unsupported language, missing history, uncalibrated model, failed setup, or out-of-distribution repository.
6. Use a FastAPI backend only if separating execution from UI is needed.
7. Build a polished demo flow using one reproducible public repository and a saved report.

### Phase 9 - CI, GitHub, and deployment

1. Package ChangeGuard as an installable Python package with pinned dependencies.
2. Add GitHub Action integration; receive PR base/head SHAs and expose recommended test commands.
3. Optionally add a GitHub PR comment with selected tests, risk summary, expected duration, and explanations.
4. Add configuration file support: source roots, test command, install command, budget, exclusion rules, and language/framework adapters.
5. Add caching for clones, worktrees, dependency environments, AST graphs, coverage maps, and model artifacts.
6. Containerise with Docker and document safe execution because arbitrary repositories may run untrusted installation/test code.
7. Add telemetry only with user consent; do not upload private source/test data by default.
8. Add CI for ChangeGuard itself, linting/type checks, versioning, changelog, reproducible benchmark scripts, and a model card.

## 8. Recommended next implementation order

1. Phase 5 coverage collector and coverage-to-changed-line features.
2. Phase 5 budgeted test selector with a `recommend` command.
3. Phase 6 expanded corpus and proper calibration/ablation study.
4. Improve data collection reliability and cache expensive historical analysis.
5. Streamlit UI.
6. GitHub Action integration.
7. Only then evaluate a graph neural network or code-embedding model.

## 9. Resume/project pitch once Phase 5/6 are complete

"Built ChangeGuard, an explainable regression-test selection system for Python repositories. It combines static AST dependency analysis, Git co-change history, real CI test outcomes, coverage-to-changed-line evidence, and calibrated ML ranking to recommend a high-recall test subset under a CI time budget. Evaluated with repository-held-out and time-aware splits against dependency, history, coverage, and random baselines."

Do not use this pitch until coverage, budget selection, calibration, and stronger evaluation have actually been completed.

## 10. Immediate handoff instructions for another LLM/developer

1. Read this file first.
2. Inspect `changeguard/model.py`, `changeguard/benchmark_builder.py`, `changeguard/outcome_collector.py`, and `changeguard/feature_builder.py` before changing model/data behaviour.
3. Run `python -m pytest -q`; expected result is 25 passing tests.
4. Read `reports/phase4-cross-project-comparison.json`; do not overwrite it without saving a new report or recording what changed.
5. Preserve benchmark provenance and leakage boundaries.
6. Do not replace current weak metrics with synthetic results.
7. For the next implementation, focus on Phase 5 coverage and budgeted selection, then expand/calibrate data in Phase 6.
