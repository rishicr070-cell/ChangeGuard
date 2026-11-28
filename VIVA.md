# Viva and recruiter discussion

**What problem does ChangeGuard solve?**
It prioritises relevant Python test files for a change under a time budget and
measures the trade-off against a full test run.

**What is the contribution?**
An open integration of Git/AST impact, prior outcomes/coverage, calibrated ranking,
explanations, abstention, adaptive deadlines and auditable comparisons. These
individual techniques already exist; novelty is not simply using a GNN.

**How many learned models exist?**
Three conventional classifiers and a calibrated hybrid are the established
artifacts. Seven evaluation methods include baselines; that does not mean seven
independently trained neural networks. Optional GNN/embedding/LTR experiments are
not presented as validated production models.

**How do you prevent leakage?**
Use only older outcomes and parent coverage. Keep connected tasks/base commits
within one partition, fit calibration on a later fitting window, and evaluate
independently. Runtime ML studies require training/calibration provenance older
than the target and disjoint from its repository.

**What is calibration?**
It checks whether predicted failure probabilities align with observed frequencies.
It does not give a probability that an individual decision is correct, and low
ECE/Brier alone does not establish useful ranking on imbalanced data.

**Can you promise the selected tests catch every regression?**
No. Static analysis misses dynamic behaviour and ML can abstain on unfamiliar
data. Inspect observed missed failures and evaluate on new repositories.

**Is the execution budget exact?**
The runner stops or skips work based on remaining time and observed durations.
Process termination has OS latency, which is measured. Setup and optional
full-suite comparison are outside the selected-execution budget.

**Why can selection be slower than the full suite?**
Per-file process startup and fixture overhead can dominate a small suite. The
final report keeps negative savings rather than removing inconvenient results.

**What does an all-passing study prove?**
That the pipeline runs and measures runtime on those revisions. It cannot
establish failure-detection recall. Synthetic demo results are labelled separately.

**How are confidence intervals calculated?**
Average repetitions/seeds within commits and commits within repositories, then
bootstrap whole repositories. Repeating one repository does not create new
independent repositories. Three repositories still give weak statistical power.

**What is the strongest honest resume pitch?**
“Built an explainable Python regression-test selection system with calibrated
ranking, provenance checks, adaptive execution and reproducible held-out/budget
evaluation; integrated a web workspace, GitHub Action and verified Docker runtime.”
Quote actual results and limitations rather than inventing an accuracy percentage.
