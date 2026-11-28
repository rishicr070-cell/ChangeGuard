# ChangeGuard demonstration

## Five-minute walkthrough

1. Run `python -m app.main` and open http://localhost:8501.
2. Choose a local Git repository in Overview and analyse its selected commit.
3. Build a budgeted plan. Inspect an individual test's reasons, duration source,
   calibration status, low-history/OOD warnings and immutable commit.
4. Execute the plan and enable full-suite comparison. Show measured runtime,
   stop reason, failures missed and unavailable recall when no full-suite failure
   occurred. Explain that environment setup is outside the execution budget.
5. In Model lab, show the real benchmark scope and held-out results. Explain
   the difference between low calibration error and useful failure ranking.
6. Open the evaluation HTML report, inspect every attempted baseline and its
   exclusions, then show the frozen manifest and CSV evidence.

## Offline synthetic integration demo

After dependencies are installed, this requires no GitHub access or downloads:

```powershell
python scripts/run_final_demo.py --output output/final-demo-01
```

Use a fresh output name. The script creates a tiny Git repository with passing
and deliberately broken arithmetic commits, runs real pytest comparisons and
writes `output/final-demo-01/report/final-report.html`. Its conclusions explicitly
identify synthetic evidence; do not present its scores as real-project accuracy.
The demo uses the current prepared Python interpreter, clearly recorded in the
report. The public-repository study uses separately prepared isolated environments.

## Explain the architecture

```mermaid
flowchart LR
  A[Repository and immutable revision] --> B[Git and AST dependency analysis]
  C[Older outcomes and parent coverage] --> D[Feature construction]
  B --> D
  D --> E[Calibrated model or explicit fallback]
  E --> F[Budgeted test-file plan]
  F --> G[Adaptive runner and fresh checkout]
  G --> H[Observed results]
  I[Full-suite reference] --> J[Validated comparison]
  H --> J
  J --> K[JSON CSV HTML and research charts]
```

The application persists JSON artifacts and CSV datasets; it does not currently
use a relational database. Unique job directories and immutable commit IDs link
requests, plans, execution reports and evidence.
