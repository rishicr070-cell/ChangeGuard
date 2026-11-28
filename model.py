"""
Standalone test-relevance research experiment, temporal evaluation and calibration.

Run:
    python model.py --data data/experimental-features.csv --budget-frac 0.2
    python model.py --data data/experimental-features.csv --budget 300

Expected input: one row per (commit, test) pair, with at least
    commit_sha, commit_time, test_id, test_duration, label (1=failed, 0=passed)
plus the feature columns listed in FEATURE_GROUPS below.
Edit FEATURE_GROUPS to match this experiment's input. Its schema and exports
differ from the application pipeline in changeguard/model.py.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, ndcg_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# CONFIG - edit these to match the experiment's column names
# ----------------------------------------------------------------------------
COMMIT_COL, TIME_COL, TEST_COL = "commit_sha", "commit_time", "test_id"
DURATION_COL, LABEL_COL = "test_duration", "label"

FEATURE_GROUPS = {
    "dependency": ["imports_changed_file", "is_direct", "dependency_distance",
                   "path_similarity", "name_similarity"],
    "coverage": ["covers_changed_function", "covers_changed_line", "coverage_overlap"],
    "history": ["cochange_freq", "past_failures_similar", "recent_failure_rate",
                "file_change_freq", "file_age", "is_new_file", "has_history",
                "commit_msg_similarity", "test_run_count", "test_failure_count"],
}
# duration is a legit feature for the hybrid model (it is known before the run)
EXTRA_FEATURES = [DURATION_COL]

SEED = 42


def resolve_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    """Keep only columns that actually exist; warn about the rest."""
    out = {}
    for g, cols in FEATURE_GROUPS.items():
        present = [c for c in cols if c in df.columns]
        missing = sorted(set(cols) - set(present))
        if missing:
            print(f"[warn] group '{g}': columns not in data -> {missing}")
        out[g] = present
    return out


# ----------------------------------------------------------------------------
# 1. Temporal split (by COMMIT, never by row, never random)
# ----------------------------------------------------------------------------
def temporal_split(df: pd.DataFrame, fracs=(0.6, 0.2, 0.2)):
    commits = (df.groupby(COMMIT_COL)[TIME_COL].min().sort_values().index.to_list())
    n = len(commits)
    a, b = int(n * fracs[0]), int(n * (fracs[0] + fracs[1]))
    sets = {"train": commits[:a], "val": commits[a:b], "test": commits[b:]}
    parts = {k: df[df[COMMIT_COL].isin(v)].copy() for k, v in sets.items()}
    for k, p in parts.items():
        print(f"[split] {k:5s}: {p[COMMIT_COL].nunique():4d} commits, {len(p):7d} rows, "
              f"{int(p[LABEL_COL].sum()):5d} failures")
    if parts["train"][LABEL_COL].nunique() < 2:
        raise SystemExit("Train split has only one class - need more failing commits.")
    return parts["train"], parts["val"], parts["test"]


# ----------------------------------------------------------------------------
# 2. Model zoo
# ----------------------------------------------------------------------------
def make_gb(learning_rate=0.05, n_estimators=300, leaves=31):
    """LightGBM > XGBoost > sklearn HistGradientBoosting, whichever is installed."""
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                              num_leaves=leaves, class_weight="balanced",
                              random_state=SEED, verbose=-1)
    except ImportError:
        pass
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                             max_depth=4 if leaves <= 15 else 6,
                             eval_metric="logloss", random_state=SEED)
    except ImportError:
        return HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=n_estimators,
                                              max_leaf_nodes=leaves, class_weight="balanced",
                                              random_state=SEED)


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def make_rf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED))


def build_specs(groups: dict[str, list[str]], all_feats: list[str], gb_params: dict) -> dict:
    """name -> (estimator factory, feature list). Baselines use the SAME learner
    (gradient boosting) on a single feature group, so the comparison is fair."""
    gb = functools.partial(make_gb, **gb_params)
    return {
        "LogisticRegression": (make_lr, all_feats),
        "RandomForest": (make_rf, all_feats),
        "GradientBoosting": (gb, all_feats),
        "DependencyOnly": (gb, groups["dependency"]),
        "HistoryOnly": (gb, groups["history"] + EXTRA_FEATURES),
        "CoverageOnly": (gb, groups["coverage"]),
        # "ChangeGuardHybrid" is assembled after fitting (calibrated best model + dependency prior)
    }


def fit_model(factory, feats, train: pd.DataFrame):
    m = factory()
    m.fit(train[feats], train[LABEL_COL])
    return m


def predict(model, feats, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[feats])[:, 1]


# ----------------------------------------------------------------------------
# 3. Calibration on the VALIDATION window (temporal, not random)
# ----------------------------------------------------------------------------
class Calibrator:
    """Isotonic if validation has enough positives, else Platt (sigmoid)."""

    def __init__(self, min_pos_isotonic: int = 50):
        self.min_pos = min_pos_isotonic
        self.kind = None
        self.cal = None

    def fit(self, scores, y):
        y = np.asarray(y)
        if len(np.unique(y)) < 2:
            self.kind = "identity"
            return self
        if y.sum() >= self.min_pos:
            self.kind, self.cal = "isotonic", IsotonicRegression(out_of_bounds="clip").fit(scores, y)
        else:
            self.kind = "sigmoid"
            self.cal = LogisticRegression().fit(np.asarray(scores).reshape(-1, 1), y)
        return self

    def transform(self, scores):
        s = np.asarray(scores)
        if self.kind == "identity":
            return s
        if self.kind == "isotonic":
            return self.cal.predict(s)
        return self.cal.predict_proba(s.reshape(-1, 1))[:, 1]


def hybrid_scores(calibrated: np.ndarray, df: pd.DataFrame, w_prior: float = 0.2) -> np.ndarray:
    """ChangeGuard hybrid = calibrated ML probability + small safety prior so
    directly connected tests are never ranked at the very bottom."""
    if "dependency_distance" not in df.columns:
        return calibrated
    d = df["dependency_distance"].fillna(np.inf).to_numpy(dtype=float)
    prior = np.where(np.isfinite(d), 1.0 / (1.0 + d), 0.0)
    return (1 - w_prior) * calibrated + w_prior * prior


# ----------------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------------
def classification_metrics(y, s, threshold: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(s) >= threshold).astype(int)
    two = len(np.unique(y)) == 2
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, s) if two else np.nan,
        "pr_auc": average_precision_score(y, s) if two else np.nan,
    }


def best_f1_threshold(y, s) -> float:
    grid = np.unique(np.quantile(s, np.linspace(0.5, 0.999, 60)))
    f1s = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def select_under_budget(g: pd.DataFrame, scores: np.ndarray, budget: float) -> np.ndarray:
    """Greedy: rank by score, add test if it still fits in the time budget."""
    order = np.argsort(-scores, kind="stable")
    dur = g[DURATION_COL].to_numpy(dtype=float)
    chosen, used = np.zeros(len(g), bool), 0.0
    for i in order:
        if used + dur[i] <= budget:
            chosen[i] = True
            used += dur[i]
    return chosen


def selection_metrics(df: pd.DataFrame, scores: np.ndarray, budget: float | None,
                      budget_frac: float) -> dict:
    df = df.reset_index(drop=True).assign(_s=scores)
    tot_fail = det_fail = faulty = faulty_caught = 0
    ndcgs = []
    full_t = sel_t = tot_tests = sel_tests = 0.0
    for _, g in df.groupby(COMMIT_COL, sort=False):
        full = g[DURATION_COL].sum()
        b = budget if budget is not None else budget_frac * full
        mask = select_under_budget(g, g["_s"].to_numpy(), b)
        fails = g[LABEL_COL].to_numpy() == 1
        if fails.any() and len(g) > 1:
            ndcgs.append(ndcg_score([fails.astype(int)], [g["_s"].to_numpy()], k=10))
        tot_fail += fails.sum()
        det_fail += (fails & mask).sum()
        if fails.any():
            faulty += 1
            faulty_caught += int((fails & mask).any())
        full_t += full
        sel_t += g.loc[mask, DURATION_COL].sum()
        tot_tests += len(g)
        sel_tests += mask.sum()
    return {
        "regression_recall": det_fail / tot_fail if tot_fail else np.nan,
        "faulty_change_recall": faulty_caught / faulty if faulty else np.nan,
        "ndcg_at_10": float(np.mean(ndcgs)) if ndcgs else np.nan,
        "missed_failures": int(tot_fail - det_fail),
        "pct_tests_selected": 100 * sel_tests / tot_tests if tot_tests else np.nan,
        "time_saved_pct": 100 * (1 - sel_t / full_t) if full_t else np.nan,
        "time_saved_sec": float(full_t - sel_t),
    }


# ----------------------------------------------------------------------------
# 4b. Temporal hyper-parameter tuning + LambdaRank
# ----------------------------------------------------------------------------
GB_DEFAULT = {"learning_rate": 0.05, "n_estimators": 300, "leaves": 31}
GB_GRID = {"learning_rate": [0.03, 0.1], "n_estimators": [150, 300], "leaves": [15, 31]}


def tune_gb(train: pd.DataFrame, feats: list[str], n_folds: int = 3) -> dict:
    """Expanding-window CV over TRAIN commits (fold k trains on chunks < k, validates on chunk k).
    No shuffling, so no future leakage. Picks the grid point with best mean PR-AUC."""
    commits = train.groupby(COMMIT_COL)[TIME_COL].min().sort_values().index.to_list()
    chunks = [c for c in np.array_split(np.arange(len(commits)), n_folds + 1) if len(c)]
    folds = []
    for k in range(1, len(chunks)):
        tr_c = commits[:chunks[k][0]]
        va_c = commits[chunks[k][0]:chunks[k][-1] + 1]
        tr, va = train[train[COMMIT_COL].isin(tr_c)], train[train[COMMIT_COL].isin(va_c)]
        if tr[LABEL_COL].nunique() == 2 and va[LABEL_COL].nunique() == 2:
            folds.append((tr, va))
    if not folds:
        print("[tune] not enough failures per fold -> using default GB params")
        return dict(GB_DEFAULT)

    best, best_score = dict(GB_DEFAULT), -1.0
    for vals in itertools.product(*GB_GRID.values()):
        params = dict(zip(GB_GRID, vals))
        scores = []
        for tr, va in folds:
            m = make_gb(**params).fit(tr[feats], tr[LABEL_COL])
            scores.append(average_precision_score(va[LABEL_COL], m.predict_proba(va[feats])[:, 1]))
        mean = float(np.mean(scores))
        if mean > best_score:
            best, best_score = params, mean
    print(f"[tune] best GB params {best} (mean PR-AUC over {len(folds)} temporal folds = {best_score:.4f})")
    return best


def fit_ranker(train: pd.DataFrame, feats: list[str], p: dict):
    """LightGBM LambdaRank: learns to ORDER tests within each commit (query group = commit)."""
    from lightgbm import LGBMRanker  # raises ImportError if lightgbm missing
    t = train.sort_values([TIME_COL, COMMIT_COL], kind="stable")
    groups = t.groupby(COMMIT_COL, sort=False).size().to_numpy()
    r = LGBMRanker(objective="lambdarank", n_estimators=p["n_estimators"],
                   learning_rate=p["learning_rate"], num_leaves=p["leaves"],
                   min_child_samples=10, random_state=SEED, verbose=-1)
    r.fit(t[feats], t[LABEL_COL].astype(int), group=groups)
    return r


# ----------------------------------------------------------------------------
# 5. Main pipeline
# ----------------------------------------------------------------------------
def run(data_path: str, budget: float | None, budget_frac: float,
        out_models="models", out_reports="reports") -> pd.DataFrame:
    Path(out_models).mkdir(exist_ok=True)
    Path(out_reports).mkdir(exist_ok=True)

    df = pd.read_csv(data_path)
    for c in (COMMIT_COL, TIME_COL, TEST_COL, DURATION_COL, LABEL_COL):
        if c not in df.columns:
            raise SystemExit(f"Missing required column: {c}")
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")
    df[DURATION_COL] = df[DURATION_COL].fillna(df[DURATION_COL].median()).clip(lower=0.01)

    groups = resolve_groups(df)
    all_feats = sorted({c for g in groups.values() for c in g} | set(EXTRA_FEATURES))
    assert LABEL_COL not in all_feats, "label leaked into features"

    train, val, test = temporal_split(df)
    gb_params = tune_gb(train, all_feats)
    specs = build_specs(groups, all_feats, gb_params)

    rows, fitted, test_scores = [], {}, {}
    for name, (factory, feats) in specs.items():
        if not feats:
            print(f"[skip] {name}: no feature columns available")
            continue
        model = fit_model(factory, feats, train)
        s_val, s_test = predict(model, feats, val), predict(model, feats, test)
        thr = best_f1_threshold(val[LABEL_COL], s_val)  # threshold chosen on VAL only
        fitted[name] = (model, feats)
        test_scores[name] = s_test
        rows.append({"model": name, **classification_metrics(test[LABEL_COL], s_test, thr),
                     **selection_metrics(test, s_test, budget, budget_frac)})
        print(f"[fit] {name}")

    # ---- LambdaRank (learning-to-rank). Scores are NOT probabilities -> no P/R/F1 ----
    try:
        ranker = fit_ranker(train, all_feats, gb_params)
        r_test = ranker.predict(test[all_feats])
        two = test[LABEL_COL].nunique() == 2
        rows.append({"model": "LambdaRank", "precision": np.nan, "recall": np.nan, "f1": np.nan,
                     "roc_auc": roc_auc_score(test[LABEL_COL], r_test) if two else np.nan,
                     "pr_auc": average_precision_score(test[LABEL_COL], r_test) if two else np.nan,
                     **selection_metrics(test, r_test, budget, budget_frac)})
        joblib.dump({"model": ranker, "features": all_feats}, f"{out_models}/LambdaRank.joblib")
        print("[fit] LambdaRank")
    except ImportError:
        print("[skip] LambdaRank: pip install lightgbm to enable it")

    # ---- Hybrid: best full-feature model by validation PR-AUC, calibrated on val ----
    full_models = [n for n in ("LogisticRegression", "RandomForest", "GradientBoosting") if n in fitted]
    best = max(full_models, key=lambda n: average_precision_score(
        val[LABEL_COL], predict(fitted[n][0], fitted[n][1], val)) if val[LABEL_COL].nunique() > 1 else 0)
    bm, bf = fitted[best]
    cal = Calibrator().fit(predict(bm, bf, val), val[LABEL_COL])
    h_val = hybrid_scores(cal.transform(predict(bm, bf, val)), val)
    h_test = hybrid_scores(cal.transform(predict(bm, bf, test)), test)
    thr = best_f1_threshold(val[LABEL_COL], h_val)
    rows.append({"model": f"ChangeGuardHybrid[{best}+{cal.kind}]",
                 **classification_metrics(test[LABEL_COL], h_test, thr),
                 **selection_metrics(test, h_test, budget, budget_frac)})
    test_scores["ChangeGuardHybrid"] = h_test

    # ---- Reference selectors (not ML): random + full suite ----
    rng = np.random.default_rng(SEED)
    rand = selection_metrics(test, rng.random(len(test)), budget, budget_frac)
    rows.append({"model": "RandomSubset(same budget)", **{k: np.nan for k in
                 ("precision", "recall", "f1", "roc_auc", "pr_auc")}, **rand})

    res = pd.DataFrame(rows).round(4)
    res.to_csv(f"{out_reports}/model_comparison.csv", index=False)

    # ---- Feature importance (permutation, on TEST, scored by PR-AUC) ----
    if test[LABEL_COL].nunique() > 1:
        pi = permutation_importance(bm, test[bf], test[LABEL_COL], scoring="average_precision",
                                    n_repeats=10, random_state=SEED, n_jobs=-1)
        (pd.DataFrame({"feature": bf, "importance": pi.importances_mean, "std": pi.importances_std})
         .sort_values("importance", ascending=False)
         .to_csv(f"{out_reports}/feature_importance.csv", index=False))

    # ---- Reliability-curve data for experiment reports ----
    if test[LABEL_COL].nunique() > 1:
        raw = predict(bm, bf, test)
        cal_p = cal.transform(raw)
        rel = []
        for tag, p in (("raw", raw), ("calibrated", cal_p)):
            bins = pd.qcut(p, 10, duplicates="drop")
            t = pd.DataFrame({"p": p, "y": test[LABEL_COL].to_numpy(), "b": bins}).groupby("b", observed=True)
            rel.append(pd.DataFrame({"kind": tag, "mean_pred": t["p"].mean(), "frac_pos": t["y"].mean()}))
        pd.concat(rel).to_csv(f"{out_reports}/calibration_curve.csv", index=False)

    # ---- Persist artifacts ----
    joblib.dump({"model": bm, "features": bf, "calibrator": cal, "base": best},
                f"{out_models}/changeguard_hybrid.joblib")
    for n, (m, f) in fitted.items():
        joblib.dump({"model": m, "features": f}, f"{out_models}/{n}.joblib")
    Path(f"{out_reports}/run_meta.json").write_text(json.dumps({
        "data": data_path, "budget_sec": budget, "budget_frac": budget_frac,
        "split": "temporal 60/20/20 by commit", "calibrator": cal.kind, "base_model": best,
        "gb_params": gb_params, "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "note": "Historical estimates, not guarantees."}, indent=2))

    print("\n" + res.to_string(index=False))
    return res


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--budget", type=float, default=None, help="seconds per commit")
    ap.add_argument("--budget-frac", type=float, default=0.2,
                    help="fraction of each commit's full-suite time (used if --budget not set)")
    a = ap.parse_args()
    run(a.data, a.budget, a.budget_frac)
