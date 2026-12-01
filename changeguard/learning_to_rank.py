"""Learning-to-Rank for test selection.

Instead of independently classifying each test as fail/pass,
rank test candidates per commit using ranking losses (NDCG, ListNet, etc.)
and evaluate with ranking metrics (NDCG@k, recall@k, recall@budget).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # Optional research dependencies; not required for the core CLI.
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - depends on local extras
    torch = nn = F = None


def _require_ltr_dependencies(*, lightgbm: bool = False) -> None:
    if (lgb is None if lightgbm else torch is None):
        packages = "lightgbm" if lightgbm else "torch"
        raise RuntimeError(f"Learning-to-rank support requires optional dependencies. Install with: pip install {packages}")


@dataclass(frozen=True)
class RankingExample:
    """A single ranking example: one commit with multiple test candidates."""
    commit_id: str
    features: np.ndarray  # Shape: (n_tests, n_features)
    labels: np.ndarray    # Shape: (n_tests,) - 1 for fail, 0 for pass
    test_files: list[str]


class ListNetLoss(nn.Module if nn is not None else object):
    """ListNet loss for learning to rank."""

    def __init__(self, temperature: float = 1.0):
        _require_ltr_dependencies()
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("ListNet temperature must be positive and finite")
        super().__init__()
        self.temperature = temperature

    def forward(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            scores: Shape (batch_size, n_items) - predicted scores
            labels: Shape (batch_size, n_items) - relevance labels (0/1)

        Returns:
            ListNet loss
        """
        # Convert labels to probabilities (softmax over items)
        label_probs = F.softmax(labels / self.temperature, dim=1)
        # Predicted probabilities
        pred_probs = F.softmax(scores / self.temperature, dim=1)
        # Cross entropy between label distribution and predicted distribution
        loss = -torch.sum(label_probs * torch.log(pred_probs + 1e-8), dim=1)
        return loss.mean()


class LambdaRankLoss(nn.Module if nn is not None else object):
    """LambdaRank loss - optimizes NDCG directly."""

    def __init__(self):
        _require_ltr_dependencies()
        super().__init__()

    def forward(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        LambdaRank implementation based on:
        "From RankNet to LambdaRank to LambdaMART: An Overview" (Burges, 2010)
        """
        batch_size, n_items = scores.shape

        # Compute ideal DCG for normalization
        sorted_labels, _ = torch.sort(labels, dim=1, descending=True)
        discounts = 1.0 / torch.log2(torch.arange(2, n_items + 2, dtype=torch.float32, device=scores.device))
        ideal_dcg = torch.sum(sorted_labels * discounts, dim=1) + 1e-8

        # Compute pairwise lambdas
        loss = scores.sum() * 0
        for i in range(batch_size):
            # Pairwise comparisons
            score_i = scores[i]
            label_i = labels[i]

            # Compute delta NDCG for each pair
            for j in range(n_items):
                for k in range(n_items):
                    if label_i[j] > label_i[k]:
                        # Compute lambda for this pair
                        score_diff = score_i[j] - score_i[k]
                        # Sigmoid of score difference
                        lambda_jk = F.softplus(-score_diff)
                        # NDCG weight
                        dcg_j = label_i[j] * discounts[j]
                        dcg_k = label_i[k] * discounts[k]
                        delta_ndcg = abs(dcg_j - dcg_k) / ideal_dcg[i]
                        loss += lambda_jk * delta_ndcg

        return loss / batch_size


class RankNet(nn.Module if nn is not None else object):
    """Simple RankNet model for learning to rank."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        _require_ltr_dependencies()
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x shape: (batch_size, n_items, input_dim) -> output: (batch_size, n_items)"""
        batch_size, n_items, _ = x.shape
        x_flat = x.view(-1, x.shape[-1])
        scores_flat = self.net(x_flat)
        return scores_flat.view(batch_size, n_items)


def train_ltr_lightgbm(
    train_examples: list[RankingExample],
    val_examples: list[RankingExample] | None = None,
    params: dict | None = None,
) -> lgb.LGBMRanker:
    """Train LightGBM LambdaMART ranker."""
    _require_ltr_dependencies(lightgbm=True)
    if not train_examples:
        raise ValueError("At least one labelled ranking group is required")
    if params is None:
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_pre_filter": False,
            "verbosity": -1,
        }

    # Prepare training data
    X_train = np.vstack([ex.features for ex in train_examples])
    y_train = np.hstack([ex.labels for ex in train_examples])
    group_train = np.array([ex.features.shape[0] for ex in train_examples])

    if val_examples:
        X_val = np.vstack([ex.features for ex in val_examples])
        y_val = np.hstack([ex.labels for ex in val_examples])
        group_val = np.array([ex.features.shape[0] for ex in val_examples])

        ranker = lgb.LGBMRanker(**params)
        ranker.fit(
            X_train, y_train, group=group_train,
            eval_set=[(X_val, y_val)], eval_group=[group_val],
            eval_at=[1, 3, 5, 10],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(10)],
        )
    else:
        ranker = lgb.LGBMRanker(**params)
        ranker.fit(X_train, y_train, group=group_train)

    return ranker


def train_ltr_neural(
    train_examples: list[RankingExample],
    val_examples: list[RankingExample] | None = None,
    epochs: int = 100,
    lr: float = 0.001,
    loss_type: str = "listnet",
) -> RankNet:
    """Train neural learning-to-rank model."""
    _require_ltr_dependencies()
    if not train_examples or type(epochs) is not int or epochs < 1:
        raise ValueError("Labelled ranking groups and positive epochs are required")
    input_dim = train_examples[0].features.shape[1]
    model = RankNet(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if loss_type == "listnet":
        criterion = ListNetLoss()
    elif loss_type == "lambdarank":
        criterion = LambdaRankLoss()
    elif loss_type == "pointwise":
        criterion = nn.BCEWithLogitsLoss()
    else:
        raise ValueError("Unsupported ranking loss; choose listnet, lambdarank or pointwise")

    # Convert to tensors
    X_train = torch.from_numpy(np.vstack([ex.features for ex in train_examples])).float()
    y_train = torch.from_numpy(np.hstack([ex.labels for ex in train_examples])).float()
    groups_train = [ex.features.shape[0] for ex in train_examples]

    # Split into groups
    train_batches = []
    start = 0
    for g in groups_train:
        train_batches.append((X_train[start:start+g], y_train[start:start+g]))
        start += g

    if val_examples:
        X_val = torch.from_numpy(np.vstack([ex.features for ex in val_examples])).float()
        y_val = torch.from_numpy(np.hstack([ex.labels for ex in val_examples])).float()
        groups_val = [ex.features.shape[0] for ex in val_examples]
        val_batches = []
        start = 0
        for g in groups_val:
            val_batches.append((X_val[start:start+g], y_val[start:start+g]))
            start += g

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for x_batch, y_batch in train_batches:
            x_batch = x_batch.unsqueeze(0)  # Add batch dim
            y_batch = y_batch.unsqueeze(0)

            optimizer.zero_grad()
            scores = model(x_batch)
            loss = criterion(scores, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 20 == 0 and val_examples:
            model.eval()
            with torch.no_grad():
                val_loss = 0.0
                for x_batch, y_batch in val_batches:
                    x_batch = x_batch.unsqueeze(0)
                    y_batch = y_batch.unsqueeze(0)
                    scores = model(x_batch)
                    val_loss += criterion(scores, y_batch).item()
                print(f"Epoch {epoch}: train_loss={total_loss:.4f}, val_loss={val_loss:.4f}")
            model.train()

    return model


def evaluate_ranking(
    model,
    examples: list[RankingExample],
    k_values: list[int] = None,
) -> dict[str, float]:
    """Evaluate ranking model with NDCG@k, recall@k, etc."""
    neural = not hasattr(model, "predict")
    if neural:
        _require_ltr_dependencies()
    if k_values is None:
        k_values = [1, 3, 5, 10, 20]

    all_ndcg = {k: [] for k in k_values}
    all_recall = {k: [] for k in k_values}

    for ex in examples:
        if neural:
            training = model.training
            try:
                model.eval()
                features_tensor = torch.from_numpy(ex.features).float().unsqueeze(0)
                with torch.no_grad():
                    scores = model(features_tensor).detach().cpu().numpy().reshape(-1)
            finally:
                model.train(training)
        else:
            scores = np.asarray(model.predict(ex.features)).reshape(-1)
        if scores.shape != ex.labels.shape or not np.isfinite(scores).all():
            raise ValueError("Ranking scores must match the group's finite label vector")

        # Sort by predicted score
        ranked_indices = np.argsort(scores)[::-1]
        ranked_labels = ex.labels[ranked_indices]

        # NDCG@k
        for k in k_values:
            if len(ranked_labels):
                count = min(k, len(ranked_labels))
                # Compute DCG
                dcg = np.sum(ranked_labels[:count] / np.log2(np.arange(2, count + 2)))
                # Ideal DCG
                ideal_labels = np.sort(ex.labels)[::-1]
                idcg = np.sum(ideal_labels[:count] / np.log2(np.arange(2, count + 2)))
                ndcg = dcg / idcg if idcg > 0 else 0.0
                all_ndcg[k].append(ndcg)

                # Recall@k
                total_pos = np.sum(ex.labels)
                recall = np.sum(ranked_labels[:k]) / total_pos if total_pos > 0 else 0.0
                all_recall[k].append(recall)

    results = {}
    for k in k_values:
        if all_ndcg[k]:
            results[f"ndcg@{k}"] = float(np.mean(all_ndcg[k]))
        if all_recall[k]:
            results[f"recall@{k}"] = float(np.mean(all_recall[k]))

    return results


def build_ranking_examples_from_dataset(
    dataset_path: Path,
    split: str = "train",
) -> list[RankingExample]:
    """Convert ChangeGuard dataset to ranking examples."""
    import csv
    from collections import defaultdict

    rows = []
    with dataset_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Group by commit
    commit_groups = defaultdict(list)
    for row in rows:
        if row.get("split") == split and str(row.get("label_available", "1")) == "1":
            key = (row.get("repository_id", ""), row.get("task_id") or row["commit_sha"])
            commit_groups[key].append(row)

    examples = []
    FEATURE_COLUMNS = [
        "changed_source_file_count", "test_imports_changed_file", "test_is_direct_candidate",
        "test_is_indirect_candidate", "dependency_distance", "historical_cochange_frequency",
        "historical_similar_change_failures", "recent_failure_rate", "expected_test_duration_seconds",
        "changed_file_history_count", "commit_message_similarity_to_prior_failure", "is_newly_added_file",
        "has_historical_test_data", "coverage_for_changed_code",
    ]

    def _number(value: str | None) -> float:
        if value is None or value == "" or value.lower() in {"none", "null", "nan"}:
            return 0.0
        return float(value)

    for commit_sha, commit_rows in commit_groups.items():
        if len(commit_rows) < 2:
            continue  # Need at least 2 tests for ranking

        features = np.array([
            [_number(row.get(col)) for col in FEATURE_COLUMNS]
            for row in commit_rows
        ], dtype=float)

        labels = np.array([
            int(float(row["label_test_failed"]))
            for row in commit_rows
        ], dtype=float)

        test_files = [row["test_file"] for row in commit_rows]

        examples.append(RankingExample(
            commit_id=json.dumps(commit_sha),
            features=features,
            labels=labels,
            test_files=test_files,
        ))

    return examples
