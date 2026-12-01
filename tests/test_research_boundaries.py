"""Optional research helpers must preserve task identities and real labels."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from changeguard import gnn_model
from changeguard import learning_to_rank as ltr


def test_lightgbm_ranking_is_independent_of_pytorch(monkeypatch):
    pytest.importorskip("lightgbm")
    monkeypatch.setattr(ltr, "torch", None)
    examples = [ltr.RankingExample(str(task), np.array([[0.], [1.]]), np.array([0, 1]), ["a.py", "b.py"]) for task in range(3)]
    model = ltr.train_ltr_lightgbm(examples, params={"objective": "lambdarank", "n_estimators": 2, "verbosity": -1, "n_jobs": 1, "min_data_in_leaf": 1})
    result = ltr.evaluate_ranking(model, examples, [1, 10])
    assert result["recall@10"] == 1
    assert np.isfinite(list(result.values())).all()


def test_ranking_builder_keeps_mutations_at_one_base_commit_separate(tmp_path):
    dataset = tmp_path / "data.csv"
    fields = ["repository_id", "task_id", "commit_sha", "test_file", "split", "label_available", "label_test_failed"]
    with dataset.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for task in ("one", "two"):
            for label in (0, 1):
                writer.writerow(dict(zip(fields, ["owner/repo", task, "same_base", f"test_{label}.py", "train", 1, label], strict=True)))
        writer.writerow(dict(zip(fields, ["owner/repo", "unlabelled", "same_base", "unknown.py", "train", 0, ""], strict=True)))
    examples = ltr.build_ranking_examples_from_dataset(dataset)
    assert len(examples) == 2
    assert all(example.features.shape == (2, 14) for example in examples)
    assert examples[0].commit_id != examples[1].commit_id


def test_single_item_rankings_and_large_cutoffs_are_valid_without_torch(monkeypatch):
    monkeypatch.setattr(ltr, "torch", None)
    model = SimpleNamespace(predict=lambda features: np.ones(len(features)))
    result = ltr.evaluate_ranking(model, [ltr.RankingExample("one", np.zeros((1, 1)), np.ones(1), ["one.py"])], [1, 5])
    assert result == {"ndcg@1": 1., "recall@1": 1., "ndcg@5": 1., "recall@5": 1.}


def test_gnn_missing_or_invalid_labels_are_never_invented():
    data = {"test": SimpleNamespace(x=np.zeros((2, 4)))}
    for labels in ({}, {"test": np.array([0])}, {"test": np.array([0, np.nan])}):
        with pytest.raises(ValueError, match="label"):
            gnn_model._observed_test_labels(data, labels)


def test_neural_research_helpers_when_extras_are_installed():
    torch = pytest.importorskip("torch", reason="Optional neural runtime is not installed")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import HeteroData

    data = HeteroData()
    data["file"].x = torch.tensor([[0., 1.], [1., 0.]])
    data["test"].x = torch.tensor([[1., 0.]])
    data["file", "represents", "test"].edge_index = torch.tensor([[0], [0]])
    model = gnn_model.train_gnn(data, {"test": np.array([1])}, epochs=1)
    result = gnn_model.evaluate_gnn(model, data, {"test": np.array([1])})
    assert result["roc_auc"] is None
    scores = torch.tensor([[0., 0.]], requires_grad=True)
    loss = ltr.LambdaRankLoss()(scores, torch.tensor([[1., 1.]]))
    loss.backward()
    assert torch.isfinite(scores.grad).all()
