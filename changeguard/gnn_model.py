"""Experimental heterogeneous graph neural network.

This module implements a heterogeneous GNN for regression test selection.
Nodes: commits, files, functions/classes, tests, developers
Edges: imports, calls, co-change, coverage, ownership

This optional research module requires separate training and independent
evaluation against the tabular baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # Keep the core package usable without heavyweight research extras.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import HeteroConv, Linear, SAGEConv
except ImportError:  # pragma: no cover - exercised only without optional extras
    torch = nn = F = HeteroData = HeteroConv = SAGEConv = Linear = None


def _require_gnn_dependencies() -> None:
    if torch is None:
        raise RuntimeError(
            "GNN support requires optional dependencies. Install with: "
            "pip install torch torch-geometric"
        )


@dataclass(frozen=True)
class GraphNode:
    """Node in the heterogeneous graph."""
    node_type: str  # "commit", "file", "function", "test", "developer"
    node_id: str
    features: np.ndarray  # Feature vector


@dataclass(frozen=True)
class GraphEdge:
    """Edge in the heterogeneous graph."""
    src_type: str
    dst_type: str
    relation: str  # "imports", "calls", "cochanges", "covers", "owns", "authored"
    src_id: str
    dst_id: str
    weight: float = 1.0


class HeterogeneousGNN(nn.Module if nn is not None else object):
    """Heterogeneous Graph Neural Network for test selection."""

    def __init__(
        self,
        metadata: list[tuple[str, str, str]],  # (src_type, relation, dst_type)
        in_channels_dict: dict[str, int],
        hidden_channels: int = 128,
        out_channels: int = 1,  # Binary classification: test fails/passes
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        _require_gnn_dependencies()
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        # Input projection for each node type
        self.input_projs = nn.ModuleDict({
            node_type: Linear(in_dim, hidden_channels)
            for node_type, in_dim in in_channels_dict.items()
        })

        # Heterogeneous convolution layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            convs = {}
            for src_type, relation, dst_type in metadata:
                convs[(src_type, relation, dst_type)] = SAGEConv(
                    (-1, -1), hidden_channels
                )
            self.convs.append(HeteroConv(convs, aggr="sum"))

        # Output head for test nodes
        self.test_head = nn.Sequential(
            Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            Linear(hidden_channels // 2, out_channels),
        )

    def forward(self, x_dict: dict[str, torch.Tensor], edge_index_dict: dict[tuple, torch.Tensor]) -> torch.Tensor:
        # Project input features
        h_dict = {
            node_type: self.input_projs[node_type](x)
            for node_type, x in x_dict.items()
        }

        # Message passing layers
        for i, conv in enumerate(self.convs):
            h_dict = {**h_dict, **conv(h_dict, edge_index_dict)}
            h_dict = {k: F.relu(v) for k, v in h_dict.items()}
            if i < self.num_layers - 1:
                h_dict = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in h_dict.items()}

        # Only predict for test nodes
        test_embeddings = h_dict.get("test")
        if test_embeddings is None:
            raise ValueError("A test-node feature matrix is required")
        if test_embeddings.numel() == 0:
            return test_embeddings.new_empty((0, 1))

        logits = self.test_head(test_embeddings)
        return torch.sigmoid(logits)


def build_heterogeneous_graph(
    repo_path: Path,
    revision: str,
    history_limit: int = 50,
) -> tuple[HeteroData, dict[str, list[str]]]:
    """Build a heterogeneous graph from repository data.

    Returns:
        HeteroData object for PyG
        Mapping from node_type to list of node_ids (for indexing)
    """
    _require_gnn_dependencies()
    from .change_analyser import build_change_report
    from .git_analyser import history, resolve_commit
    from .git_snapshot import python_snapshot

    sha = resolve_commit(repo_path, revision)
    sources, tests, graph = python_snapshot(repo_path, sha)
    change = build_change_report(repo_path, sha, sources, tests, graph)

    # Collect historical data
    commits = list(reversed(history(repo_path, history_limit, sha)))

    # Node mappings
    commit_nodes = {str(c["sha"]): i for i, c in enumerate(commits)}
    file_nodes = {f: i for i, f in enumerate(sources + tests)}
    test_nodes = {t: i for i, t in enumerate(tests)}

    # Build node features
    # Commit features: [num_files_changed, is_merge, message_length, time_since_prev]
    commit_features = []
    for c in commits:
        changed = c.get("changed_files", [])
        commit_features.append([
            len(changed),
            0.0,  # Merge status is unavailable in this experimental graph schema.
            len(c.get("message", "")),
            0.0,  # time_since_prev - would need timestamp diff
        ])
    commit_features = np.array(commit_features, dtype=np.float32) if commit_nodes else np.zeros((0, 4), dtype=np.float32)

    # File features: [is_test, num_imports, num_functions, loc]
    file_features = []
    for f in sources + tests:
        file_features.append([
            1.0 if f in tests else 0.0,
            len(graph.get(f, [])),
            0.0,  # num_functions - would need AST
            0.0,  # loc
        ])
    file_features = np.array(file_features, dtype=np.float32).reshape(-1, 4)

    # Test features: [dependency_distance, is_direct, is_indirect, historical_failure_rate]
    test_features = []
    depths = change["dependency_depth"]
    direct = set(change["directly_affected_tests"])
    indirect = set(change["indirectly_affected_tests"])
    for t in tests:
        test_features.append([
            float(depths.get(t, -1)),
            1.0 if t in direct else 0.0,
            1.0 if t in indirect else 0.0,
            0.0,  # historical_failure_rate - would need history
        ])
    test_features = np.array(test_features, dtype=np.float32).reshape(-1, 4)

    # Build edge indices
    edge_index_dict = {}

    # File -> File: imports
    import_edges = []
    for importer, imports in graph.items():
        if importer in file_nodes:
            for imp in imports:
                if imp in file_nodes:
                    import_edges.append([file_nodes[importer], file_nodes[imp]])
    if import_edges:
        edge_index_dict[("file", "imports", "file")] = torch.tensor(import_edges, dtype=torch.long).t()
        edge_index_dict[("file", "imported_by", "file")] = torch.tensor(import_edges, dtype=torch.long).t().flip(0)

    # Link the two representations of each test file; this is identity, not coverage.
    edge_index_dict[("file", "represents", "test")] = torch.tensor(
        [[file_nodes[test], index] for test, index in test_nodes.items()], dtype=torch.long
    ).reshape(-1, 2).t()

    # Commit -> File: changed
    commit_file_edges = []
    for i, c in enumerate(commits):
        for f in c.get("changed_files", []):
            if f in file_nodes:
                commit_file_edges.append([i, file_nodes[f]])
    if commit_file_edges:
        edge_index_dict[("commit", "changes", "file")] = torch.tensor(commit_file_edges, dtype=torch.long).t()

    # File -> Test: covers (from coverage data)
    # Would need coverage collector data

    # Test -> Test: cochange (from history)
    test_cochange_edges = []
    for c in commits:
        changed_tests = [f for f in c.get("changed_files", []) if f in test_nodes]
        for i in range(len(changed_tests)):
            for j in range(i + 1, len(changed_tests)):
                test_cochange_edges.append([test_nodes[changed_tests[i]], test_nodes[changed_tests[j]]])
                test_cochange_edges.append([test_nodes[changed_tests[j]], test_nodes[changed_tests[i]]])
    if test_cochange_edges:
        edge_index_dict[("test", "cochanges", "test")] = torch.tensor(test_cochange_edges, dtype=torch.long).t()

    # Build HeteroData
    data = HeteroData()
    data["commit"].x = torch.from_numpy(commit_features)
    data["file"].x = torch.from_numpy(file_features)
    data["test"].x = torch.from_numpy(test_features)
    for key, edge_index in edge_index_dict.items():
        data[key].edge_index = edge_index

    node_id_maps = {
        "commit": list(commit_nodes.keys()),
        "file": list(file_nodes.keys()),
        "test": list(test_nodes.keys()),
    }

    return data, node_id_maps


def train_gnn(
    data: HeteroData,
    labels: dict[str, np.ndarray],  # node_type -> labels
    epochs: int = 100,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
) -> HeterogeneousGNN:
    """Train the heterogeneous GNN."""
    _require_gnn_dependencies()
    # Get metadata
    _, metadata = data.metadata()

    # Input channels per node type
    in_channels = {node_type: data[node_type].x.shape[1] for node_type in data.node_types}

    model = HeterogeneousGNN(metadata, in_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Labels for test nodes
    test_labels = _observed_test_labels(data, labels)

    model.train()
    for _epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x_dict, data.edge_index_dict)
        if out.numel() > 0 and test_labels.numel() > 0:
            loss = F.binary_cross_entropy(out.reshape(-1), test_labels)
            loss.backward()
            optimizer.step()

    return model


def _observed_test_labels(data, labels):
    if "test" not in labels:
        raise ValueError("Observed test labels are required; missing labels cannot become passing outcomes")
    values = np.asarray(labels["test"])
    if values.shape != (data["test"].x.shape[0],) or not np.isin(values, [0, 1]).all():
        raise ValueError("One observed binary label per test node is required")
    return torch.from_numpy(values).float().to(data["test"].x.device)


def evaluate_gnn(model: HeterogeneousGNN, data: HeteroData, labels: dict[str, np.ndarray]) -> dict[str, float | None]:
    """Evaluate GNN on test set."""
    _require_gnn_dependencies()
    model.eval()
    with torch.no_grad():
        out = model(data.x_dict, data.edge_index_dict)
        test_labels = _observed_test_labels(data, labels)

        if out.numel() == 0 or test_labels.numel() == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": None}

        preds = (out.reshape(-1) >= 0.5).float()
        tp = (preds * test_labels).sum().item()
        fp = (preds * (1 - test_labels)).sum().item()
        fn = ((1 - preds) * test_labels).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        from sklearn.metrics import roc_auc_score
        roc_auc = float(roc_auc_score(test_labels.cpu().numpy(), out.reshape(-1).cpu().numpy())) if len(torch.unique(test_labels)) == 2 else None

        return {"precision": precision, "recall": recall, "f1": f1, "roc_auc": roc_auc}
