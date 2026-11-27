"""Phase 7: Code embeddings for changed diff hunks and test source.

Uses a pre-trained code model (e.g., CodeBERT, GraphCodeBERT, or UniXcoder)
to encode changed code and test code into vector representations.
These embeddings are combined with structural/history features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

torch: Any | None = None


def _load_embedding_dependencies():
    """Load heavyweight research dependencies only when embeddings are used."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Code embeddings require optional dependencies. Install with: "
            "pip install torch transformers"
        ) from exc
    return torch, AutoModel, AutoTokenizer


@dataclass(frozen=True)
class CodeEmbedding:
    """Code embedding result."""
    text: str
    embedding: np.ndarray  # Shape: (hidden_dim,)
    model_name: str


class CodeEmbedder:
    """Encodes code snippets using a pre-trained code model."""

    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        device: str | None = None,
        max_length: int = 512,
    ):
        global torch
        torch, AutoModel, AutoTokenizer = _load_embedding_dependencies()
        self.model_name = model_name
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def embed(self, code: str) -> np.ndarray:
        """Embed a single code snippet."""
        inputs = self.tokenizer(
            code,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use [CLS] token embedding (first token)
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        return embedding.squeeze()

    def embed_batch(self, codes: list[str], batch_size: int = 8) -> np.ndarray:
        """Embed multiple code snippets efficiently."""
        embeddings = []
        for i in range(0, len(codes), batch_size):
            batch = codes[i:i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)

        return np.vstack(embeddings) if embeddings else np.zeros((0, self.model.config.hidden_size))


def extract_changed_hunks(patch: str) -> list[str]:
    """Extract changed code hunks from a unified diff patch."""
    hunks = []
    current_hunk = []
    in_hunk = False

    for line in patch.splitlines():
        if line.startswith("@@"):
            if current_hunk:
                hunks.append("\n".join(current_hunk))
                current_hunk = []
            in_hunk = True
            current_hunk.append(line)
        elif in_hunk:
            if line.startswith(("+", "-", " ")):
                current_hunk.append(line)
            else:
                if current_hunk:
                    hunks.append("\n".join(current_hunk))
                    current_hunk = []
                in_hunk = False

    if current_hunk:
        hunks.append("\n".join(current_hunk))

    return hunks


def extract_test_code(test_file: Path) -> str:
    """Extract relevant code from a test file."""
    content = test_file.read_text(encoding="utf-8", errors="ignore")
    # Could extract just test functions, but for now use whole file (truncated)
    return content[:2000]  # Limit length


def build_code_embedding_features(
    repo_path: Path,
    revision: str,
    embedder: CodeEmbedder,
    changed_files: list[str],
    test_files: list[str],
) -> dict[str, np.ndarray]:
    """Build code embedding features for changed files and tests.

    Returns:
        Dict with keys:
        - "changed_hunks": list of embeddings for each changed hunk
        - "test_files": dict mapping test_file -> embedding
    """
    from .git_analyser import resolve_commit

    sha = resolve_commit(repo_path, revision)
    parent = sha + "^"

    # Get patch for changed files
    import subprocess
    try:
        patch = subprocess.run(
            ["git", "diff", parent, sha, "--", *changed_files],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except subprocess.CalledProcessError:
        patch = ""

    # Extract and embed changed hunks
    hunks = extract_changed_hunks(patch)
    hunk_embeddings = embedder.embed_batch(hunks) if hunks else np.zeros((0, embedder.model.config.hidden_size))

    # Embed test files
    test_embeddings = {}
    for test_file in test_files:
        test_path = repo_path / test_file
        if test_path.exists():
            code = extract_test_code(test_path)
            test_embeddings[test_file] = embedder.embed(code)
        else:
            test_embeddings[test_file] = np.zeros(embedder.model.config.hidden_size)

    return {
        "changed_hunks": hunk_embeddings,
        "test_files": test_embeddings,
    }


def combine_embeddings_with_features(
    embeddings: dict[str, np.ndarray],
    tabular_features: np.ndarray,
    aggregation: str = "mean",
) -> np.ndarray:
    """Combine code embeddings with tabular features.

    Args:
        embeddings: Dict with "changed_hunks" and "test_files" embeddings
        tabular_features: Shape (n_samples, n_tabular_features)
        aggregation: How to aggregate multiple hunk embeddings ("mean", "max", "concat")

    Returns:
        Combined feature matrix (n_samples, n_tabular + embedding_dim)
    """
    changed_hunks = embeddings["changed_hunks"]
    test_embeddings = embeddings["test_files"]

    n_samples = tabular_features.shape[0]
    embedding_dim = changed_hunks.shape[1] if changed_hunks.size > 0 else 0

    if embedding_dim == 0:
        return tabular_features

    # Aggregate changed hunks
    if aggregation == "mean":
        aggregated_hunks = changed_hunks.mean(axis=0, keepdims=True)
    elif aggregation == "max":
        aggregated_hunks = changed_hunks.max(axis=0, keepdims=True)
    elif aggregation == "concat":
        # Flatten all hunks (variable length - would need padding)
        aggregated_hunks = changed_hunks.reshape(1, -1)
    else:
        aggregated_hunks = changed_hunks.mean(axis=0, keepdims=True)

    # For each test file, combine its embedding with aggregated hunks
    combined = []
    for i in range(n_samples):
        # This is a simplified version - in reality you'd match test files to rows
        test_emb = np.mean(list(test_embeddings.values()), axis=0) if test_embeddings else np.zeros(embedding_dim)
        combined_emb = np.concatenate([aggregated_hunks.squeeze(), test_emb])
        combined.append(np.concatenate([tabular_features[i], combined_emb]))

    return np.array(combined)
