"""Expansion preserves identities, observed file labels and split boundaries."""
import io
import tarfile

import numpy as np
import pytest

from changeguard.scope_dataset import extract_python, file_labels, profiles, task_rows
from changeguard.scope_training import balanced_weights, repository_partitions


def test_profile_metadata_is_parsed_without_executing_downloaded_python():
    source = 'raise RuntimeError("never execute")\nclass Example:\n    owner: str = "Owner"\n    repo: str = "Repo"\n    commit: str = "' + 'a'*40 + '"\n'
    assert profiles(source) == {"swesmith/owner__repo.aaaaaaaa": ("owner/repo", "a"*40)}


def test_file_label_is_failure_if_any_observed_case_in_file_failed():
    record = {"FAIL_TO_PASS": ["tests/test_a.py::test_one"], "PASS_TO_PASS": ["tests/test_a.py::test_two", "tests/test_b.py::test_other"]}
    assert file_labels(record) == {"tests/test_a.py": 1, "tests/test_b.py": 0}


def test_archive_links_and_traversal_cannot_escape_snapshot(tmp_path):
    path = tmp_path / "archive.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in ("repo/source.py", "repo/../escaped.py", "repo/README.txt"):
            content = b"pass\n"
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
        link = tarfile.TarInfo("repo/link.py")
        link.type, link.linkname = tarfile.SYMTYPE, "../../escaped.py"
        archive.addfile(link)
    destination = tmp_path / "snapshot"
    extract_python(path, destination)
    assert (destination / "source.py").read_text() == "pass\n"
    assert not (tmp_path / "escaped.py").exists()
    assert not (destination / "link.py").exists()


def test_mutation_features_use_changed_source_and_restore_clean_bytes(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    original = "def add(a, b):\n    return a + b\n"
    (tmp_path / "src/maths.py").write_text(original, encoding="utf-8")
    (tmp_path / "tests/test_maths.py").write_text("from src.maths import add\n", encoding="utf-8")
    (tmp_path / "tests/test_other.py").write_text("def test_other():\n    pass\n", encoding="utf-8")
    patch = "diff --git a/src/maths.py b/src/maths.py\n--- a/src/maths.py\n+++ b/src/maths.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a + b\n+    return a - b\n"
    record = {"patch": patch, "file_labels": {"tests/test_maths.py": 1, "tests/test_other.py": 0}, "repository_id": "owner/repo", "base_commit": "a"*40, "task_id": "mutation", "record_sha256": "receipt"}
    rows = task_rows(record, tmp_path)
    assert {row["label_test_failed"] for row in rows} == {0, 1}
    assert next(row for row in rows if row["test_file"] == "tests/test_maths.py")["test_is_direct_candidate"] == 1
    assert all(row["committed_at"] == "" for row in rows)
    assert (tmp_path / "src/maths.py").read_text() == original
    with pytest.raises(ValueError, match="existing Python"):
        task_rows({**record, "patch": patch.replace("src/maths.py", "../escape.py")}, tmp_path)


def test_repository_splits_and_weights_cannot_be_dominated_by_large_projects():
    rows = []
    for repo in range(10):
        for label in (0, 1):
            for test in range(1 if repo else 100):
                rows.append({"repository_id": str(repo), "task_id": "task", "label_test_failed": label, "test_file": str(test)})
    training, calibration, test = repository_partitions(rows, ["1", "2"], 2)
    sets = [{row["repository_id"] for row in part} for part in (training, calibration, test)]
    assert all(not sets[a] & sets[b] for a, b in ((0, 1), (0, 2), (1, 2)))
    weights = balanced_weights(rows)
    sums = [sum(weight for row, weight in zip(rows, weights, strict=True) if row["repository_id"] == str(repo)) for repo in range(10)]
    assert np.allclose(sums, sums[0])


def test_dashboard_rejects_incomplete_training_receipt(tmp_path, monkeypatch):
    import json

    from app import web
    monkeypatch.setattr(web, "MODELS_DIR", tmp_path)
    directory = tmp_path / "scope-100" / "calibrated"
    directory.mkdir(parents=True)
    receipt = {"model_dir": str(directory), "calibrated_models": ["missing"], "summary": {"repository_count": 100}}
    (tmp_path / "active-deployment.json").write_text(json.dumps(receipt), encoding="utf-8")
    assert web.active_scope() == {}


def test_calibrated_api_dispatches_repository_grouped_scope_without_fake_dates(tmp_path, monkeypatch):
    from changeguard import calibrated_training, model, scope_training
    rows = [{"split_strategy": "repository_disjoint", "label_available": "1", "committed_at": ""}]
    monkeypatch.setattr(model, "load_dataset", lambda path: rows)
    calls = []
    monkeypatch.setattr(scope_training, "train", lambda *args, **kwargs: calls.append((args, kwargs)) or {"report_path": "receipt"})
    assert calibrated_training.train(tmp_path / "scope.csv", tmp_path / "models", tmp_path / "reports")["report_path"] == "receipt"
    assert calibrated_training.cross_project(tmp_path / "scope.csv", tmp_path / "reports")["report_path"] == "receipt"
    assert calls[1][1]["export"] is False


def test_all_scope_model_families_accept_rows_with_missing_history():
    from changeguard.model import _matrix
    from changeguard.scope_training import fit_models
    def examples(prefix):
        return [{"repository_id": prefix + str(repo), "task_id": "mutation", "test_file": f"test_{label}.py",
                 "label_test_failed": label, "test_is_direct_candidate": label, "dependency_distance": 1 if label else -1}
                for repo in range(4) for label in (0, 1)]
    training, calibration = examples("train"), examples("calibration")
    raw, calibrated = fit_models(training, calibration)
    assert len(raw) == 3 and len(calibrated) == 4
    for bundle in calibrated.values():
        probabilities = bundle["pipeline"].predict_proba(_matrix(calibration))
        assert probabilities.shape == (8, 2)
        assert np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(axis=1), 1)
        assert bundle["split_strategy"] == "repository_disjoint"


def test_expanded_training_cannot_learn_the_presence_of_source_specific_history():
    from changeguard.scope_training import shared_signal_rows
    rows = [{"historical_cochange_frequency": 99, "changed_file_history_count": 40, "test_is_direct_candidate": 1}]
    projected = shared_signal_rows(rows)
    assert projected[0]["historical_cochange_frequency"] == ""
    assert projected[0]["changed_file_history_count"] == ""
    assert projected[0]["test_is_direct_candidate"] == 1
    assert rows[0]["historical_cochange_frequency"] == 99
