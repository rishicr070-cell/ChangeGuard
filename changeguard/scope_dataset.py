"""Auditable file-level supervision from validated SWE-smith bug mutations.

Upstream code is read as data, never installed or executed by this importer.
Bug labels are publisher-validated synthetic mutations, not local CI results.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from .benchmark_builder import PATCH_PATH, _impact_distances
from .benchmark_ingester import _test_file
from .config import DATA_DIR, DATASETS_DIR
from .dependency_analyser import build_dependency_graph
from .model import FEATURE_COLUMNS
from .test_discovery import discover

DATASET = "SWE-bench/SWE-smith-py"
ROOT = DATA_DIR / "scope-expansion"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, destination, expected=None):
    destination = Path(destination)
    if destination.exists() and (not expected or digest(destination.read_bytes()) == expected):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "ChangeGuard-dataset-import"}), timeout=90) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if expected and digest(temporary.read_bytes()) != expected:
                raise ValueError("Downloaded content hash differs from publisher metadata")
            temporary.replace(destination)
            return destination
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2)
    raise AssertionError("unreachable")


def profiles(source):
    """Parse constant profile identities without importing publisher code."""
    found = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        fields = {child.target.id: child.value.value for child in node.body
                  if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name)
                  and isinstance(child.value, ast.Constant) and isinstance(child.value.value, str)}
        if all(key in fields for key in ("owner", "repo", "commit")):
            sha = fields["commit"]
            if re.fullmatch(r"[0-9a-f]{40}", sha) and all(re.fullmatch(r"[A-Za-z0-9_.-]+", fields[key]) and fields[key] not in {".", ".."} for key in ("owner", "repo")):
                upstream = f"{fields['owner']}/{fields['repo']}"
                found[f"swesmith/{fields['owner']}__{fields['repo']}.{sha[:8]}".lower()] = (upstream.lower(), sha)
    return found


def file_labels(record):
    failed = {_test_file(node) for node in record["FAIL_TO_PASS"]}
    if None in failed:
        raise ValueError("Unresolvable failing test identity")
    passed = {_test_file(node) for node in record["PASS_TO_PASS"]} - {None}
    return {path: int(path in failed) for path in failed | passed}


def download(tasks_per_repo=12):
    import pyarrow.parquet as pq
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "source-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        with urlopen(f"https://huggingface.co/api/datasets/{DATASET}", timeout=45) as response:
            info = json.load(response)
        revision = info["sha"]
        with urlopen(f"https://huggingface.co/api/datasets/{DATASET}/tree/{revision}/data", timeout=45) as response:
            files = json.load(response)
        manifest = {"dataset": DATASET, "revision": revision,
                    "source_url": f"https://huggingface.co/datasets/{DATASET}",
                    "files": [{"path": item["path"], "sha256": item["lfs"]["oid"]} for item in files if item["path"].endswith(".parquet")],
                    "label_semantics": "publisher-validated synthetic bug mutations; patch introduces the bug"}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    def one(item):
        path = fetch(f"https://huggingface.co/datasets/{DATASET}/resolve/{manifest['revision']}/{item['path']}", ROOT / item["path"], item["sha256"])
        print("Downloaded/verified", item["path"], flush=True)
        return path
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(one, manifest["files"]))
    profile_path = fetch("https://raw.githubusercontent.com/SWE-bench/SWE-smith/main/swesmith/profiles/python.py", ROOT / "profiles-python.py", manifest.get("profile_sha256"))
    identities = profiles(profile_path.read_text(encoding="utf-8"))
    selected = defaultdict(list)
    scanned = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["repo", "instance_id", "patch", "FAIL_TO_PASS", "PASS_TO_PASS"]):
            for record in batch.to_pylist():
                scanned += 1
                identity = identities.get(record["repo"].lower())
                if identity is None:
                    continue
                try:
                    labels = file_labels(record)
                except ValueError:
                    continue
                if set(labels.values()) != {0, 1}:
                    continue
                upstream, commit = identity
                item = {"repository_id": upstream, "base_commit": commit, "task_id": record["instance_id"],
                        "patch": record["patch"], "file_labels": labels,
                        "record_sha256": digest(json.dumps(record, sort_keys=True).encode())}
                bucket = selected[upstream]
                bucket.append(item)
                bucket.sort(key=lambda value: digest(value["task_id"].encode()))
                del bucket[tasks_per_repo:]
    output = ROOT / "selected-tasks.json"
    output.write_text(json.dumps(dict(selected)), encoding="utf-8")
    manifest.update(scanned_records=scanned, candidate_repositories=len(selected), profile_sha256=digest(profile_path.read_bytes()), tasks_per_repository=tasks_per_repo)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Selected {sum(map(len, selected.values()))} tasks across {len(selected)} upstream repositories", flush=True)
    return selected


def extract_python(archive, destination):
    """Copy regular Python blobs only; reject traversal and ignore links."""
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            parts = PurePosixPath(member.name).parts[1:]
            if not member.isfile() or not parts or not parts[-1].endswith(".py"):
                continue
            if ".." in parts or any(part.startswith(".") for part in parts) or member.size > 10_000_000:
                continue
            relative = PurePosixPath(*parts)
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Archive path escapes snapshot")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as stream:
                target.write_bytes(stream.read())


def task_rows(record, snapshot):
    """Apply the bug patch, derive static features, restore original bytes."""
    sources, tests = discover(snapshot)
    labels = {path: label for path, label in record["file_labels"].items() if path in tests}
    if any(label == 1 and not (snapshot / path).is_file() for path, label in record["file_labels"].items()):
        raise ValueError("A failing test identity does not resolve to an existing pinned Python file")
    if set(labels.values()) != {0, 1}:
        raise ValueError("Resolved test files do not retain both file-level classes")
    paths = PATCH_PATH.findall(record["patch"])
    if not paths or any(old != new or new not in sources for old, new in paths):
        raise ValueError("Only verified existing Python source mutations are accepted")
    changed = sorted({new for _, new in paths})
    backups = {path: (snapshot / path).read_bytes() for path in changed}
    try:
        patch = record["patch"].encode()
        environment = {key: value for key, value in os.environ.items() if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"}}
        environment["GIT_CEILING_DIRECTORIES"] = str(snapshot.parent.resolve())
        listing = subprocess.run(["git", "-c", "core.quotePath=false", "apply", "--numstat", "-z", "--"], cwd=snapshot, input=patch, capture_output=True, timeout=30, env=environment)
        parsed = []
        for entry in listing.stdout.decode("utf-8").split("\0"):
            if entry:
                fields = entry.split("\t", 2)
                if len(fields) != 3 or not fields[0].isdigit() or not fields[1].isdigit():
                    raise ValueError("Only verified existing Python source mutations are accepted")
                parsed.append(fields[2])
        if listing.returncode or len(parsed) != len(paths) or set(parsed) != set(changed):
            raise ValueError("Only verified existing Python source mutations are accepted")
        process = subprocess.run(["git", "apply", "--check", "--"], cwd=snapshot, input=patch, capture_output=True, timeout=30, env=environment)
        if process.returncode:
            raise ValueError("Mutation patch does not apply to the pinned source snapshot")
        process = subprocess.run(["git", "apply", "--"], cwd=snapshot, input=patch, capture_output=True, timeout=30, env=environment)
        if process.returncode:
            raise ValueError("Mutation patch application failed")
        distances = _impact_distances(changed, build_dependency_graph(snapshot))
        rows = []
        for test, label in sorted(labels.items()):
            depth = distances.get(test, -1)
            row = dict.fromkeys(FEATURE_COLUMNS)
            row.update(repository_id=record["repository_id"], commit_sha=record["base_commit"], task_id=record["task_id"],
                committed_at="", split="repository_grouped", test_file=test, test_id="",
                changed_source_file_count=len(changed), test_imports_changed_file=int(depth == 1),
                test_is_direct_candidate=int(depth == 1), test_is_indirect_candidate=int(depth > 1),
                dependency_distance=depth, is_newly_added_file=0, has_historical_test_data=0,
                label_test_failed=label, label_available=1, label_provenance="swesmith_validated_synthetic_mutation",
                source_record_sha256=record["record_sha256"], task_timestamp_available=0)
            rows.append(row)
        return rows
    finally:
        for path, content in backups.items():
            (snapshot / path).write_bytes(content)


def build(target=100, tasks_per_repo=12):
    if not 13 <= target <= 100:
        raise ValueError("Choose a combined target between 13 and 100 repositories")
    selected_path = ROOT / "selected-tasks.json"
    manifest_path = ROOT / "source-manifest.json"
    cached_count = json.loads(manifest_path.read_text(encoding="utf-8")).get("tasks_per_repository") if manifest_path.exists() else None
    selected = json.loads(selected_path.read_text(encoding="utf-8")) if selected_path.exists() and cached_count == tasks_per_repo else download(tasks_per_repo)
    # Preserve the existing natural-bug annotations, aggregated to the deployment
    # unit: one test-file row per task, failed if any observed case in it failed.
    groups = {}
    with (DATASETS_DIR / "swe-bench-expanded.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["repository_id"].lower(), row["task_id"], row["test_file"])
            if key not in groups:
                groups[key] = {**row, "repository_id": key[0], "test_id": "", "label_provenance": "swe_bench_natural_bug_file_aggregate", "task_timestamp_available": 1}
            groups[key]["label_test_failed"] = max(int(groups[key]["label_test_failed"]), int(row["label_test_failed"]))
    rows = list(groups.values())
    repositories = {row["repository_id"] for row in rows}
    status_path = ROOT / "build-status.json"
    status = {}
    cache = ROOT / "features"
    cache.mkdir(exist_ok=True)
    for upstream, tasks in sorted(selected.items(), key=lambda item: digest(item[0].encode())):
        if upstream in repositories:
            continue
        if len(repositories) >= target:
            break
        produced, failures = [], []
        try:
            for task in tasks:
                protocol = digest(b"".join(Path(__file__).with_name(name).read_bytes() for name in ("scope_dataset.py", "test_discovery.py", "dependency_analyser.py", "benchmark_builder.py", "config_manager.py")))
                key = digest((protocol + json.dumps(task, sort_keys=True)).encode())
                saved = cache / f"{key}.json"
                try:
                    commit = task["base_commit"]
                    directory = ROOT / "snapshots" / upstream.replace("/", "--") / commit
                    marker = directory / ".snapshot-complete"
                    if not saved.exists() and not marker.exists():
                        archive = fetch(f"https://codeload.github.com/{upstream}/tar.gz/{commit}", ROOT / "archives" / f"{upstream.replace('/', '--')}-{commit}.tar.gz")
                        extract_python(archive, directory)
                        marker.write_text(commit, encoding="utf-8")
                    if saved.exists():
                        cached = json.loads(saved.read_text(encoding="utf-8"))
                        task_data = cached["rows"]
                        if cached["rows_sha256"] != digest(json.dumps(task_data, sort_keys=True).encode()):
                            raise ValueError("Cached feature rows failed their integrity check")
                    else:
                        task_data = task_rows(task, directory)
                        saved.write_text(json.dumps({"rows": task_data, "rows_sha256": digest(json.dumps(task_data, sort_keys=True).encode())}), encoding="utf-8")
                    produced.extend(task_data)
                except Exception as exc:
                    failures.append({"task": task["task_id"], "reason": str(exc)})
            if len({row["task_id"] for row in produced}) < 3:
                raise ValueError("Fewer than three usable independent mutation tasks")
            rows.extend(produced)
            repositories.add(upstream)
            status[upstream] = {"status": "included", "rows": len(produced), "tasks": len({row["task_id"] for row in produced}), "skipped_tasks": failures}
        except Exception as exc:
            status[upstream] = {"status": "excluded", "reason": str(exc), "skipped_tasks": failures}
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"Scope {len(repositories)}/{target}: {upstream} {status[upstream]['status']}", flush=True)
    if len(repositories) < target:
        raise ValueError(f"Only {len(repositories)} repositories contributed usable labelled rows; target not achieved")
    ordered = sorted(repositories, key=lambda value: digest(("scope-split-42:" + value).encode()))
    test_set = set(ordered[:max(2, int(target*.15))])
    calibration_set = set(ordered[max(2, int(target*.15)):max(4, int(target*.3))])
    for row in rows:
        row["split_strategy"] = "repository_disjoint"
        row["split"] = "test" if row["repository_id"] in test_set else "validation" if row["repository_id"] in calibration_set else "train"
    path = DATASETS_DIR / f"scope-{target}.csv"
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"dataset": str(path), "row_count": len(rows), "task_count": len({(row['repository_id'], row['task_id']) for row in rows}),
        "repository_count": len(repositories), "repositories": sorted(repositories), "positive_row_count": sum(int(row["label_test_failed"]) for row in rows),
        "label_unit": "test_file", "provenance_counts": dict(Counter(row["label_provenance"] for row in rows)),
        "source_manifest": str(ROOT / "source-manifest.json"), "dataset_sha256": digest(path.read_bytes()),
        "limitations": ["Synthetic bug mutations are publisher-validated, not locally executed arbitrary-commit CI outcomes.",
                        "Mutation generation timestamps are unavailable; no chronological evaluation is claimed.",
                        "Tasks are conditioned on known bugs; calibrated scores are not established arbitrary-commit CI failure probabilities.",
                        "Dynamic coverage, test durations and prior failure histories are unavailable for imported mutation tasks."]}
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "repositories"}, indent=2), flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "build"))
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--tasks-per-repo", type=int, default=12)
    args = parser.parse_args()
    download(args.tasks_per_repo) if args.action == "download" else build(args.target, args.tasks_per_repo)


if __name__ == "__main__":
    main()
