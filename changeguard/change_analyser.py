"""Compare a commit with its first parent and trace test impact."""

from __future__ import annotations

import ast
from collections import deque

from .dependency_analyser import infer_test_relationships
from .git_analyser import changed_file_records, file_at_revision, first_parent, resolve_commit


def _parse(source: str | None, filename: str) -> ast.AST | None:
    if source is None:
        return None
    try:
        return ast.parse(source, filename=filename)
    except SyntaxError:
        return None


def _definitions(tree: ast.AST | None) -> dict[str, str]:
    if tree is None:
        return {}
    definitions: dict[str, str] = {}

    def visit(body: list[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{node.name}"
                definitions[name] = ast.dump(node, include_attributes=False)
                if isinstance(node, ast.ClassDef):
                    visit(node.body, f"{name}.")
    visit(tree.body)  # type: ignore[attr-defined]
    return definitions


def _imports(tree: ast.AST | None) -> set[str]:
    if tree is None:
        return set()
    result: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            dots = "." * node.level
            module = node.module or ""
            result.update(f"{dots}{module}.{alias.name}".rstrip(".") for alias in node.names)
    return result


def _changed_symbols(before: ast.AST | None, after: ast.AST | None) -> dict[str, list[dict[str, str]]]:
    old = _definitions(before)
    new = _definitions(after)
    changes: list[dict[str, str]] = []
    for name in sorted(set(old) | set(new)):
        if name not in old:
            changes.append({"symbol": name, "change": "added"})
        elif name not in new:
            changes.append({"symbol": name, "change": "removed"})
        elif old[name] != new[name]:
            changes.append({"symbol": name, "change": "modified"})
    return {"functions_and_classes": changes}


def _reverse_graph(graph: dict[str, list[str]]) -> dict[str, list[str]]:
    reverse: dict[str, list[str]] = {node: [] for node in graph}
    for importer, imported_files in graph.items():
        for imported in imported_files:
            reverse.setdefault(imported, []).append(importer)
    return reverse


def _impact_distances(changed_files: list[str], graph: dict[str, list[str]]) -> dict[str, int]:
    reverse = _reverse_graph(graph)
    distances: dict[str, int] = {}
    queue: deque[tuple[str, int]] = deque((path, 0) for path in changed_files if path in graph)
    visited = set(changed_files)
    while queue:
        node, distance = queue.popleft()
        for dependent in reverse.get(node, []):
            if dependent not in visited:
                visited.add(dependent)
                distances[dependent] = distance + 1
                queue.append((dependent, distance + 1))
    return distances


def build_change_report(
    repo_path, revision: str, source_files: list[str], test_files: list[str], graph: dict[str, list[str]]
) -> dict[str, object]:
    """Create a no-test-execution impact report for one commit."""
    sha = resolve_commit(repo_path, revision)
    parent = first_parent(repo_path, sha)
    records = changed_file_records(repo_path, sha)
    changed_python = [record["path"] for record in records if record["path"].endswith(".py")]
    symbol_changes: dict[str, object] = {}
    import_changes: dict[str, dict[str, list[str]]] = {}
    for record in records:
        path = record["path"]
        if not path.endswith(".py"):
            continue
        old_path = record.get("old_path", path)
        before = _parse(file_at_revision(repo_path, parent, old_path) if parent else None, old_path)
        after = _parse(file_at_revision(repo_path, sha, path), path)
        symbol_changes[path] = _changed_symbols(before, after)
        old_imports, new_imports = _imports(before), _imports(after)
        import_changes[path] = {"added": sorted(new_imports - old_imports), "removed": sorted(old_imports - new_imports)}

    distances = _impact_distances(changed_python, graph)
    inferred = infer_test_relationships(source_files, test_files, graph)
    direct: set[str] = {test for test, distance in distances.items() if test in test_files and distance == 1}
    for test, links in inferred.items():
        if any(link["source_file"] in changed_python for link in links):
            direct.add(test)
    indirect = {test for test, distance in distances.items() if test in test_files and distance > 1} - direct
    test_distances = {test: distances.get(test, 1 if test in direct else None) for test in sorted(direct | indirect)}

    return {
        "commit": sha,
        "baseline_parent": parent,
        "changed_files": records,
        "changed_python_files": changed_python,
        "changed_symbols": symbol_changes,
        "changed_imports": import_changes,
        "directly_affected_tests": sorted(direct),
        "indirectly_affected_tests": sorted(indirect),
        "dependency_depth": test_distances,
        "coverage_evidence": {"available": False, "note": "This static change report does not execute tests; supply collected parent coverage to the recommendation workflow."},
        "limitations": [
            "Impact paths use the supplied static import graph; CLI reports use the requested revision's Git snapshot.",
            "Dynamic imports, fixtures, plugins, and runtime reflection are not resolved.",
            "Affected tests are candidates only; ChangeGuard did not run them in this command.",
        ],
    }
