"""Build a best-effort static file dependency graph from Python imports."""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

from .test_discovery import python_files


def _module_index(repo_path: Path) -> dict[str, str]:
    index: dict[str, str] = {}
    for path in python_files(repo_path):
        relative = path.relative_to(repo_path)
        module_parts = list(relative.with_suffix("").parts)
        if module_parts[-1] == "__init__":
            module_parts.pop()
        if module_parts:
            module_name = ".".join(module_parts)
            index[module_name] = relative.as_posix()
            # ``src/`` layout projects import ``package.module`` rather than
            # ``src.package.module``. Preserve both names for static matching.
            if module_parts[0] == "src" and len(module_parts) > 1:
                index[".".join(module_parts[1:])] = relative.as_posix()
    return index


def _resolve_from(module: str | None, level: int, current_module: str) -> str | None:
    # Absolute imports (``from package.module import name``) do not inherit the
    # importing module's package path.
    if level == 0:
        return module
    current_parts = current_module.split(".")[:-1]
    current_parts = current_parts[: max(0, len(current_parts) - level + 1)]
    if module:
        current_parts.extend(module.split("."))
    return ".".join(current_parts) or None


@lru_cache(maxsize=20000)
def _import_candidates(source: str, current_module: str) -> tuple[str, ...]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ()
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            candidates.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(node.module, node.level, current_module)
            if base:
                candidates.append(base)
                candidates.extend(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
    return tuple(candidates)


def imports_for_file(path: Path, repo_path: Path, module_index: dict[str, str], source_text: str | None = None, module_name: str | None = None) -> list[str]:
    relative = path.relative_to(repo_path).as_posix()
    current_module = module_name if module_name is not None else next((name for name, location in module_index.items() if location == relative), "")
    try:
        candidates = _import_candidates(path.read_text(encoding="utf-8") if source_text is None else source_text, current_module)
    except (SyntaxError, UnicodeDecodeError):
        return []

    imported: set[str] = set()
    for candidate in candidates:
        parts = candidate.split(".")
        while parts:
            match = ".".join(parts)
            if match in module_index and module_index[match] != relative:
                imported.add(module_index[match])
                break
            parts.pop()
    return sorted(imported)


def build_dependency_graph(repo_path: Path) -> dict[str, list[str]]:
    index = _module_index(repo_path)
    graph: dict[str, list[str]] = {}
    for path in python_files(repo_path):
        graph[path.relative_to(repo_path).as_posix()] = imports_for_file(path, repo_path, index)
    return graph


def direct_test_relationships(test_files: list[str], graph: dict[str, list[str]]) -> dict[str, list[str]]:
    """Map tests to source files they directly import in the project graph."""
    return {test: graph.get(test, []) for test in test_files if graph.get(test)}


def infer_test_relationships(
    source_files: list[str], test_files: list[str], graph: dict[str, list[str]]
) -> dict[str, list[dict[str, str]]]:
    """Return explainable Phase 1 source-to-test links.

    Import links are strongest. Filename and test-name links are deliberately
    labelled as heuristics so later phases can weight them independently.
    """
    source_stems = {Path(source).stem: source for source in source_files}
    relationships: dict[str, list[dict[str, str]]] = {}
    for test in test_files:
        candidates: dict[str, str] = dict.fromkeys(graph.get(test, []), "imports the source module")
        test_stem = Path(test).stem
        normalised = test_stem.removeprefix("test_").removesuffix("_test")
        if normalised in source_stems:
            candidates.setdefault(source_stems[normalised], "test filename matches source filename")
        relationships[test] = [
            {"source_file": source, "reason": reason} for source, reason in sorted(candidates.items())
        ]
    return relationships

