"""Read historical Python files directly from Git, without a filesystem checkout."""
import re
import subprocess
from pathlib import Path

from .cache import SnapshotCache
from .config_manager import current_config
from .dependency_analyser import imports_for_file
from .test_discovery import IGNORED_PARTS, excluded, is_test_file, under_roots
from .utils import run_command


def python_snapshot(repository: Path, revision: str, include_test_symbols: bool = False):
    config = current_config(repository)
    revision = run_command(["git", "rev-parse", f"{revision}^{{commit}}"], cwd=repository).strip()
    cache = SnapshotCache(config.cache, repository)
    key = f"discovery-v2:{repository.resolve()}:{revision}:{config.repository}"
    cached = cache.get(key) if not include_test_symbols else None
    if isinstance(cached, list) and len(cached) == 3:
        return tuple(cached)
    paths = [path for path in run_command(["git", "ls-tree", "-r", "--name-only", revision], cwd=repository).splitlines()
             if path.endswith(".py") and not any(part in IGNORED_PARTS for part in Path(path).parts)
             and not excluded(path, config.repository.exclude_patterns)]
    if not paths:
        return ([], [], {}, {}) if include_test_symbols else ([], [], {})
    result = subprocess.run(["git", "cat-file", "--batch"], cwd=repository,
        input="".join(f"{revision}:{path}\n" for path in paths).encode(),
        capture_output=True, check=True, timeout=300)
    content = result.stdout
    offset = 0
    texts = {}
    for path in paths:
        end = content.index(b"\n", offset)
        header = content[offset:end].split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Cannot load Python blob: {path}")
        size = int(header[2])
        raw = content[end + 1:end + 1 + size]
        try:
            texts[path] = raw.decode("utf-8")
        except UnicodeDecodeError:
            texts[path] = ""  # Match static analyser's unsupported-encoding fallback.
        offset = end + size + 2
    index = {}
    for path in paths:
        parts = list(Path(path).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        if parts:
            index[".".join(parts)] = path
            if parts[0] == "src" and len(parts) > 1:
                index[".".join(parts[1:])] = path
    root = Path("/changeguard-virtual-snapshot")
    tests = [path for path in paths if is_test_file(root / path, root, config.repository)]
    sources = [path for path in paths if path not in set(tests) and under_roots(path, config.repository.source_roots)]
    module_names = {}
    for name, location in index.items():
        module_names.setdefault(location, name)
    graph = {path: imports_for_file(root / path, root, index, texts[path], module_names.get(path, "")) for path in paths}
    if include_test_symbols:
        symbols = {}
        for path in tests:
            for name in re.findall(r"^\s*(?:async\s+)?def\s+(test_\w+)\s*\(", texts[path], re.MULTILINE):
                symbols.setdefault(name, set()).add(path)
        return sorted(sources), sorted(tests), graph, symbols
    result = sorted(sources), sorted(tests), graph
    cache.put(key, result)
    return result
