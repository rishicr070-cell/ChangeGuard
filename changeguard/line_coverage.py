"""Changed-line overlap from observed execution coverage with revision checks."""
from difflib import SequenceMatcher

from .git_analyser import changed_file_records, file_at_revision, first_parent, resolve_commit


def changed_line_coverage(repo_path, revision, mapping):
    """Compare a change with coverage measured at its parent or target commit.

    Parent coverage is valid prior evidence for prediction. Target coverage is
    useful for retrospective analysis but must not be fed into training rows
    as though it were available before executing the target tests.
    """
    sha = resolve_commit(repo_path, revision)
    parent = first_parent(repo_path, sha)
    coverage_sha = mapping.get("commit_sha")
    if coverage_sha not in {sha, parent} or coverage_sha is None:
        raise ValueError("Coverage must reference the target commit or its first parent; stale line numbers cannot be compared.")
    changed = {}
    for record in changed_file_records(repo_path, sha):
        if not record["path"].endswith(".py"):
            continue
        old_path = record.get("old_path", record["path"])
        before = (file_at_revision(repo_path, parent, old_path) or "").splitlines() if parent else []
        after = (file_at_revision(repo_path, sha, record["path"]) or "").splitlines()
        lines = set()
        for tag, i, j, a, b in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
            if tag != "equal":
                lines.update(range(i + 1, j + 1) if coverage_sha == parent else range(a + 1, b + 1))
        if lines:
            changed[old_path if coverage_sha == parent else record["path"]] = lines
    denominator = sum(len(lines) for lines in changed.values())
    fractions = {
        test: sum(len(lines & set(files.get(path, []))) for path, lines in changed.items()) / denominator
        if denominator else 0.0
        for test, files in mapping.get("coverage_mappings", {}).items()
    }
    return {"fractions": fractions, "changed_line_count": denominator,
            "coverage_commit": coverage_sha, "is_prior_evidence": coverage_sha == parent,
            "unmeasurable_new_lines": coverage_sha == parent}
