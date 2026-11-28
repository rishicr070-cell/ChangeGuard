"""Shared leakage boundaries and auditable training provenance."""

import hashlib
import json
from datetime import datetime, timezone


def timestamp(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return (
        parsed.replace(tzinfo=timezone.utc)
        if parsed.tzinfo is None
        else parsed.astimezone(timezone.utc)
    )


def linked_groups(rows):
    """Connected task/commit groups: either shared identity binds rows together."""
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for field in ("commit_sha", "task_id"):
            if row.get(field):
                token = (row.get("repository_id", "local"), field, row[field])
                if token in seen:
                    parents[root(i)] = root(seen[token])
                seen[token] = i
    return [str(root(i)) for i in range(len(rows))]


def training_provenance(training, calibration):
    def describe(rows):
        verified = all(
            r.get("repository_id") and r.get("commit_sha") and r.get("committed_at") for r in rows
        )
        try:
            dates = [timestamp(r["committed_at"]) for r in rows] if verified else []
        except (ValueError, TypeError):
            verified, dates = False, []
        return {
            "verified": verified and bool(rows),
            "rows": len(rows),
            "repositories": sorted({r["repository_id"] for r in rows if r.get("repository_id")}),
            "min_timestamp": min(dates).isoformat() if dates else None,
            "max_timestamp": max(dates).isoformat() if dates else None,
            "row_sha256": hashlib.sha256(
                json.dumps(rows, sort_keys=True, default=str).encode()
            ).hexdigest(),
        }

    return {
        "schema_version": 1,
        "training": describe(training),
        "calibration": describe(calibration),
    }


def validate_held_out(bundle, repository_id, target_timestamp):
    provenance = bundle.get("evaluation_provenance", {})
    for name in ("training", "calibration"):
        part = provenance.get(name, {})
        if not part.get("verified"):
            raise ValueError(f"Model {name} provenance is missing/unverified")
        if repository_id in part.get("repositories", []):
            raise ValueError(f"Target repository appears in model {name} data")
        if not part.get("max_timestamp") or timestamp(part["max_timestamp"]) >= timestamp(
            target_timestamp
        ):
            raise ValueError(f"Model {name} data is not strictly older than the evaluation commit")
