"""Write the active pytest file inventory after marker/config deselection."""
import json
import os
from pathlib import Path

import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Positional test paths/addopts must not expand a saved execution plan."""
    approved = os.environ.get("CHANGEGUARD_APPROVED_FILE")
    if not approved:
        return
    target = Path(approved).resolve()
    selected = [item for item in items if Path(item.path).resolve() == target]
    deselected = [item for item in items if Path(item.path).resolve() != target]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected


def pytest_collection_finish(session):
    root = Path(session.config.rootpath)
    files = sorted({Path(item.path).relative_to(root).as_posix() for item in session.items})
    destination = os.environ.get("CHANGEGUARD_INVENTORY_FILE")
    if destination:
        Path(destination).write_text(json.dumps({"files": files, "case_count": len(session.items)}), encoding="utf-8")
