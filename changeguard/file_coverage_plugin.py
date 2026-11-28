"""Observed file-level coverage contexts for large parameterized suites."""
import coverage
import pytest


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    collector = coverage.Coverage.current()
    if collector is not None:
        collector.switch_context(item.nodeid.split("::", 1)[0] + "::file")
    yield
    if collector is not None:
        collector.switch_context("")
