"""Observed file-level coverage contexts for large parameterized suites."""
import coverage
import pytest


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    collector = coverage.Coverage.current()
    if collector is not None:
        context = item.nodeid.split("::", 1)[0] + "::file"
        if getattr(collector, "_changeguard_file_context", None) != context:
            collector.switch_context(context)
            collector._changeguard_file_context = context
    yield
    # switch_context flushes coverage data. Repeating it for every parameterized
    # case defeats file-level contexts even when the context string is unchanged.
    if collector is not None and (nextitem is None or nextitem.nodeid.split("::", 1)[0] != item.nodeid.split("::", 1)[0]):
        collector.switch_context("")
        collector._changeguard_file_context = None
