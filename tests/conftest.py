"""
conftest.py
===========
Pytest configuration for the tests/ directory.
Captures the full terminal output of each test run to tests/test_ocp.log.
"""

import os
import pytest


LOG_PATH = os.path.join(os.path.dirname(__file__), "test_ocp.log")


class _LogPlugin:
    """Collect pytest report lines and write them to a log file."""

    def __init__(self):
        self._lines: list[str] = []

    def _add(self, line: str) -> None:
        self._lines.append(line)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when == "setup" and report.failed):
            status = {
                "passed":  "PASSED",
                "failed":  "FAILED",
                "skipped": "SKIPPED",
            }.get(report.outcome, report.outcome.upper())
            self._add(f"{status:8s} {report.nodeid}")
            if report.longreprtext:
                for line in report.longreprtext.splitlines():
                    self._add(f"         {line}")

    def pytest_warning_recorded(self, warning_message, when, nodeid, location):
        self._add(f"WARNING  {nodeid or ''}: {warning_message.message}")

    def pytest_sessionfinish(self, session, exitstatus):
        passed  = sum(1 for l in self._lines if l.startswith("PASSED"))
        failed  = sum(1 for l in self._lines if l.startswith("FAILED"))
        skipped = sum(1 for l in self._lines if l.startswith("SKIPPED"))
        self._add("")
        self._add(f"{'='*60}")
        self._add(f"{passed} passed, {failed} failed, {skipped} skipped")
        with open(LOG_PATH, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self._lines) + "\n")


def pytest_configure(config):
    config.pluginmanager.register(_LogPlugin(), "_log_plugin")
