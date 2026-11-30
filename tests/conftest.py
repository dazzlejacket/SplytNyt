"""Shared pytest fixtures for headless Qt tests."""

from __future__ import annotations

import os

import pytest

_QT_APP = None


@pytest.fixture(scope="session", autouse=True)
def _keep_qapplication_alive():
    """Keep a single QApplication alive for the full test session.

    When individual tests create a local ``QApplication([])``, Python may
    garbage-collect it between tests while Qt widgets/pixmaps are still
    pending deletion, causing a native crash (0xC0000409 / SIGSEGV) on exit
    under ``QT_QPA_PLATFORM=offscreen``.
    """
    global _QT_APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except Exception:
        yield
        return
    _QT_APP = QApplication.instance() or QApplication([])
    yield
    if _QT_APP is not None:
        _QT_APP.closeAllWindows()
        _QT_APP.processEvents()
