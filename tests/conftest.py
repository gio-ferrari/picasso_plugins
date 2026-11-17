"""Shared test infrastructure for the plugins in this registry.

Run from the repository root, in an environment with Picasso installed::

    python -m pytest

Plugins are looked up by their ``id`` in ``index.json``, which never changes
for the lifetime of a plugin (only ``version`` and ``sha256`` do). Per-plugin
tests live in ``tests/<id>/`` and get the module through the ``load_plugin``
fixture::

    def test_something(load_plugin):
        demix = load_plugin("spectral_demix")
        ...

Plugin files are not importable by name (``3D_avg.py`` starts with a digit
and the app folders are not packages), so they are loaded from their path
the same way Picasso loads them.

This file is shared by every plugin's tests and is code-owned; per-plugin
``conftest.py`` files are not allowed, so that no plugin's tests can change
how another plugin's tests run.
"""

import glob
import importlib.util
import json
import os
import sys

# Before anything imports Qt or matplotlib: no windows, no display needed.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(REPO_ROOT, "tests")

with open(os.path.join(REPO_ROOT, "index.json"), encoding="utf-8") as _f:
    ENTRIES = {entry["id"]: entry for entry in json.load(_f)["plugins"]}

_modules: dict = {}


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "cuda: needs a CUDA-capable NVIDIA GPU; skipped when none is found",
    )
    nested = glob.glob(os.path.join(TESTS_DIR, "*", "**", "conftest.py"),
                       recursive=True)
    if nested:
        rel = ", ".join(os.path.relpath(p, REPO_ROOT) for p in nested)
        raise pytest.UsageError(
            f"Per-plugin conftest.py files are not allowed ({rel}). Put "
            "fixtures in the test module itself, or propose them for "
            "tests/conftest.py."
        )


def pytest_generate_tests(metafunc):
    # A test taking a ``plugin_id`` argument runs once per registry entry.
    # Too-old Picasso is skipped here rather than in load_plugin, so that
    # fixtures such as stub_window are never even set up for it.
    if "plugin_id" in metafunc.fixturenames:
        params = []
        for plugin_id in sorted(ENTRIES):
            marks = []
            reason = _too_old_reason(ENTRIES[plugin_id])
            if reason:
                marks.append(pytest.mark.skip(reason=reason))
            params.append(pytest.param(plugin_id, marks=marks))
        metafunc.parametrize("plugin_id", params)


@pytest.fixture(scope="session")
def registry() -> dict:
    """The ``index.json`` entries, keyed by plugin id."""
    return ENTRIES


def _cuda_available() -> bool:
    try:
        from numba import cuda

        return cuda.is_available()
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if _cuda_available():
        return
    skip = pytest.mark.skip(reason="no CUDA-capable GPU available")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)


def _version_tuple(version: str) -> tuple:
    try:
        from packaging.version import Version

        return Version(version).release
    except Exception:
        parts = []
        for part in version.split(".")[:3]:
            digits = "".join(c for c in part if c.isdigit())
            parts.append(int(digits or 0))
        return tuple(parts)


def _too_old_reason(entry: dict) -> str | None:
    """Skip reason if the installed Picasso is older than the entry allows."""
    minimum = entry.get("min_picasso_version")
    if not minimum:
        return None
    import picasso

    if _version_tuple(picasso.__version__) >= _version_tuple(minimum):
        return None
    return (
        f"{entry['id']} needs Picasso >= {minimum}, installed is "
        f"{picasso.__version__}"
    )


def _load(plugin_id: str):
    """Import a plugin by id, as Picasso does, caching the module."""
    if plugin_id in _modules:
        return _modules[plugin_id]
    if plugin_id not in ENTRIES:
        raise KeyError(
            f"No plugin with id {plugin_id!r} in index.json; known ids: "
            f"{', '.join(sorted(ENTRIES))}"
        )
    entry = ENTRIES[plugin_id]
    reason = _too_old_reason(entry)
    if reason:
        pytest.skip(reason)
    path = os.path.join(REPO_ROOT, entry["file"])
    # Registered in sys.modules before executing, like Picasso's loader:
    # @dataclass and friends look the module up while it is still running.
    name = "picasso_plugin_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        with open(path, encoding="utf-8") as f:
            exec(compile(f.read(), path, "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    _modules[plugin_id] = module
    return module


@pytest.fixture(scope="session")
def load_plugin():
    """``load_plugin(id)`` returns the imported plugin module.

    Skips the test if the installed Picasso is older than the plugin's
    ``min_picasso_version``.
    """
    return _load


@pytest.fixture(scope="session")
def qapp():
    """The QApplication, created once, for tests that build widgets."""
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


@pytest.fixture
def stub_window(qapp):
    """A bare main window with the ``plugin_menu`` every Picasso app has.

    Enough for ``Plugin(window).execute()``; anything app-specific (e.g.
    Render's ``view``) must be stubbed by the test that needs it.
    """
    from PyQt6 import QtWidgets

    window = QtWidgets.QMainWindow()
    window.plugin_menu = window.menuBar().addMenu("Plugins")
    yield window
    window.deleteLater()
