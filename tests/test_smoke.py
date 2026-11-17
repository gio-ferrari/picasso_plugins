"""Checks run on every plugin in index.json, with no work from its author.

They load each plugin against the installed Picasso and exercise the entry
points Picasso itself calls: the GUI ``Plugin`` class, ``PICASSO_API`` and
``register_cli``. This catches what compiling alone cannot, above all a
plugin broken by a change in Picasso's own API.

Every test taking ``plugin_id`` runs once per entry in index.json (see
``pytest_generate_tests`` in conftest.py).
"""

import argparse

import pytest


def test_imports(load_plugin, plugin_id):
    load_plugin(plugin_id)


def test_gui_plugin_executes(load_plugin, registry, stub_window, plugin_id):
    module = load_plugin(plugin_id)
    plugin_class = getattr(module, "Plugin", None)
    if plugin_class is None:
        pytest.skip("no GUI part (API/CLI-only plugin)")
    plugin = plugin_class(stub_window)
    assert plugin.name == registry[plugin_id]["app"], (
        f"Plugin.name is {plugin.name!r} but index.json says app "
        f"{registry[plugin_id]['app']!r}; Picasso would never load it there"
    )
    plugin.execute()
    # Picasso re-runs execute() on a fresh menu when the menu bar is rebuilt.
    stub_window.plugin_menu.clear()
    plugin.execute()


def test_api_exports(load_plugin, plugin_id):
    module = load_plugin(plugin_id)
    exported = getattr(module, "PICASSO_API", None)
    if exported is None:
        pytest.skip("no PICASSO_API")
    if callable(exported):
        exported = exported()
    assert isinstance(exported, dict), "PICASSO_API must be a dict"
    for key, value in exported.items():
        assert isinstance(key, str) and key.isidentifier(), (
            f"PICASSO_API key {key!r} is not a valid Python name"
        )
        assert value is not None, f"PICASSO_API[{key!r}] is None"


def test_cli_registers(load_plugin, plugin_id):
    module = load_plugin(plugin_id)
    register = getattr(module, "register_cli", None)
    if register is None:
        pytest.skip("no register_cli")
    parser = argparse.ArgumentParser(prog="picasso")
    subparsers = parser.add_subparsers()
    register(subparsers)
    assert subparsers.choices, "register_cli added no subcommand"
    for name, sub in subparsers.choices.items():
        func = sub.get_default("func")
        assert callable(func), (
            f"subcommand {name!r} has no handler; call "
            "parser.set_defaults(func=...)"
        )
