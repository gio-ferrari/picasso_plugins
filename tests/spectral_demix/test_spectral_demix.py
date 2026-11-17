"""Tests for render/spectral_demix.py.

Also meant as an example for plugin authors: test the plain functions with
small synthetic data, and leave the dialogs alone.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def demix(load_plugin):
    return load_plugin("spectral_demix")


def square(demix, name, x0, y0, size=10.0):
    vertices = np.array(
        [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]]
    )
    return demix.PolygonSelection(name, vertices, "#000000")


def test_assign_polygons_labels_inside_and_outside(demix):
    p1 = np.array([5.0, 25.0, 50.0])
    p2 = np.array([5.0, 25.0, 50.0])
    polygons = [square(demix, "a", 0, 0), square(demix, "b", 20, 20)]
    labels = demix.assign_polygons(p1, p2, polygons)
    np.testing.assert_array_equal(labels, [0, 1, -1])


def test_assign_polygons_first_polygon_wins_on_overlap(demix):
    polygons = [square(demix, "a", 0, 0), square(demix, "b", 5, 5)]
    labels = demix.assign_polygons(np.array([7.0]), np.array([7.0]), polygons)
    np.testing.assert_array_equal(labels, [0])


def test_assign_polygons_ignores_non_finite_and_degenerate(demix):
    p1 = np.array([np.nan, 5.0, np.inf])
    p2 = np.array([5.0, 5.0, 5.0])
    line = demix.PolygonSelection("line", np.array([[0, 0], [10, 10]]), "k")
    polygons = [line, square(demix, "a", 0, 0)]
    labels = demix.assign_polygons(p1, p2, polygons)
    np.testing.assert_array_equal(labels, [-1, 1, -1])


@pytest.mark.parametrize(
    "name, expected",
    [
        ("dye A", "dye_A"),
        ("../../etc", ".._.._etc"),
        ("Cy3B/Atto", "Cy3B_Atto"),
        ("***", "population"),
    ],
)
def test_safe_name(demix, name, expected):
    assert demix.safe_name(name) == expected


def test_find_photon_columns_orders_best_guesses_first(demix):
    locs = pd.DataFrame(
        {
            "x": [1.0],
            "photons_ch1": [1.0],
            "photons_ch0": [1.0],
            "extra_photons": [1.0],
            "label": ["a"],
        }
    )
    assert demix.find_photon_columns(locs) == [
        "photons_ch0",
        "photons_ch1",
        "extra_photons",
        "x",
    ]
