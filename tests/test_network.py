from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from urbanstreets.network import (
    Arcs,
    arcs_around,
    outside_links,
    replace_part,
    split_arcs,
)
from urbanstreets.utils import carriageway_width, is_false, is_true, ranks

SCHEMA = SimpleNamespace(source="source", target="target")


@pytest.fixture
def streets():
    return gpd.GeoDataFrame(
        {
            "source": pd.array([5, 7, 5], dtype="int64[pyarrow]"),
            "target": pd.array([7, 9, 9], dtype="int64[pyarrow]"),
            "borne_debut_gauche": ["1", "11", "21"],
            "borne_fin_gauche": ["9", "19", "29"],
        },
        geometry=shapely.from_wkt(
            [
                "LINESTRING Z (0 0 1, 10 0 2)",
                "LINESTRING Z (10 0 2, 10 20 4)",
                "LINESTRING Z (0 0 1, 10 20 4)",
            ]
        ),
        index=[100, 200, 300],
        crs=2154,
    )


def test_arcs(streets):
    arcs = Arcs(streets, SCHEMA)
    assert len(arcs) == 3 and "3 arcs" in repr(arcs)
    assert arcs.next_id == 10
    assert arcs.length[:2].tolist() == [10, 20]


def test_node_points(streets):
    points = Arcs(streets, SCHEMA).node_points([9, 5, 7, 9])
    xyz = shapely.get_coordinates(points, include_z=True).tolist()
    assert xyz == [[10, 20, 4], [0, 0, 1], [10, 0, 2], [10, 20, 4]]


@pytest.mark.parametrize("node", [1, 8, 99])
def test_node_points_unknown(streets, node):
    with pytest.raises(ValueError):
        Arcs(streets, SCHEMA).node_points([5, node])


def test_split_arcs(streets):
    arcs = Arcs(streets, SCHEMA)
    cut = np.array([1]), np.array([5.0]), np.array([10])
    rows, parts = split_arcs(streets, SCHEMA, arcs, *cut)
    assert rows.index.tolist() == [200, 200]
    assert rows["source"].tolist() == [7, 10]
    assert rows["target"].tolist() == [10, 9]
    assert rows["source"].dtype == streets["source"].dtype
    assert rows.length.tolist() == [5, 15]
    assert parts["row"].tolist() == [1, 1]
    # an address is only known at the ends of the original arc
    assert rows["borne_debut_gauche"].isna().tolist() == [False, True]
    assert rows["borne_fin_gauche"].isna().tolist() == [True, False]


def test_masks_and_ranks():
    values = pd.Series([True, False, None], dtype="bool[pyarrow]")
    assert is_true(values).tolist() == [True, False, False]
    assert is_false(values).tolist() == [False, True, False]
    assert ranks(np.array([2, 0, 3])).tolist() == [0, 1, 0, 1, 2]


def test_carriageway_width():
    data = pd.DataFrame(
        {
            "nombre_de_voies": pd.array([2, 2, None, 0], dtype="int64[pyarrow]"),
            "largeur_de_chaussee": pd.array([7, None, 0, None], "double[pyarrow]"),
        }
    )
    assert carriageway_width(data).tolist() == [7, 6, 3, 3]
    assert carriageway_width(data, 3.5).tolist() == [7, 7, 3.5, 3.5]
    assert carriageway_width(data[[]]).tolist() == [3, 3, 3, 3]


@pytest.fixture
def line():
    """Ten arcs of 100 m in line, the nodes 0 to 10, the labels 0 to 90"""
    return gpd.GeoDataFrame(
        {"source": range(10), "target": range(1, 11), "name": list("abcdefghij")},
        geometry=[
            shapely.LineString([(100 * i, 0), (100 * i + 100, 0)]) for i in range(10)
        ],
        index=range(0, 100, 10),
        crs=2154,
    )


def test_arcs_around(line):
    core = np.arange(10) == 3
    # the arcs that meet its nodes, and the last one for the numbers
    part = arcs_around(line, SCHEMA, core, 50)
    assert np.flatnonzero(part).tolist() == [2, 3, 4, 9]
    part = arcs_around(line, SCHEMA, core, 150)
    assert np.flatnonzero(part).tolist() == [1, 2, 3, 4, 5, 9]
    assert core.sum() == 1
    # the largest node and label are not on the last row
    turned = line.iloc[::-1]
    part = arcs_around(turned, SCHEMA, core[::-1], 50)
    assert turned.index[part].tolist() == [90, 40, 30, 20, 0]


def test_outside_links(line):
    part = np.isin(np.arange(10), [2, 3, 9])
    a, b = outside_links(line, SCHEMA, part)
    # 0-1-2 leaves a single border node, 4 to 9 joins the two sides
    pairs = {frozenset(x) for x in zip(a.tolist(), b.tolist(), strict=True)}
    assert {x for x in pairs if len(x) == 2} == {frozenset([4, 9])}
    assert all(len(x) == 0 for x in outside_links(line, SCHEMA, np.ones(10, bool)))


def test_replace_part(line):
    part = np.isin(np.arange(10), [2, 3, 4, 9])
    changed = line.loc[[20, 40, 90]].assign(name="z")
    added = line.loc[[20, 30]].set_axis([91, 30])
    res = replace_part(line, part, pd.concat([changed, added]))
    # the rows kept at their place, those added at the end, as the row 30 joined again
    assert res.index.tolist() == [0, 10, 20, 40, 50, 60, 70, 80, 90, 91, 30]
    assert "".join(res["name"]) == "abzzfghizcd"
    assert res.crs == line.crs
    assert replace_part(line, part, line.loc[part]).equals(line)
    assert replace_part(line, part, line.iloc[:0]).index.tolist() == [
        0,
        10,
        50,
        60,
        70,
        80,
    ]
