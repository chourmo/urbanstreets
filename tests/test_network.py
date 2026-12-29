from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from urbanstreets.network import Arcs, split_arcs, split_edges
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
    with pytest.raises(KeyError):
        Arcs(streets, SCHEMA).node_points([5, node])


def test_split_edges():
    source, target = np.array([1, 2, 3]), np.array([2, 3, 1])
    length = np.array([10.0, 20.0, 30.0])
    cuts = np.array([0, 2, 2]), np.array([4.0, 5.0, 25.0]), np.array([4, 5, 6])
    parts = split_edges(source, target, length, *cuts)
    assert parts["edge"].tolist() == [0, 0, 2, 2, 2]
    assert parts["rank"].tolist() == [0, 1, 0, 1, 2]
    assert parts["start"].tolist() == [0, 4, 0, 5, 25]
    assert parts["end"].tolist() == [4, 10, 5, 25, 30]
    assert parts["source"].tolist() == [1, 4, 3, 5, 6]
    assert parts["target"].tolist() == [4, 2, 5, 6, 1]
    assert parts["first"].tolist() == [True, False, True, False, False]
    assert parts["last"].tolist() == [False, True, False, False, True]
    # the arrays given are not changed
    assert source.tolist() == [1, 2, 3] and target.tolist() == [2, 3, 1]

    parts = split_edges(source, target, length, *cuts, whole=True)
    assert parts["edge"].tolist() == [0, 0, 1, 2, 2, 2]
    assert parts.loc[2, ["start", "end", "source", "target"]].tolist() == [0, 20, 2, 3]


def test_split_edges_without_cut():
    none = np.array([], dtype=int)
    ends = np.array([1]), np.array([2]), np.array([10.0])
    assert split_edges(*ends, none, none, none).empty
    assert len(split_edges(*ends, none, none, none, whole=True)) == 1


def test_split_arcs(streets):
    arcs = Arcs(streets, SCHEMA)
    cut = np.array([1]), np.array([5.0]), np.array([10])
    rows, parts = split_arcs(streets, SCHEMA, arcs, *cut)
    assert rows.index.tolist() == [200, 200]
    assert rows["source"].tolist() == [7, 10]
    assert rows["target"].tolist() == [10, 9]
    assert rows["source"].dtype == streets["source"].dtype
    assert rows.length.tolist() == [5, 15]
    assert parts["edge"].tolist() == [1, 1]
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
