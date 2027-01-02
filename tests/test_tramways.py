from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pytest
from shapely.geometry import LineString, box

from urbanstreets.rightofway import _with_trams
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.tramways import TramwayOptions, tram_lanes

SCHEMA = BDTopoRouteSchema()


def lanes(rows, level_rules=None, options=None):
    """Left and right trams of the first row, {voies, decalage} and rules; rows are
    (kind, points, tracks, level), or with a name after them. level_rules are the linear
    rules of the level of the last row"""
    rows = [(*x, None) if len(x) == 4 else x for x in rows]
    kind, points, tracks, level, name = zip(*rows, strict=True)
    tram = [k == "Tramway" for k in kind]
    data = gpd.GeoDataFrame(
        {
            "nature": [
                "Ferroviaire" if t else k for t, k in zip(tram, kind, strict=True)
            ],
            "nature_detaillee": ["Tramway" if t else None for t in tram],
            "nom_voie": pd.array(name, "string[pyarrow]"),
            "nombre_de_voies": pd.array(tracks, "int16[pyarrow]"),
            "position_par_rapport_au_sol": pd.array(level, "int8[pyarrow]"),
        },
        geometry=[LineString(x) for x in points],
        crs=2154,
        index=range(10, 10 + len(rows)),
    )
    if level_rules:
        rule = pa.struct([("valeur", pa.int8()), ("entre", pa.list_(pa.float64()))])
        linear = pa.array(
            [None] * (len(rows) - 1) + [{SCHEMA.position_sol: level_rules}],
            pa.struct([(SCHEMA.position_sol, pa.list_(rule))]),
        )
        data[SCHEMA.lineaire] = pd.Series(
            pd.arrays.ArrowExtensionArray(linear), index=data.index
        )
    values, rules = tram_lanes(data, SCHEMA, options)
    return [
        (None if pd.isna(values[x].iloc[0]) else values[x].iloc[0], rules[x].get(10))
        for x in SCHEMA.tramway
    ]


def road(points=((0, 0), (200, 0)), level=None):
    return ("Route", points, 2, level)


def tram(points, tracks=2, level=None):
    return ("Tramway", points, tracks, level)


@pytest.mark.parametrize("reverse", [False, True])
def test_side_follows_the_street(reverse):
    points = [(0, 6), (200, 6)]
    left, right = lanes([road(), tram(points[::-1] if reverse else points)])
    assert left == ({"voies": 2, "decalage": 6.0}, None)
    assert right == (None, None)
    left, right = lanes([road([(200, 0), (0, 0)]), tram(points)])
    assert left == (None, None)
    assert right[0] == {"voies": 2, "decalage": 6.0}


def test_tram_along_a_part_of_the_street():
    left, _ = lanes([road(), tram([(0, 6), (100, 6), (130, 60)])])
    assert left[0] == {"voies": 2, "decalage": 6.0}
    (rule,) = left[1]
    assert rule["entre"][0] == 0
    assert rule["entre"][1] == pytest.approx(0.5, abs=0.04)


def test_two_single_tracks():
    # on both sides, then on the same one
    left, right = lanes(
        [road(), tram([(0, 7), (200, 7)], 1), tram([(0, -5), (200, -5)], 1)]
    )
    assert left[0] == {"voies": 1, "decalage": 7.0}
    assert right[0] == {"voies": 1, "decalage": 5.0}
    left, right = lanes(
        [road(), tram([(0, 7), (200, 7)], 1), tram([(0, 4), (200, 4)], 1)]
    )
    assert left == ({"voies": 2, "decalage": 5.5}, None)
    assert right == (None, None)


def test_tram_that_crosses_the_axis():
    left, right = lanes([road(), tram([(0, 8), (80, 8), (120, -8), (200, -8)])])
    assert left[0]["decalage"] == pytest.approx(8, abs=0.5)
    assert right[0]["decalage"] == pytest.approx(8, abs=0.5)
    assert left[1][0]["entre"][0] == 0
    assert right[1][-1]["entre"][1] == 1


@pytest.mark.parametrize(
    "other",
    [
        tram([(0, 25), (200, 25)]),
        tram([(0, 6), (200, 6)], level=-1),
        tram([(100, -100), (100, 100)]),
        # too short along the street
        tram([(95, 30), (100, 6), (110, 6), (115, 30)]),
    ],
    ids=["far", "tunnel", "across", "short"],
)
def test_trams_that_are_not_along_the_street(other):
    assert lanes([road(), other]) == [(None, None), (None, None)]


def test_tram_goes_to_the_nearest_street():
    found = lanes([road(), road([(0, 15), (200, 15)]), tram([(0, 12), (200, 12)])])
    assert found == [(None, None), (None, None)]


def test_both_ways_of_a_dual_carriageway():
    # the two arcs share their geometry
    rows = [road(), road([(200, 0), (0, 0)]), tram([(0, 6), (200, 6)])]
    assert lanes(rows)[0][0] == {"voies": 2, "decalage": 6.0}
    assert lanes(rows[1::-1] + rows[2:])[1][0] == {"voies": 2, "decalage": 6.0}


def test_no_tram():
    assert lanes([road()]) == [(None, None), (None, None)]


def test_tram_that_leaves_a_tunnel():
    # the level of the longest part is the one of the tunnel
    rules = [{"valeur": -1, "entre": [0.0, 0.6]}]
    left, _ = lanes([road(), tram([(0, 6), (200, 6)], level=-1)], rules)
    assert left[0] == {"voies": 2, "decalage": 6.0}
    (rule,) = left[1]
    assert rule["entre"] == pytest.approx([0.6, 1], abs=0.04)


def test_pedestrian_street():
    # a named footway is a street, but after the roads
    foot = ("Sentier", ((0, 0), (200, 0)), None, None)
    named = (*foot, "Rue de Rome")
    line = tram([(0, 6), (200, 6)])
    assert lanes([named, line])[0][0] == {"voies": 2, "decalage": 6.0}
    assert lanes([foot, line])[0][0] is None
    assert lanes([named, road([(0, 16), (200, 16)]), line])[0][0] is None


def drawn_with_tram(points, emprise, tracks=2, level=None, **options):
    """Areas of two polygons, 40 m apart, with the tram between them"""
    data = gpd.GeoDataFrame(
        {
            "nature_detaillee": ["Tramway"],
            "nombre_de_voies": pd.array([tracks], "int16[pyarrow]"),
            "position_par_rapport_au_sol": pd.array([level], "int8[pyarrow]"),
        },
        geometry=[LineString(points)],
        crs=2154,
    )
    shapes = [box(-50, -10, 0, 10), box(40, -10, 90, 10)]
    drawn = gpd.GeoDataFrame({"emprise": emprise}, geometry=shapes, crs=2154)
    options = {"width": 3.0, "longest": 150.0} | options
    return _with_trams(SimpleNamespace(data=data), drawn, **options)


ACROSS = [(-20, 0), (60, 0)]


def test_tram_between_two_junctions():
    res = drawn_with_tram(ACROSS, ["reelle", "carrefour"])
    # the band of 6 m joins the junction, the street does not change
    assert res["emprise"].tolist() == ["reelle", "carrefour"]
    assert res.area.round().tolist() == [1000, 1240]
    assert drawn_with_tram(ACROSS, ["reelle", "place"], 1).area[1].round() == 1120


def test_tram_between_two_streets_has_its_own_junction():
    res = drawn_with_tram(ACROSS, ["reelle", "reelle"])
    assert res["emprise"].tolist() == ["reelle", "reelle", "carrefour"]
    assert res.area.round().tolist() == [1000, 1000, 240]
    assert drawn_with_tram(ACROSS, ["reelle"] * 2, width=4.0).area[2].round() == 320


@pytest.mark.parametrize(
    "points, options",
    [
        # a dead end, as in a depot
        ([(-20, 0), (30, 0)], {}),
        (ACROSS, {"level": -1}),
        (ACROSS, {"longest": 30.0}),
        (ACROSS, {"longest": 0.0}),
    ],
    ids=["dead end", "tunnel", "long", "none"],
)
def test_trams_without_a_band(points, options):
    res = drawn_with_tram(points, ["reelle", "carrefour"], **options)
    assert res.area.tolist() == [1000, 1000]


def test_thresholds_of_the_trams():
    rows = [road(), tram([(0, 12), (200, 12)])]
    assert lanes(rows)[0][0] == {"voies": 2, "decalage": 12.0}
    assert lanes(rows, options=TramwayOptions(max_distance=10))[0][0] is None
