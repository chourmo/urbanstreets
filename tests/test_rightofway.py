import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from test_pipeline import SCHEMA
from test_streets import make_data

from urbanstreets.facadeline import _corners
from urbanstreets.rightofway import _closed, _polygonal, _without_holes, side_widths
from urbanstreets.streets import Streets


def measured_streets(data) -> Streets:
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    obstacles = gpd.GeoDataFrame(
        geometry=[box(-1, 5, 101, 8), box(39, 3, 61, 4)], crs=2154
    )
    streets = Streets(data)
    streets.add_facades(obstacles)
    return streets


def test_right_of_way_from_carriageway_to_facades():
    streets = measured_streets(make_data())

    res = streets.right_of_way(overlap=True)

    first = res[res["arc"] == streets.data.index[0]].set_index("emprise").geometry.area
    # 3 m carriageway; facades at 5 m and 3 m on the left, open on the right
    assert round(first["mini"]) == 300
    assert round(first["maxi"]) == 100 * 5 - 25 * 2 + 100 * 1.5
    flat = streets.right_of_way(overlap=False)
    total = flat[flat["emprise"] == "maxi"].geometry.area.sum()
    union = res[res["emprise"] == "maxi"].union_all().area
    assert abs(total - union) < 1

    # a square only keeps what the streets do not cover
    square = gpd.GeoDataFrame(
        {"toponyme": ["Place A"]}, geometry=[box(0, -20, 20, 0)], crs=2154
    )
    res = streets.right_of_way(places=square, overlap=False)
    place = res[res["emprise"] == "place"]
    assert place["nom_voie"].tolist() == ["Place A"]
    assert round(place.geometry.area.sum()) == 20 * 20 - 20 * 1.5


def test_side_widths_of_a_dual_carriageway():
    data = make_data()
    dual = [{"decalage": 4.0}] + [None] * 5
    data["double_chaussee"] = pd.arrays.ArrowExtensionArray(
        pa.array(dual, type=pa.struct([("decalage", pa.float64())]))
    )
    data[SCHEMA.dir_vl] = pd.array(
        [True, True, False, None, None, None], dtype="bool[pyarrow]"
    )
    streets = measured_streets(data)

    parts = side_widths(streets)

    first = parts[parts["arc"] == 0]
    assert set(first["side"]) == {-1}
    assert first["mini"].max() == 5.5


def test_a_loop_is_not_filled():
    data = make_data()
    ring = LineString(Point(0, 500).buffer(50).exterior.coords)
    data.loc[data.index[0], "geometry"] = ring
    data["largeur_de_chaussee"] = 6.0
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    streets = Streets(data)
    # a facade inside the ring on a part of it, so that widths vary
    streets.add_facades(gpd.GeoDataFrame(geometry=[box(-5, 540, 5, 545)], crs=2154))

    res = streets.right_of_way()

    loop = res[res["arc"] == data.index[0]].set_index("emprise").geometry
    for kind in ("mini", "maxi"):
        assert not loop[kind].contains(Point(0, 500))
    assert abs(loop["mini"].area - ring.length * 6) < 0.05 * ring.length * 6


def test_slits_and_tiny_holes_are_removed():
    shell = box(0, 0, 100, 10)
    slit = box(10, 5, 90, 5.02)
    tiny, large = box(2, 2, 2.5, 2.5), box(92, 2, 96, 6)
    polygon = shell.difference(slit).difference(tiny).difference(large)
    speck = box(200, 0, 200.5, 0.5)
    geometries = np.array([MultiPolygon([polygon, speck])], dtype=object)

    res = _polygonal(_closed(geometries))[0]

    assert len(res.geoms) == 1 and len(res.geoms[0].interiors) == 1
    assert abs(res.area - (1000 - 16)) < 0.1


def test_without_holes_fills_each_part():
    holed = box(0, 0, 10, 10).difference(box(2, 2, 4, 4))
    geometries = np.array([MultiPolygon([holed, box(20, 0, 30, 10)])], dtype=object)

    res = _without_holes(geometries)[0]

    assert res.area == 200


def facade_street(obstacles: list, length: float = 100, **options):
    """Maximum polygon of a street along x, up to the facades"""
    data = make_data()
    data.loc[data.index[0], "geometry"] = LineString([(0, 1000), (length, 1000)])
    data["largeur_de_chaussee"] = 6.0
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    streets = Streets(data)
    shapes = gpd.GeoDataFrame(geometry=obstacles, crs=2154)
    streets.add_facades(shapes)
    res = streets.right_of_way(obstacles=shapes, **options)
    res = res[(res["arc"] == data.index[0]) & (res["emprise"] == "maxi")]
    return res.geometry.iloc[0]


def test_facade_line_follows_the_facades():
    # an oblique facade, from 10 m to 20 m of the axis
    wall = Polygon([(-5, 1009.5), (105, 1020.5), (105, 1025), (-5, 1025)])

    shape = facade_street([wall])

    assert abs(shape.area - (100 * 15 + 100 * 3)) < 5
    assert shape.intersection(wall).area < 1


def test_facade_line_closes_short_recesses_only():
    walls = [box(-5, 1010, 40, 1015), box(46, 1010, 105, 1015)]
    behind = box(-5, 1020, 105, 1025)

    closed = facade_street([*walls, behind])
    kept = facade_street([*walls, behind], gap=4)

    assert abs(closed.area - (1000 + 300)) < 5
    assert kept.area > closed.area + 40


def test_facade_line_ignores_a_lone_shed():
    shape = facade_street([box(48, 1010, 53, 1014)])

    assert abs(shape.area - 600) < 1


def test_facade_line_between_overlaps_and_crs():
    data = make_data()
    streets = measured_streets(data)
    obstacles = gpd.GeoDataFrame(
        geometry=[box(-1, 5, 101, 8), box(39, 3, 61, 4)], crs=2154
    )

    flat = streets.right_of_way(overlap=False, obstacles=obstacles)
    maxi = flat[flat["emprise"] == "maxi"]

    assert maxi.is_valid.all()
    assert abs(maxi.area.sum() - maxi.union_all().area) < 1
    assert maxi.intersection(obstacles.union_all()).area.sum() < 1
    with pytest.raises(ValueError, match="CRS"):
        streets.right_of_way(obstacles=obstacles.to_crs(4326))


def test_corners_join_the_facades_of_two_streets():
    # streets to the east and the north of a junction, facades at 10 m
    ends = pd.DataFrame(
        {
            "arc": [0, 1],
            "end": [0, 2],
            "node": [5, 5],
            "angle": [0.0, np.pi / 2],
            "left": [True, False],
            "x": 0.0,
            "y": 0.0,
            "fx": [20.0, 10.0],
            "fy": [10.0, 20.0],
            "wall": True,
        }
    )

    arcs, shapes = _corners(ends, 30)

    assert arcs.tolist() == [0]
    assert shapes[0].equals(Polygon([(0, 0), (20, 10), (10, 20)]))
    assert len(_corners(ends, 10)[0]) == 0
