import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, box
from test_pipeline import SCHEMA
from test_streets import make_data

from urbanstreets.islands import find_islands
from urbanstreets.streets import Streets
from urbanstreets.utils import from_geoparquet_safe

SQUARE = [(0, 0), (30, 0), (30, 30), (0, 30), (0, 0)]


def islands(lines, names, importance, oneway=False, public=True, obstacles=()):
    """The two island columns of the lines, as lists of dicts or None"""
    n = len(lines)
    found = find_islands(
        np.array([LineString(x) for x in lines], dtype=object),
        pd.Series(names, dtype="string"),
        np.array(importance),
        np.broadcast_to(oneway, n).copy(),
        np.broadcast_to(public, n).copy(),
        np.ones(n, dtype=bool),
        np.array(list(obstacles), dtype=object),
    )
    return [[x if isinstance(x, dict) else None for x in pd.Series(c)] for c in found]


def square(**options):
    lines = [SQUARE[i : i + 2] for i in range(4)]
    options = {"names": ["A", "B", "C", "D"], "importance": [4] * 4} | options
    return islands(lines, **options)


def test_a_square_island_is_on_the_left_of_the_streets_turning_around_it():
    left, right = square()

    assert right == [None] * 4
    assert [(x["id"], x["type"]) for x in left] == [(0, "Place")] * 4
    assert all(pd.isna(x["ecart"]) for x in left)


@pytest.mark.parametrize(
    "options",
    [
        {"obstacles": [box(10, 10, 15, 15)]},
        {"names": [None, None, None, "D"]},
        {"public": False},
        # the same street all around
        {"names": ["A"] * 4},
        # two one way carriageways of the same street
        {"names": ["A", "B", "A", "D"], "oneway": True},
    ],
)
def test_an_island_that_is_not_a_square(options):
    assert square(**options) == [[None] * 4, [None] * 4]


def service_lane(**options):
    # a main street along y = 0, its lane at y = 10, and the two links
    lines = [
        [(0, 0), (100, 0)],
        [(100, 0), (100, 10)],
        [(100, 10), (0, 10)],
        [(0, 10), (0, 0)],
    ]
    options = {
        "names": ["A", "A", "A", "A"],
        "importance": [3, 5, 5, 5],
        "oneway": [False, False, True, False],
    } | options
    return islands(lines, **options)


def test_a_service_lane_is_on_the_two_parallel_sides():
    left, right = service_lane()

    assert right == [None] * 4
    assert [x and x["type"] for x in left] == ["Contre-allée", None] * 2
    assert left[0]["id"] == left[2]["id"]
    assert left[0]["ecart"] == pytest.approx(10)


@pytest.mark.parametrize(
    "options",
    [
        {"names": ["A", "B", "B", "B"]},
        {"importance": [3, 3, 3, 3]},
        {"obstacles": [box(40, 2, 60, 8)]},
    ],
)
def test_no_service_lane(options):
    assert service_lane(**options) == [[None] * 4, [None] * 4]


def square_streets() -> tuple[Streets, gpd.GeoDataFrame]:
    """Four streets around an empty square, with their facades measured, and the
    buildings around them"""
    data = make_data().iloc[:4].copy()
    lines = [LineString(SQUARE[i : i + 2]) for i in range(4)]
    data["geometry"] = gpd.GeoSeries(lines, data.index, 2154)
    data["largeur_de_chaussee"] = 4.0
    data[SCHEMA.source] = [1000 + 2 * i for i in range(4)]
    data[SCHEMA.target] = [1001 + 2 * i for i in range(4)]
    data[SCHEMA.urbain] = True
    data[SCHEMA.acces_vl] = pd.array([True] * 4, dtype="boolean")
    data["nom_voie"] = pd.array(["A", "B", "C", "D"], dtype="string")
    obstacles = gpd.GeoDataFrame(
        geometry=[
            box(-20, -20, 50, -10),
            box(-20, 40, 50, 50),
            box(40, -10, 50, 40),
        ],
        crs=2154,
    )
    streets = Streets(data)
    streets.add_facades(obstacles)
    return streets, obstacles


def test_one_street_around_an_island_is_a_square_by_its_name():
    left, _ = square(names=["Place A"] * 4)
    assert [x["type"] for x in left] == ["Place"] * 4


def test_the_streets_of_a_housing_estate_do_not_make_a_square():
    streets, obstacles = square_streets()
    streets.add_islands(obstacles)
    assert streets.data["ilot_gauche"].notna().any()

    streets.data["nom_voie"] = "RES A"
    streets.add_islands(obstacles)
    assert streets.data["ilot_gauche"].isna().all()


def test_the_columns_make_the_square_of_the_right_of_way(tmp_path):
    streets, obstacles = square_streets()
    found = streets.right_of_way(obstacles=obstacles)

    streets.add_islands(obstacles)

    values = streets.data["ilot_gauche"].struct.field("type").to_list()
    assert values == ["Place"] * 4
    res = streets.right_of_way(obstacles=obstacles)
    squares = res[res["emprise"] == "place"]
    assert len(squares) == 1
    assert squares.union_all().covers(box(1, 1, 29, 29))
    # the same without the columns, found by right_of_way
    before = found[found["emprise"] == "place"].union_all()
    assert shapely.equals(squares.union_all(), before)

    streets.to_parquet(tmp_path / "s.parquet")
    read = from_geoparquet_safe(tmp_path / "s.parquet")
    assert read["ilot_gauche"].struct.field("type").to_list() == values
