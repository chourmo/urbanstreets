"""Right-of-way kept in the columns of the streets"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import Point, Polygon, box
from test_ground import CENTRE, PAVED, Cover, Disc, measured, roundabout_streets
from test_streets import make_data

from urbanstreets import BDTopoRouteSchema, Ground, Streets, split_linear
from urbanstreets.segments import right_angles, straight_limits, widths_at
from urbanstreets.widths import _overlay, stored_widths

# the streets of the tests have no address
SPLIT = BDTopoRouteSchema(adresse=())
LINE = [((0, 1000), (100, 1000))]


def segments(limit, mini=2.0):
    """Widths at both ends of each segment of a side, and the rays where one starts"""
    limit = np.asarray(limit, dtype=float)
    size = len(limit)
    zeros, ones = np.zeros(size, dtype=int), np.ones(size)
    position, low = np.arange(size, dtype=float), np.full(size, mini)
    res, part = straight_limits(limit, zeros, position, ones, low)
    first = np.flatnonzero(np.diff(part, prepend=-1))
    last = np.r_[first[1:], size] - 1
    ends = zip(res[first].round(2).tolist(), res[last].round(2).tolist(), strict=True)
    return list(ends), first[1:].tolist()


def flat(*widths):
    return [(x, x) for x in widths]


def runs(*parts):
    return np.concatenate([np.full(count, value) for count, value in parts])


def polygons(streets, rows=1):
    res = streets.right_of_way()
    return res[res["arc"].isin(streets.data.index[:rows])].set_index("arc")


def test_segments_of_a_side():
    assert segments(runs((30, 5.0), (30, 9.0))) == (flat(5, 9), [30])
    noise = np.random.default_rng(0).normal(0, 0.3, 60)
    assert segments(6.6 + noise)[0] == flat(pytest.approx(6.6, abs=0.1))
    # a small redent and a short notch of little depth are not segments
    assert segments(runs((8, 5.0), (8, 5.6)))[0] == flat(5.3)
    assert len(segments(runs((30, 9.0), (4, 8.0), (30, 9.0)))[0]) == 1
    # but a deep one is
    assert segments(runs((30, 9.0), (15, 5.0), (30, 9.0)))[0] == flat(9, 5, 9)
    # close to the minimum, never zero
    assert segments(runs((30, 2.8)), mini=2.75)[0] == flat(2.75)
    assert segments(runs((30, 0.0)))[0] == flat(0.5)
    # longer than the longest segment
    assert segments(runs((500, 6.0), (300, 9.0))) == (flat(6, 9), [500])


def test_slanted_segments():
    slant = np.linspace(5, 15, 60)
    assert segments(slant) == ([(5, 15)], [])
    limits = np.r_[runs((30, 5.0)), slant, runs((30, 15.0))]
    ends, _ = segments(limits)
    assert ends == [
        (5, 5),
        (pytest.approx(5, abs=0.3), pytest.approx(15, abs=0.3)),
        (15, 15),
    ]
    # a slant along the minimum is flat
    assert segments(np.linspace(3.8, 4.2, 60), mini=4.0)[0] == flat(4)


def segments_of_nothing():
    empty = np.array([])
    return straight_limits(empty, empty.astype(int), empty, empty, empty)


def test_each_side_has_its_segments():
    limit = np.r_[runs((20, 5.0), (20, 9.0)), runs((10, 7.0))]
    group = np.repeat([3, 4], [40, 10])
    position = np.r_[np.arange(40), np.arange(10)]
    res, part = straight_limits(limit, group, position, np.ones(50), np.full(50, 2.0))
    assert res.tolist() == limit.tolist()
    assert part.tolist() == [0] * 20 + [1] * 20 + [2] * 10
    assert not len(segments_of_nothing()[0])


def test_redents_are_at_right_angles():
    axis = np.c_[np.arange(4.0), np.zeros(4)]
    normal = np.tile([0.0, 1.0], (4, 1))
    limit, zeros = np.array([5.0, 5.0, 8.0, 8.0]), np.zeros(4, dtype=int)

    points, facade, group = right_angles(
        axis, limit, normal, zeros, np.array([0, 0, 1, 1])
    )

    assert facade.tolist() == [[0, 5], [1, 5], [2, 5], [2, 8], [3, 8]]
    assert points[:, 0].tolist() == [0, 1, 2, 2, 3]
    assert len(group) == 5
    # no redent inside a slanted part
    assert len(right_angles(axis, limit, normal, zeros, zeros)[0]) == 4


def test_widths_and_polygons_from_the_columns(tmp_path):
    # 10 m on the left, then 6 m; open on the right
    walls = [box(-5, 1010, 50, 1015), box(50, 1006, 105, 1015)]
    streets, obstacles = measured(LINE, walls)

    streets.add_right_of_way(obstacles)

    data = streets.data
    row = data.iloc[0]
    assert data["emprise_gauche"].dtype == "uint16[pyarrow]"
    assert row["emprise_gauche"] in (60, 100) and row["emprise_droite"] == 30
    rules = row["lineaire"]["emprise_gauche"]
    assert [x["valeur"] for x in rules] == [100, 60]
    assert rules[0]["entre"][1] == pytest.approx(0.5, abs=0.02)
    assert row["lineaire"]["emprise_droite"] is None
    assert rules[0]["entre"][1] == rules[1]["entre"][0]

    [shape] = polygons(streets)["geometry"]
    expected = box(0, 997, 50, 1010).union(box(50, 997, 100, 1006))
    assert shape.symmetric_difference(expected).area < 6
    turns = shapely.get_num_coordinates(shapely.simplify(shape, 0.1))
    assert turns == 7

    # the same from a file
    streets.to_parquet(tmp_path / "streets.parquet")
    again = Streets.from_parquet(tmp_path / "streets.parquet")
    assert again.data["emprise_gauche"].dtype == "uint16[pyarrow]"
    before, after = streets.right_of_way(), again.right_of_way()
    assert after.area.sum() == pytest.approx(before.area.sum(), rel=1e-6)
    assert set(before["emprise"]) <= {"reelle", "carrefour", "place"}


def slanted(line):
    """A street whose left side goes from 5 to 15 m from x = 0 to x = 100"""
    wall = Polygon([(0, 1005), (100, 1015), (100, 1030), (0, 1030)])
    streets, obstacles = measured([line], [wall])
    streets.add_right_of_way(obstacles)
    return streets


def test_a_slanted_limit(tmp_path):
    streets = slanted(LINE[0])

    row = streets.data.iloc[0]
    [rule] = row["lineaire"]["emprise_gauche"]
    assert rule["bouts"] == [pytest.approx(50, abs=3), pytest.approx(150, abs=3)]
    assert rule["valeur"] == row["emprise_gauche"] == pytest.approx(100, abs=2)
    shape = polygons(streets).geometry.iloc[0]
    expected = Polygon([(0, 997), (100, 997), (100, 1015), (0, 1005)])
    assert shape.symmetric_difference(expected).area < 8
    # the outline may start in the middle of a side
    assert shapely.get_num_coordinates(shapely.simplify(shape, 0.1)) <= 6

    streets.to_parquet(tmp_path / "streets.parquet")
    again = Streets.from_parquet(tmp_path / "streets.parquet")
    parts = [stored_widths(x).parts.query("slope != 0") for x in (streets, again)]
    assert [len(x) for x in parts] == [1, 1]
    assert parts[0]["slope"].iloc[0] == pytest.approx(parts[1]["slope"].iloc[0])
    # a part of the street has the width in its middle
    pieces = split_linear(streets.data, SPLIT)
    piece = pieces[pieces["arc"] == streets.data.index[0]]
    assert piece["emprise_gauche"].tolist() == [rule["valeur"]]


def test_a_slanted_limit_of_a_street_drawn_backwards():
    [rule] = slanted(LINE[0][::-1]).data.iloc[0]["lineaire"]["emprise_droite"]
    assert rule["bouts"] == [pytest.approx(150, abs=3), pytest.approx(50, abs=3)]


def test_a_slanted_part_cut_in_two():
    parts = pd.DataFrame({"arc": [0], "side": 1, "start": 0.0, "end": 1.0})
    parts = parts.assign(value=10.0, slope=10.0, state="estimée")
    new = pd.DataFrame({"arc": [0], "side": 1, "start": 0.4, "end": 0.6, "value": 3.0})

    res = _overlay(parts, new.assign(state="corrigée"))

    assert res["value"].round(6).tolist() == [7, 3, 13]
    assert res["slope"].tolist() == [10, 0, 10]
    at = np.array([0.0, 0.5, 1.0])
    zeros, side = np.zeros(3, dtype=int), np.ones(3, dtype=int)
    value, part = widths_at(res.rename(columns={"arc": "row"}), zeros, side, at)
    assert value.round(6).tolist() == [5, 3, 15] and part.tolist() == [0, 1, 2]


@pytest.mark.parametrize("rows", [None, 0])
@pytest.mark.parametrize("blocks", [None, [box(-5, 1010, 105, 1040)]])
def test_an_area_without_a_measured_street(rows, blocks, tmp_path):
    streets, obstacles = measured(LINE, [box(-5, 1010, 105, 1015)])
    streets.data["urbain"] = False
    streets.data = streets.data.iloc[:rows]
    if blocks is not None:
        blocks = gpd.GeoDataFrame(geometry=blocks, crs=2154)

    assert not len(streets.right_of_way(obstacles=obstacles))
    streets.add_right_of_way(obstacles, blocks=blocks)
    streets.refine_right_of_way(Ground(Cover(5, 7), [PAVED]))

    assert streets.data["emprise_gauche"].isna().all()
    assert not len(streets.right_of_way()) and not len(streets.limit_lines())
    streets.to_parquet(tmp_path / "streets.parquet")
    again = Streets.from_parquet(tmp_path / "streets.parquet")
    assert not len(again.right_of_way())


def attrs(data):
    data.attrs.update(make_data().attrs)
    return data


def test_streets_measured_together_and_drawn_backwards():
    lines = [((0, 1000), (60, 1000)), ((130, 1000), (60, 1000))]
    streets, obstacles = measured(lines, [box(-5, 1010, 135, 1015)])

    streets.add_right_of_way(obstacles)

    first, second = streets.data.iloc[0], streets.data.iloc[1]
    assert (first["emprise_gauche"], first["emprise_droite"]) == (100, 30)
    assert (second["emprise_gauche"], second["emprise_droite"]) == (30, 100)
    assert polygons(streets, 2).area.round().tolist() == [60 * 13, 70 * 13]


def test_widths_stop_at_the_junctions():
    lines = [((0, 1000), (100, 1000)), ((100, 1000), (200, 1000))]
    lines.append(((100, 1000), (100, 1100)))
    streets, obstacles = measured(lines, [box(0, 900, 1, 901)])
    for i, name in enumerate(("source", "target")):
        ids = {(0, 1000): 1, (100, 1000): 2, (200, 1000): 3, (100, 1100): 4}
        column = getattr(streets, name)
        for row, line in enumerate(lines):
            streets.data.loc[streets.data.index[row], column] = ids[line[i]] + 5000

    streets.add_right_of_way(obstacles)

    [rule] = streets.data["lineaire"].iloc[0]["emprise_gauche"]
    # half of the crossing street and the margin
    assert rule["valeur"] == 30 and rule["entre"] == [0, pytest.approx(0.94)]
    res = streets.right_of_way()
    near = res[res.intersects(Point(100, 1000).buffer(1))]
    assert near["emprise"].tolist() == ["carrefour"] and len(polygons(streets, 3)) == 3
    # split at the junctions, the short parts have no width
    parts = split_linear(streets.data, SPLIT)
    parts = parts[parts["arc"] == streets.data.index[0]]
    assert parts["emprise_gauche"].isna().tolist() == [False, True]


def test_a_square_is_on_one_street(tmp_path):
    streets, obstacles = measured(LINE, [box(-5, 1040, 105, 1045)])
    places = gpd.GeoDataFrame(
        geometry=[box(-10, 985, 110, 1030), box(0, 1200, 40, 1240)], crs=2154
    )

    streets.add_right_of_way(obstacles, places)

    data = streets.data
    assert isinstance(data["emprise_place"], gpd.GeoSeries)
    assert data["emprise_place"].crs == 2154
    carriers = data[data["emprise_place"].notna()]
    assert len(carriers) == 2 and carriers["place_id"].notna().sum() == 1
    res = streets.right_of_way()
    drawn = res.geometry[res["emprise"] == "place"]
    assert sorted(drawn.area.round()) == sorted(carriers["emprise_place"].area.round())
    # nothing overlaps
    assert res.union_all().area == pytest.approx(res.area.sum(), abs=1)

    streets.to_parquet(tmp_path / "streets.parquet")
    # GDAL shows the first geometry
    names = pq.read_schema(tmp_path / "streets.parquet").names
    assert names.index("geometry") < names.index("emprise_place")
    again = Streets.from_parquet(tmp_path / "streets.parquet")
    assert again.data["emprise_place"].area.sum() == pytest.approx(drawn.area.sum())
    # once by square after a split
    assert split_linear(data, SPLIT)["emprise_place"].notna().sum() == 2


def test_widths_read_in_the_images():
    walls = [box(-5, 1010, 105, 1015)]
    ground = Ground(Cover(5, 7), [PAVED])
    streets, obstacles = measured(LINE, walls)
    whole = Streets(streets.data.pipe(attrs))

    streets.add_right_of_way(obstacles)
    area = streets.ground_area()
    streets.refine_right_of_way(ground)
    whole.add_right_of_way(obstacles, ground=ground)

    for one in (streets, whole):
        row = one.data.iloc[0]
        # the regular facades stay, the open side stops at the end of the ground
        assert row["emprise_gauche"] == 100
        assert row["emprise_droite"] == pytest.approx(50, abs=5)
        assert polygons(one).area.iloc[0] == pytest.approx(1500, abs=60)
    assert area.union_all().covers(box(5, 980, 95, 996))


def test_widths_stop_at_the_private_land():
    streets, obstacles = measured(LINE, [box(0, 900, 1, 901)])
    streets.add_right_of_way(obstacles)
    land = gpd.GeoSeries([box(-20, 1012, 120, 1060)], crs=2154)

    streets.refine_right_of_way(Ground(Cover(20, 20), [PAVED], private=land))

    row = streets.data.iloc[0]
    assert row["emprise_gauche"] == pytest.approx(120, abs=5)
    assert row["emprise_droite"] == pytest.approx(200, abs=5)


def test_width_of_a_roundabout():
    streets, obstacles = roundabout_streets()
    streets.add_right_of_way(obstacles)
    assert (
        streets.data[["emprise_gauche", "emprise_droite"]]
        .iloc[:2]
        .isna()
        .all(axis=None)
    )

    streets.refine_right_of_way(Ground(Disc(24), [PAVED]))

    # 9 m beyond the axis, on the left of a ring that turns clockwise
    ring = streets.data.iloc[:2]
    assert ring["emprise_droite"].isna().all()
    assert ring["emprise_gauche"].between(80, 95).all()
    res = streets.right_of_way()
    [shape] = res.geometry[(res["emprise"] == "carrefour") & res.covers(Point(CENTRE))]
    around = Point(CENTRE).buffer(24)
    assert shape.symmetric_difference(around).area < 0.12 * around.area


def test_a_bridge_has_its_minimum():
    streets, obstacles = measured(LINE, [box(0, 900, 1, 901)])
    streets.data["position_par_rapport_au_sol"] = pd.Series(
        [1] + [0] * (len(streets.data) - 1), index=streets.data.index
    )
    streets.add_right_of_way(obstacles)

    assert streets.data[["emprise_gauche", "emprise_droite"]].iloc[0].eq(30).all()
    assert polygons(streets).area.iloc[0] == pytest.approx(600)


def test_columns_are_needed():
    streets = Streets(make_data())
    with pytest.raises(ValueError, match="call add_right_of_way before"):
        stored_widths(streets)
    with pytest.raises(ValueError, match="call add_right_of_way before"):
        streets.refine_right_of_way(Ground(Cover(5, 5), [PAVED]))
