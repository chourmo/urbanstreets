"""Right-of-way kept in the columns of the streets"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import Point, box
from test_ground import CENTRE, PAVED, Cover, Disc, measured, roundabout_streets
from test_streets import make_data

from urbanstreets import BDTopoRouteSchema, Ground, Streets, split_linear
from urbanstreets.steps import right_angles, step_limits
from urbanstreets.widths import stored_widths

# the streets of the tests have no address
SPLIT = BDTopoRouteSchema(adresse=())
LINE = [((0, 1000), (100, 1000))]


def steps(limit, mini=2.0):
    limit = np.asarray(limit, dtype=float)
    size = len(limit)
    zeros, ones = np.zeros(size, dtype=int), np.ones(size)
    res = step_limits(limit, zeros, np.arange(size), ones, np.full(size, mini))
    change = np.flatnonzero(np.diff(res)) + 1
    return res[np.r_[0, change]].tolist(), change.tolist()


def runs(*parts):
    return np.concatenate([np.full(count, value) for count, value in parts])


def polygons(streets, rows=1):
    res = streets.right_of_way()
    return res[res["arc"].isin(streets.data.index[:rows])].set_index("arc")


def test_steps_of_a_side():
    assert steps(runs((30, 5.0), (30, 9.0))) == ([5, 9], [30])
    # noise
    noise = np.random.default_rng(0).normal(0, 0.3, 60)
    assert steps(6.6 + noise)[0] == [6.5]
    # a lone ray, a small redent and a short notch are not steps
    assert steps(runs((30, 5.0), (1, 25.0), (30, 5.0)))[0] == [5]
    assert steps(runs((40, 5.0), (40, 5.6)))[0] == [5]
    assert steps(runs((30, 9.0), (5, 5.0), (30, 9.0)))[0] == [9]
    # but a long one is
    assert steps(runs((30, 9.0), (15, 5.0), (30, 9.0)))[0] == [9, 5, 9]
    # close to the minimum, never zero
    assert steps(runs((30, 2.8)), mini=2.75)[0] == [2.75]
    assert steps(runs((30, 0.0)))[0] == [0.5]
    assert not len(steps_of_nothing())


def steps_of_nothing():
    empty = np.array([])
    return step_limits(empty, empty.astype(int), empty, empty, empty)


def test_each_side_has_its_steps():
    limit = np.r_[runs((20, 5.0), (20, 9.0)), runs((10, 7.0))]
    group = np.repeat([3, 4], [40, 10])
    position = np.r_[np.arange(40), np.arange(10)]
    res = step_limits(limit, group, position, np.ones(50), np.full(50, 2.0))
    assert res.tolist() == limit.tolist()


def test_redents_are_at_right_angles():
    axis = np.c_[np.arange(4.0), np.zeros(4)]
    normal = np.tile([0.0, 1.0], (4, 1))
    limit = np.array([5.0, 5.0, 8.0, 8.0])

    points, facade, group = right_angles(axis, limit, normal, np.zeros(4, dtype=int))

    assert facade.tolist() == [[0, 5], [1, 5], [2, 5], [2, 8], [3, 8]]
    assert points[:, 0].tolist() == [0, 1, 2, 2, 3]
    assert len(group) == 5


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
    # the columns of add_facades are kept, they were there
    assert rules[0]["entre"][1] == rules[1]["entre"][0] and "facade_gauche" in data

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


def test_facades_measured_are_not_kept():
    streets, obstacles = measured(LINE, [box(-5, 1010, 105, 1015)])
    alone = Streets(streets.data.drop(columns=["recul_debut", "lineaire"]).pipe(attrs))
    alone.data = alone.data.drop(
        columns=[x for x in alone.data if x.startswith(("facade_", "recul_"))]
    )
    streets.add_right_of_way(obstacles)

    alone.add_right_of_way(obstacles)

    assert "facade_gauche" not in alone.data and "recul_debut" not in alone.data
    assert alone.data["lineaire"].struct.dtypes.index.tolist() == [
        "emprise_gauche",
        "emprise_droite",
    ]
    assert alone.data["emprise_gauche"].equals(streets.data["emprise_gauche"])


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
