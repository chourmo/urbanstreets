"""Right-of-way bounded by the images of the land cover"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, box
from test_pipeline import SCHEMA
from test_streets import make_data

from urbanstreets import Ground, Streets

PAVED, GRASS = 3, 8


class Cover:
    """An image: paved between two distances from y = 1000, grass elsewhere"""

    def __init__(self, below, above, xmin=-1000, xmax=1000, value=PAVED):
        self.below, self.above, self.value = below, above, value
        self.xmin, self.xmax = xmin, xmax
        self.read = 0

    def sample(self, points):
        assert points.crs == 2154
        x, y = points.x.to_numpy(), points.y.to_numpy() - 1000
        # the points of the street, the others are 1000 m away
        self.read += (np.abs(y) < 50).sum()
        paved = (y > -self.below) & (y < self.above)
        res = pd.Series(np.where(paved, self.value, GRASS), dtype="uint8[pyarrow]")
        return pd.DataFrame({"class": res.mask((x < self.xmin) | (x > self.xmax))})


def street(obstacles, ground, lines=None, **options):
    """Right-of-way of a street of 100 m along y = 1000, 6 m wide, or of several"""
    data = make_data()
    lines = lines or [((0, 1000), (100, 1000))]
    for i, line in enumerate(lines):
        data.loc[data.index[i], "geometry"] = LineString(line)
        data.loc[data.index[i], [SCHEMA.source, SCHEMA.target]] = [
            1000 + int(x) for x, _ in line
        ]
    data["largeur_de_chaussee"] = 6.0
    data[SCHEMA.urbain] = True
    streets = Streets(data)
    walls = gpd.GeoDataFrame(geometry=obstacles, crs=2154)
    streets.add_facades(walls)
    res = streets.right_of_way(obstacles=walls, ground=ground, **options)
    mine = data.index[: len(lines)]
    return res[res["arc"].isin(mine) & (res["emprise"] != "mini")].set_index("arc")


def test_an_open_side_stops_at_the_end_of_the_ground():
    # regular facades 10 m on the left, though the ground is said to stop at 7 m
    res = street([box(-5, 1010, 105, 1015)], Ground(Cover(5, 7), [PAVED]))

    [row] = res.to_dict("records")
    assert row["emprise"] == "reelle"
    assert row["geometry"].area == pytest.approx(100 * (10 + 5), abs=25)
    assert (row["part_image_gauche"], row["part_image_droite"]) == (0, 1)
    assert (row["part_defaut_gauche"], row["part_defaut_droite"]) == (0, 0)


def test_houses_set_back_behind_gardens():
    houses = [box(-5, 1015, 105, 1020)]

    res = street(houses, Ground(Cover(5, 5), [PAVED])).iloc[0]
    kept = street(houses, Ground(Cover(5, 5), [PAVED], setback=12)).iloc[0]

    assert res.geometry.area == pytest.approx(100 * (5 + 5), abs=25)
    assert kept.geometry.area == pytest.approx(100 * (15 + 5), abs=25)
    assert (res["part_image_gauche"], kept["part_image_gauche"]) == (1, 0)


def test_irregular_facades_are_an_upper_limit():
    # a few buildings, the ground goes on behind them
    walls = [box(20, 1006, 35, 1010), box(70, 1012, 80, 1016)]

    res = street(walls, Ground(Cover(5, 9), [PAVED]), opening=0).iloc[0]

    assert res["part_image_gauche"] == 1
    assert res.geometry.intersection(walls[0]).area == pytest.approx(0, abs=1e-6)
    assert res.geometry.covers(box(45, 1001, 60, 1008.5))
    assert not res.geometry.intersects(box(45, 1009.5, 60, 1012))


def test_a_long_street_is_regular_by_parts():
    # facades on the first half of the left side only
    walls = [box(-5, 1010, 100, 1015)]
    lines = [((0, 1000), (200, 1000))]
    cover = Cover(5, 5)

    parts = street(walls, Ground(cover, [PAVED]), lines=lines).iloc[0]
    whole = street(walls, Ground(cover, [PAVED], stretch=500), lines=lines).iloc[0]

    assert parts["part_image_gauche"] == pytest.approx(0.5, abs=0.05)
    assert parts.geometry.covers(box(5, 1001, 80, 1009))
    assert whole["part_image_gauche"] == 1


def test_ground_narrower_than_the_street_or_without_end():
    narrow = street([box(0, 900, 1, 901)], Ground(Cover(1, 1), [PAVED])).iloc[0]
    endless = street([box(0, 900, 1, 901)], Ground(Cover(90, 90), [PAVED])).iloc[0]

    # the minimum, half of the carriageway on each side
    for row in (narrow, endless):
        assert row.geometry.area == pytest.approx(600, abs=1)
    assert narrow["part_image_gauche"] == 1
    assert endless["part_image_gauche"] == 0 and endless["part_defaut_gauche"] == 1


def test_the_next_image_is_used_where_the_first_one_has_no_data():
    first, second = Cover(5, 5, xmax=50), Cover(8, 8)
    ground = Ground([first, second], [PAVED], window=5)

    res = street([box(0, 900, 1, 901)], ground).iloc[0]

    left = res.geometry.intersection(box(0, 990, 45, 1010))
    right = res.geometry.intersection(box(55, 990, 100, 1010))
    assert left.area == pytest.approx(45 * 10, abs=15)
    assert right.area == pytest.approx(45 * 16, abs=15)
    assert second.read < first.read


def test_without_image_nothing_changes():
    walls = [box(-5, 1010, 105, 1015)]
    nowhere = Cover(5, 5, xmin=5000, xmax=6000)

    res = street(walls, Ground(nowhere, [PAVED])).iloc[0]
    plain = street(walls, None).iloc[0]

    assert plain["emprise"] == "maxi" and "part_image_gauche" not in plain
    assert res.geometry.equals(plain.geometry)
    assert (res["part_image_droite"], res["part_defaut_droite"]) == (0, 1)


def test_images_are_only_read_where_needed():
    cover = Cover(5, 5)
    walls = [box(-5, 1009, 105, 1015), box(-5, 985, 105, 991)]

    street(walls, Ground(cover, [PAVED]))

    # the facades of both sides are regular and close
    assert cover.read == 0


def test_sides_of_streets_measured_together():
    # two streets following each other, the second one drawn backwards
    lines = [((0, 1000), (60, 1000)), ((130, 1000), (60, 1000))]
    walls = [box(-5, 1010, 135, 1015)]

    res = street(walls, Ground(Cover(5, 7), [PAVED]), lines=lines)

    first, second = (res.iloc[i] for i in (0, 1))
    assert (first["troncons"], second["troncons"]) == (2, 2)
    assert (first["part_image_gauche"], first["part_image_droite"]) == (0, 1)
    assert (second["part_image_gauche"], second["part_image_droite"]) == (1, 0)
    assert first.geometry.area == pytest.approx(60 * 15, abs=20)
    assert second.geometry.area == pytest.approx(70 * 15, abs=20)


def test_ground_arguments():
    cover = Cover(5, 5)
    assert Ground(cover, [3, 7]).images == (cover,)
    assert Ground([cover, cover], np.array([3])).classes == (3,)
    for wrong in (
        {"images": []},
        {"images": ["land.tif"]},
        {"classes": []},
        {"share": 70},
        {"step": 0},
        {"setback": -1},
    ):
        with pytest.raises(ValueError):
            Ground(**({"images": cover, "classes": [3]} | wrong))
    streets = Streets(make_data())
    with pytest.raises(ValueError, match="needs the obstacles"):
        streets.right_of_way(ground=Ground(cover, [3]))
