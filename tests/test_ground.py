"""Right-of-way bounded by the images of the land cover"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from test_pipeline import SCHEMA
from test_streets import make_data

from urbanstreets import Ground, Streets
from urbanstreets.geometry import without_spikes
from urbanstreets.ground import Rays, _ends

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


def measured(lines, obstacles):
    """Streets of 6 m along lines, with their facades, and the obstacles"""
    data = make_data()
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
    return streets, walls


def street(obstacles, ground, lines=None, **options):
    """Right-of-way of a street of 100 m along y = 1000, 6 m wide, or of several"""
    lines = lines or [((0, 1000), (100, 1000))]
    streets, walls = measured(lines, obstacles)
    res = streets.right_of_way(obstacles=walls, ground=ground, **options)
    mine = streets.data.index[: len(lines)]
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


def land(*shapes):
    return gpd.GeoSeries(shapes, crs=2154)


def test_private_land_ends_the_ground():
    # no facade: a car park 12 m on the left, a wall 8 m on the right
    cover, far = Cover(20, 20), [box(0, 900, 1, 901)]
    park, wall = box(-20, 1012, 120, 1060), LineString([(-20, 992), (120, 992)])

    whole = street(far, Ground(cover, [PAVED])).iloc[0]
    res = street(far, Ground(cover, [PAVED], private=land(park, wall))).iloc[0]

    assert whole.geometry.area == pytest.approx(100 * 40, abs=60)
    assert res.geometry.area == pytest.approx(100 * (12 + 8), abs=60)
    assert not res.geometry.intersects(box(10, 1012.5, 90, 1015))
    assert not res.geometry.intersects(box(10, 985, 90, 991.5))


def test_private_land_around_or_beside_the_axis():
    cover, far = Cover(20, 20), [box(0, 900, 1, 901)]
    # the street goes through an industrial area, with a school 9 m on the left
    area, school = box(-50, 900, 150, 1100), box(-20, 1009, 120, 1030)
    res = street(far, Ground(cover, [PAVED], private=land(area, school))).iloc[0]
    assert res.geometry.area == pytest.approx(100 * (9 + 20), abs=60)

    # land and wall over the carriageway: the minimum stays, and only a wall may be
    # behind the limit
    near = land(box(-20, 1002, 120, 1030), LineString([(-20, 999), (120, 999)]))
    res = street(far, Ground(cover, [PAVED], private=near)).iloc[0]
    assert res.geometry.area == pytest.approx(100 * (3 + 20), abs=60)


def test_private_land_does_not_move_the_regular_facades():
    houses = [box(-5, 1010, 105, 1015)]
    park = land(box(-20, 1006, 120, 1030))
    res = street(houses, Ground(Cover(5, 20), [PAVED], private=park)).iloc[0]

    assert res["part_image_gauche"] == 0
    assert res.geometry.covers(box(5, 1001, 95, 1009))


def test_private_land_of_a_roundabout():
    park = land(box(1068, 900, 1100, 1100))
    res = roundabout(Ground(Disc(24), [PAVED], private=park))

    [junction] = res.loc[res["emprise"] == "carrefour", "geometry"]
    assert not junction.intersects(box(1070, 990, 1074, 1010))
    assert junction.contains(Point(1030, 1000))


def test_private_land_arguments():
    cover = Cover(5, 5)
    frame = gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=[box(0, 0, 1, 1), None])
    assert Ground(cover, [3], private=frame.set_crs(2154)).land is not None
    # no land, or nothing in it
    assert Ground(cover, [3]).land is None
    assert Ground(cover, [3], private=land()).land is None
    assert Ground(cover, [3]) == Ground(cover, [3])
    with pytest.raises(TypeError, match="GeoSeries"):
        Ground(cover, [3], private=[box(0, 0, 1, 1)])
    with pytest.raises(ValueError, match="no CRS"):
        Ground(cover, [3], private=frame)
    other = gpd.GeoSeries([box(0, 0, 1, 1)], crs=3857)
    with pytest.raises(ValueError, match="same CRS"):
        street([box(0, 900, 1, 901)], Ground(cover, [PAVED], private=other))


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


def test_narrow_parts_are_removed():
    # a street of 20 m, with a corner, a spike and a narrow path
    street = shapely.union_all(
        [
            box(0, 0, 100, 20),
            Polygon([(40, 20), (41.5, 20), (41, 35)]),
            box(100, 9, 130, 10),
            box(70, 20, 74, 25),
        ]
    )
    path = LineString([(90, 9.5), (130, 9.5)]).buffer(0.5, cap_style="flat")

    streets, nowhere = np.array([street, None]), box(0, 90, 1, 91)
    [res, missing] = without_spikes(streets, np.array([path]))
    [alone, _] = without_spikes(streets, np.array([nowhere]))

    expected = shapely.union_all([box(0, 0, 100, 20), path, box(70, 20, 74, 25)])
    assert res.symmetric_difference(expected).area < 0.5
    assert alone.symmetric_difference(expected.difference(path)).area < 20.5
    assert not alone.intersects(box(105, 0, 130, 20))
    # the corners stay
    assert alone.intersects(Point(0, 0)) and missing is None


CENTRE = (1050, 1000)


class Disc(Cover):
    """An image: paved up to a distance from the centre of the roundabout and along
    the street, grass elsewhere. Without data on one side of x = xmax"""

    def __init__(self, radius, xmax=np.inf):
        self.radius, self.xmax = radius, xmax

    def sample(self, points):
        x, y = points.x.to_numpy() - CENTRE[0], points.y.to_numpy() - CENTRE[1]
        paved = (np.hypot(x, y) < self.radius) | (np.abs(y) < 4)
        res = pd.Series(np.where(paved, PAVED, GRASS), dtype="uint8[pyarrow]")
        return pd.DataFrame({"class": res.mask(x + CENTRE[0] > self.xmax)})


def roundabout_streets(obstacles=()):
    """A roundabout of 15 m of radius, in two arcs, and of a street
    of 100 m that meets it on the left"""
    turn = np.linspace(np.pi, -np.pi, 41)
    ring = np.c_[CENTRE[0] + 15 * np.cos(turn), CENTRE[1] + 15 * np.sin(turn)]
    lines = [ring[:21], ring[20:], [(935, 1000), ring[0]]]
    data = make_data()
    for i, (line, ends) in enumerate(
        zip(lines, [(50, 51), (51, 50), (52, 50)], strict=True)
    ):
        data.loc[data.index[i], "geometry"] = LineString(line)
        data.loc[data.index[i], [SCHEMA.source, SCHEMA.target]] = ends
    data["largeur_de_chaussee"] = 6.0
    data["nature_detaillee"] = pd.Series(
        ["Rond-point"] * 2 + [None] * (len(data) - 2), dtype="string[pyarrow]"
    )
    data[SCHEMA.urbain] = True
    streets = Streets(data)
    walls = gpd.GeoDataFrame(geometry=[box(0, 900, 1, 901), *obstacles], crs=2154)
    streets.add_facades(walls)
    return streets, walls


def roundabout(ground, obstacles=(), **options):
    """Right-of-way of the streets of roundabout_streets"""
    streets, walls = roundabout_streets(obstacles)
    res = streets.right_of_way(obstacles=walls, ground=ground, **options)
    return res[res.intersects(Point(CENTRE).buffer(100)) & (res["emprise"] != "mini")]


def test_a_roundabout_stops_at_the_end_of_the_ground():
    res = roundabout(Ground(Disc(24), [PAVED]))

    [junction] = res.loc[res["emprise"] == "carrefour", "geometry"]
    around = Point(CENTRE).buffer(24)
    assert junction.symmetric_difference(around).area < 0.06 * around.area
    # the street stops at the roundabout
    assert shapely.area(shapely.union_all(res.geometry)) == pytest.approx(
        res.geometry.area.sum(), abs=0.1
    )
    street = res.geometry[res["emprise"].isin(["reelle", "maxi"])].union_all()
    assert street.covers(box(945, 998, 1020, 1002))


def test_a_roundabout_stops_at_the_buildings_and_not_in_a_car_park():
    wall = box(1070, 990, 1075, 1010)
    built = roundabout(Ground(Disc(24), [PAVED]), [wall])
    # ground without end on all sides, only the carriageway is known
    endless = roundabout(Ground(Disc(90), [PAVED]))

    [junction] = built.loc[built["emprise"] == "carrefour", "geometry"]
    assert junction.intersection(wall).area == pytest.approx(0, abs=1e-6)
    assert not junction.contains(Point(1073, 1000))
    [junction] = endless.loc[endless["emprise"] == "carrefour", "geometry"]
    assert junction.area == pytest.approx(np.pi * 18**2, rel=0.1)


def test_a_roundabout_without_image_or_in_a_square_does_not_change():
    plain = roundabout(None)
    missing = roundabout(Ground(Disc(24, xmax=0), [PAVED]))

    assert shapely.equals(missing.geometry.to_numpy(), plain.geometry.to_numpy()).all()

    # buildings all around make a square of the roundabout
    ring = Point(CENTRE).buffer(35).difference(Point(CENTRE).buffer(28))
    walls = [ring.difference(box(900, 994, 1050, 1006))]
    square = roundabout(None, walls)
    same = roundabout(Ground(Disc(24), [PAVED]), walls)

    [before] = square.loc[square["emprise"] == "place", "geometry"]
    [after] = same.loc[same["emprise"] == "place", "geometry"]
    assert after.equals(before)


class Masked:
    """An image without data out of an area"""

    def __init__(self, image, area):
        self.image, self.area = image, area.union_all()

    def sample(self, points):
        res = self.image.sample(points)
        away = ~points.intersects(self.area).to_numpy()
        return pd.DataFrame({"class": res["class"].mask(away)})


class Projected:
    """An image that knows its CRS, and takes coordinates"""

    crs = pyproj.CRS(2154)

    def __init__(self, image):
        self.image, self.calls = image, 0

    def sample(self, points):
        assert list(points) == ["x", "y"]
        self.calls += 1
        points = gpd.GeoSeries.from_xy(points["x"], points["y"], crs=self.crs)
        return self.image.sample(points)


def test_coordinates_for_the_images_with_the_crs_of_the_streets():
    lines = [((0, 1000), (200, 1000))]
    image = Projected(Cover(7, 7))

    res = street([box(130, 980, 150, 990)], Ground(image, [PAVED]), lines=lines)
    same = street([box(130, 980, 150, 990)], Ground(Cover(7, 7), [PAVED]), lines=lines)

    assert image.calls and res.geometry.geom_equals(same.geometry).all()


def ground_area(lines, obstacles, **options):
    streets, walls = measured(lines, obstacles)
    return streets.ground_area(walls, **options)


def test_images_only_in_the_ground_area():
    # regular facades on the left of the first half, a house on the right
    walls = [box(-5, 1010, 100, 1015), box(130, 980, 150, 990)]
    lines = [((0, 1000), (200, 1000))]
    cover = Cover(7, 7)

    area = ground_area(lines, walls)
    whole = street(walls, Ground(cover, [PAVED]), lines=lines)
    masked = street(walls, Ground(Masked(cover, area), [PAVED]), lines=lines)

    assert isinstance(area, gpd.GeoSeries) and area.crs == 2154
    assert masked.geometry.geom_equals(whole.geometry).all()
    near = area.union_all()
    # neither beside the regular facades, nor behind the house
    assert not near.intersects(box(10, 1003, 80, 1010))
    assert not near.intersects(box(134, 980, 146, 987))
    assert near.covers(box(5, 976, 125, 999)) and near.covers(box(110, 1001, 195, 1024))


def test_ground_area_of_a_roundabout():
    wall = box(1070, 990, 1075, 1010)
    streets, walls = roundabout_streets([wall])

    area = streets.ground_area(walls)
    whole = roundabout(Ground(Disc(24), [PAVED]), [wall])
    masked = roundabout(Ground(Masked(Disc(24), area), [PAVED]), [wall])

    assert masked.geometry.geom_equals(whole.geometry).all()
    assert area.union_all().covers(
        Point(CENTRE).buffer(38)
        - Point(CENTRE).buffer(17)
        - box(1060, 950, 1100, 1050)
        - box(900, 960, 1040, 1040)
    )


def test_polygons_of_rays():
    rays = Rays(edge=1)
    assert not len(rays.polygons())
    up, x = np.array([[0.0, 1.0]]), np.r_[0, 1, 2, 50, 80, 81]
    for origin in (np.c_[x, 0 * x], np.array([[500.0, 0.0]])):
        size = len(origin)
        end = _ends(origin, up.repeat(size, 0), None, np.full(size, 9.0), rays, None)
        assert np.isnan(end).all()

    shapes = rays.polygons()

    # two sides, and two rays alone
    assert np.round(np.sort(shapely.area(shapes))).tolist() == [0, 0, 10, 20]
    assert (np.ptp(shapely.bounds(shapes)[:, [1, 3]], axis=1) == 10).all()


def test_ground_area_options():
    walls = [box(-5, 1015, 105, 1020), box(-5, 980, 105, 985)]
    lines = [((0, 1000), (100, 1000))]

    # the other streets are 1000 m away
    here = box(-100, 900, 200, 1100)

    assert not ground_area(lines, walls, setback=20).intersects(here).any()
    assert ground_area(lines, walls, setback=10).intersects(here).any()
    short = ground_area(lines, walls, reach=5, margin=0).clip(here)
    assert short.total_bounds[1] == pytest.approx(1000 - 6)
    with pytest.raises(ValueError, match="margin"):
        ground_area(lines, walls, margin=-1)
    with pytest.raises(TypeError):
        ground_area(lines, walls, classes=[3])
