"""End of the ground read on the outlines of polygons"""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box
from test_ground import CENTRE, GRASS, PAVED, Cover, Disc, land, roundabout, street

from urbanstreets import Ground
from urbanstreets.outlines import Outlines

GRAVEL = 5


def cover(*shapes, crs=2154):
    """Polygons with their class"""
    values, shapes = zip(*shapes, strict=True)
    return gpd.GeoDataFrame({"numero": values}, geometry=list(shapes), crs=crs)


def around(ground, value=PAVED, size=3000):
    """The ground, and grass everywhere else"""
    return cover((value, ground), (GRASS, box(-size, -size, size, size) - ground))


def ends(outlines, rays, low=0.0, far=25.0, land=np.inf, edge=1.0):
    """Ends of rays (x, y, dx, dy), and whether there are data"""
    rays = np.array(rays, float).reshape(-1, 4)
    size = len(rays)
    return outlines.end(
        *(rays[:, :2], rays[:, 2:], np.full(size, low), np.full(size, far)),
        *(np.full(size, land), edge),
    )


def test_a_street_stops_where_it_does_in_an_image():
    far = [box(0, 900, 1, 901)]
    strip = around(box(-1000, 995, 1000, 1007))
    res = street(far, Ground(strip, [PAVED])).iloc[0]
    same = street(far, Ground(Cover(5, 7), [PAVED])).iloc[0]
    assert res.geometry.bounds == pytest.approx(same.geometry.bounds, abs=0.11)
    # the outline is exact, the points of an image are not
    assert res.geometry.bounds[1::2] == pytest.approx((995, 1007))


def test_polygons_of_the_ground_that_touch_are_one():
    strips = cover(
        (PAVED, box(-50, -50, 50, 4)),
        (GRAVEL, box(-50, 4, 50, 9)),
        (GRASS, box(-50, 9, 50, 50)),
    )
    up = [(0, 0, 0, 1), (3, 4, 0, 1), (0, 6, 0, -1)]
    end, whole = ends(Outlines(strips, [PAVED, GRAVEL]), up)
    assert end.tolist() == [9, 5, np.inf]
    assert whole.all()
    assert ends(Outlines(strips, [PAVED]), up)[0].tolist() == [4, 0, 0]


def test_rays_from_the_common_side_of_two_polygons():
    # coordinates of the Lambert 93, whose rounding puts a crossing before the origin
    x, y = 894544.0, 6249000.0
    tiles = cover(
        (PAVED, box(x - 500, y - 1000, x + 500, y)),
        (PAVED, box(x - 500, y, x + 500, y + 20)),
        (GRASS, box(x - 500, y + 20, x + 500, y + 1000)),
    )
    angle = np.radians(np.arange(0.5, 360, 1))
    shift = np.linspace(-5, 5, len(angle)) + 1 / 6
    rays = np.c_[x + shift, np.full(len(angle), y), np.cos(angle), np.sin(angle)]
    end, whole = ends(Outlines(tiles, [PAVED]), rays, low=2)
    up = np.sin(angle) * 25 > 20
    assert end[up] == pytest.approx(20 / np.sin(angle[up]))
    assert np.isinf(end[~up & (np.sin(angle) * 26 < 20)]).all()
    assert whole.all()


def test_a_short_part_without_ground_is_crossed():
    ground = shapely.union_all([box(-9, -9, 9, 4), box(-9, 4.9, 9, 9)])
    outlines = Outlines(around(ground), [PAVED])
    assert ends(outlines, (0, 0, 0, 1))[0] == [9]
    assert ends(outlines, (0, 0, 0, 1), edge=0.9)[0] == [4]
    # what is before low does not matter, nor what is beyond far
    assert ends(outlines, (0, 0, 0, 1), edge=0.9, low=4.2)[0] == [9]
    assert ends(outlines, (0, 0, 0, 1), far=8)[0] == [np.inf]
    # no ground from the start
    assert ends(outlines, (0, 20, 0, 1), low=2)[0] == [2]


def test_no_ground_beyond_the_land():
    outlines = Outlines(around(box(-9, -9, 9, 6)), [PAVED])
    assert ends(outlines, (0, 0, 0, 1), land=3)[0] == [3]
    assert ends(outlines, (0, 0, 0, 1), land=6.5)[0] == [6]
    assert ends(outlines, (0, 0, 0, 1), land=8)[0] == [6]


def test_rays_through_the_corners():
    diamond = shapely.Polygon([(0, -5), (5, 0), (0, 5), (-5, 0)])
    outlines = Outlines(around(diamond), [PAVED])
    rays = [(0, 0, 0, 1), (0, 0, 1, 0), (-10, 0, 1, 0), (-10, 5, 1, 0)]
    end, _ = ends(outlines, rays, low=5.0)
    # through two corners, from inside and from outside, then only touching one
    assert end.tolist() == [5, 5, 15, 5]


def test_the_same_ends_as_the_intersections():
    """Random polygons without overlap, and rays in all directions"""
    rng = np.random.default_rng(0)
    points = shapely.multipoints(rng.uniform(0, 100, (400, 2)))
    cells = shapely.get_parts(shapely.voronoi_polygons(points))
    cells = shapely.intersection(cells, box(0, 0, 100, 100))
    values = rng.choice([PAVED, GRAVEL, GRASS], len(cells))
    outlines = Outlines(cover(*zip(values, cells, strict=True)), [PAVED, GRAVEL])
    angle = rng.uniform(0, 2 * np.pi, 500)
    start = rng.uniform(30, 70, (500, 2))
    way = np.c_[np.cos(angle), np.sin(angle)]
    end, whole = ends(outlines, np.c_[start, way], low=2, far=20)

    ground = shapely.union_all(cells[values != GRASS])
    lines = np.stack([start + 2 * way, start + 21 * way], axis=1)
    for line, first, found in zip(lines, start, end, strict=True):
        out = shapely.LineString(line) - ground
        parts = [x for x in shapely.get_parts(out) if x.length >= 1]
        near = [shapely.distance(x, Point(first)) for x in parts]
        assert found == pytest.approx(min(near, default=np.inf), abs=1e-6)
    assert whole.all()
    assert np.isfinite(end).any() and np.isinf(end).any()


def test_other_images_are_read_out_of_the_polygons():
    far = [box(0, 900, 1, 901)]
    # nothing beyond the ground north of the street
    south = cover(
        (PAVED, box(-1000, 995, 1000, 1007)), (GRASS, box(-1000, 0, 1000, 995))
    )
    res = street(far, Ground([south, Cover(5, 9)], [PAVED])).iloc[0]
    assert res.geometry.bounds[1::2] == pytest.approx((995, 1009), abs=0.11)
    alone = street(far, Ground(south, [PAVED])).iloc[0]
    assert alone.geometry.bounds[1::2] == pytest.approx((995, 1003))


def test_private_land_and_roundabouts():
    far = [box(0, 900, 1, 901)]
    strip = around(box(-1000, 995, 1000, 1007))
    park = land(box(-10, 1005, 110, 1030))
    res = street(far, Ground(strip, [PAVED], private=park)).iloc[0]
    assert res.geometry.bounds[1::2] == pytest.approx((995, 1005))
    centre = Point(CENTRE).buffer(24, 64)
    disc = roundabout(Ground(around(centre | box(0, 996, 2000, 1004)), [PAVED]))
    same = roundabout(Ground(Disc(24), [PAVED]))
    assert disc.area.tolist() == pytest.approx(same.area.tolist(), rel=0.02)


def test_shapes_and_arguments():
    multi = shapely.multipolygons([box(0, 0, 1, 1), box(5, 5, 6, 6)])
    frame = cover((PAVED, multi), (PAVED, None), (GRASS, shapely.Polygon()))
    outlines = Outlines(frame, [PAVED])
    assert len(outlines) == 2
    assert "2 polygons, 8 segments" in repr(outlines)
    ground = Ground(frame, [PAVED])
    assert isinstance(ground.images[0], Outlines)
    assert len(Ground([frame, Cover(5, 5)], [PAVED]).images) == 2
    # no ground at all
    empty = Outlines(cover((GRASS, box(0, 0, 9, 9))), [PAVED])
    end, whole = ends(empty, [(5, 5, 0, 1), (50, 50, 0, 1)], low=2)
    assert end.tolist() == [2, 2]
    assert whole.tolist() == [True, False]
    with pytest.raises(ValueError, match="column"):
        Ground(frame[["geometry"]], [PAVED])
    with pytest.raises(ValueError, match="no CRS"):
        Ground(cover((PAVED, box(0, 0, 1, 1)), crs=None), [PAVED])
    other = around(box(0, 0, 1, 1)).to_crs(4326)
    with pytest.raises(ValueError, match="same CRS"):
        street([box(0, 900, 1, 901)], Ground(other, [PAVED]))
