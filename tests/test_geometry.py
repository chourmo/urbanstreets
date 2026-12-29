"""Operations on polygons shared between threads."""

import numpy as np
import pytest
import shapely

from urbanstreets import geometry

RANDOM = np.random.default_rng(0)
POINTS = shapely.points(RANDOM.uniform(0, 100, (1000, 2)))
SIZE = RANDOM.uniform(1, 5, 1000)


@pytest.fixture(autouse=True)
def threads(monkeypatch):
    monkeypatch.setattr(geometry, "THREADS", 4)


def test_in_threads():
    # arrays are shared, scalars are not
    found = geometry.in_threads(shapely.buffer, POINTS, SIZE, quad_segs=4)
    assert (found == shapely.buffer(POINTS, SIZE, quad_segs=4)).all()
    found = geometry.in_threads(shapely.simplify, found, 0.5)
    assert len(found) == 1000
    assert len(geometry.in_threads(shapely.buffer, POINTS[:0], 1.0)) == 0


def test_union_in_threads():
    circles = shapely.buffer(POINTS, SIZE)
    # a large group, groups in any order and one without geometry
    group = np.where(np.arange(1000) < 400, 7, RANDOM.integers(0, 50, 1000))
    group[group == 3] = 4
    found = geometry.union(circles, group, 51, threads=4)
    alone = geometry.union(circles, group, 51, threads=1)
    assert found[3] is None and found[50] is None
    filled = ~shapely.is_missing(alone)
    assert (shapely.is_missing(found) == ~filled).all()
    assert (shapely.to_wkb(found[filled]) == shapely.to_wkb(alone[filled])).all()
