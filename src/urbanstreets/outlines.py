"""End of the ground in the polygons of a land cover, without images."""

from collections.abc import Sequence
from threading import Lock

import geopandas as gpd
import numpy as np
import shapely

# rays cast at once, to bound the memory
RAYS = 50_000
# distances that only differ by the errors of the computation, in metres
SAME = 1e-6
# segments of a ring indexed together
TOGETHER = 8


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


class _Holders:
    """Polygons, to know which points they hold"""

    def __init__(self, polygons: np.ndarray) -> None:
        self.polygons = polygons
        self.tree = shapely.STRtree(polygons)
        # prepared polygons read by several threads at once crash GEOS
        self.lock = Lock()
        shapely.prepare(polygons)

    def hold(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is in a polygon or on its outline"""
        point, polygon = self.tree.query(shapely.points(xy))
        with self.lock:
            held = shapely.intersects_xy(self.polygons[polygon], xy[point])
        return np.bincount(point[held], minlength=len(xy)) > 0


class Outlines:
    """Polygons of a land cover, prepared once: the segments around the ground, and
    where there are data.

    A ray that crosses a segment enters the ground or leaves it, according to the
    direction of the segment. The common side of two polygons of the ground is crossed
    both ways: they need not be merged.

    Parameters
    ----------
    cover : geopandas.GeoDataFrame
        Valid polygons that do not overlap, of all the classes, with their class in the
        first column. There are no data out of them.
    classes : sequence of int
        Classes of the ground.
    """

    def __init__(self, cover: gpd.GeoDataFrame, classes: Sequence[int]) -> None:
        names = cover.columns.drop(cover.geometry.name)
        if not len(names):
            raise ValueError("the polygons have no column with their class")
        if cover.crs is None:
            raise ValueError("the polygons have no CRS")
        self.crs = cover.crs
        shapes = cover.geometry.to_numpy()
        used = ~(shapely.is_missing(shapes) | shapely.is_empty(shapes))
        ground = cover[names[0]].isin(classes).fillna(False).to_numpy(bool)
        self.ground = _Holders(self._polygons(shapes[used & ground]))
        self.others = _Holders(self._polygons(shapes[used & ~ground]))

        # the ground is on the left of the segments
        rings = shapely.get_rings(shapely.orient_polygons(self.ground.polygons))
        xy, ring = shapely.get_coordinates(rings, return_index=True)
        same = np.flatnonzero(ring[1:] == ring[:-1])
        self.start, self.stop = xy[same], xy[same + 1]
        # segments that follow each other on a ring are indexed together, by the
        # diagonal of their box: it takes less memory
        ring = ring[same]
        rank = np.arange(len(ring))
        rank -= np.flatnonzero(np.diff(ring, prepend=-1))[ring] if len(ring) else 0
        self.first = np.flatnonzero(rank % TOGETHER == 0)
        self.size = np.diff(self.first, append=len(ring))
        diagonal = np.empty((len(self.first), 2, 2))
        if len(ring):
            low, high = np.minimum, np.maximum
            diagonal[:, 0] = low.reduceat(low(self.start, self.stop), self.first)
            diagonal[:, 1] = high.reduceat(high(self.start, self.stop), self.first)
        self.boxes = shapely.STRtree(shapely.linestrings(diagonal))

    @staticmethod
    def _polygons(shapes: np.ndarray) -> np.ndarray:
        # not checked: it takes longer than all the rest on polygons of a million points
        parts = shapely.get_parts(shapely.get_parts(shapes))
        return parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON]

    def __len__(self) -> int:
        """Number of polygons"""
        return len(self.ground.polygons) + len(self.others.polygons)

    def __repr__(self) -> str:
        return (
            f"<Outlines: {len(self)} polygons, {len(self.start)} segments around the "
            f"ground, crs={self.crs.to_string()}>"
        )

    def end(
        self,
        origin: np.ndarray,
        normal: np.ndarray,
        low: np.ndarray,
        far: np.ndarray,
        land: np.ndarray,
        edge: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the end of the ground on each ray, and whether there are data
        there.

        The end is the start of the first part of the ray longer than edge without
        ground, beyond low and before far, infinite without any. There is no ground
        beyond land.
        """
        end = np.full(len(origin), np.inf)
        for first in range(0, len(origin), RAYS):
            part = slice(first, first + RAYS)
            rays = (origin[part], normal[part], low[part], far[part], land[part])
            end[part] = self._search(*rays, edge)
        whole = np.ones(len(origin), bool)
        seen = np.flatnonzero(np.isfinite(end) & (end < land))
        # the ends are followed by edge metres without ground
        points = origin[seen] + (end[seen] + edge / 2)[:, None] * normal[seen]
        whole[seen] = self.others.hold(points)
        return end, whole

    def _search(self, origin, normal, low, far, land, edge) -> np.ndarray:
        """Ends of some rays, see end"""
        size, length = len(origin), far + edge
        ray, distance, step = self._crossings(origin, normal, length)
        order = np.lexsort((distance, ray))
        ray, distance, step = ray[order], distance[order], step[order]
        if len(ray):
            # crossings at the same place: nothing changes on a side common to two
            # polygons, or on a corner that the ray only touches
            apart = (np.diff(ray) != 0) | (np.diff(distance) > SAME)
            new = np.flatnonzero(np.append(True, apart))
            step = np.add.reduceat(step, new)
            change = step != 0
            ray, distance, step = ray[new][change], distance[new][change], step[change]

        # a ray starts in the ground when it leaves it first; without any crossing, the
        # polygons tell it, which is much slower
        first = np.flatnonzero(np.diff(ray, prepend=-1))
        level = np.zeros(size, dtype=int)
        level[ray[first]] = step[first] < 0
        alone = np.setdiff1d(np.arange(size), ray[first], assume_unique=True)
        level[alone] = self.ground.hold(origin[alone])

        # events along the rays: their origin, the crossings, and the land, beyond which
        # nothing is ground
        every = np.arange(size)
        ray = np.concatenate([every, ray, every])
        distance = np.concatenate([np.zeros(size), distance, land])
        step = np.concatenate([level, step, np.full(size, -(1 << 40))])
        order = np.lexsort((distance, ray))
        ray, distance, step = ray[order], distance[order], step[order]
        new = np.diff(ray, prepend=-1) != 0
        first = np.flatnonzero(new)
        count = np.cumsum(step)
        count -= (count[first] - step[first])[ray]
        # the parts without ground on both sides of the start of the land are one
        bare = count <= 0
        change = np.flatnonzero(new | (np.diff(bare, prepend=False) != 0))
        ray, distance, bare = ray[change], distance[change], bare[change]
        begin = np.maximum(distance, low[ray])
        until = np.append(distance[1:], np.inf)
        until[np.diff(ray, append=size) != 0] = np.inf
        until = np.minimum(until, length[ray])
        gap = np.flatnonzero(bare & (until - begin >= edge - SAME))
        res = np.full(size, np.inf)
        row, one = np.unique(ray[gap], return_index=True)
        res[row] = begin[gap[one]]
        return res

    def _crossings(self, origin, normal, length):
        """Ray, distance and direction of each crossing with a segment: 1 to enter a
        polygon of the ground, - 1 to leave it"""
        ends = origin + length[:, None] * normal
        lines = shapely.linestrings(np.stack([origin, ends], axis=1))
        ray, box = self.boxes.query(lines)
        size = self.size[box]
        ray = np.repeat(ray, size)
        segment = np.arange(len(ray)) - np.repeat(np.cumsum(size) - size, size)
        segment += np.repeat(self.first[box], size)
        start, way = self.start[segment] - origin[ray], normal[ray]
        stop = self.stop[segment] - origin[ray]
        # a common end of two segments is on the same side for both of them: a ray
        # through a corner crosses one of them, or both or none when it only touches
        before, after = _cross(way, start) < 0, _cross(way, stop) < 0
        met = np.flatnonzero(before != after)
        ray, start, way = ray[met], start[met], way[met]
        edge = stop[met] - start
        distance = _cross(start, edge) / _cross(way, edge)
        # a ray may start on the common side of two polygons: both crossings are needed
        kept = (distance >= -SAME) & (distance <= length[ray])
        step = np.where(before[met], -1, 1)
        return ray[kept], np.maximum(distance[kept], 0.0), step[kept]
