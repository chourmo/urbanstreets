"""Operations on the polygons shared by the right-of-way modules, on numpy arrays:
the generic ones are those of geometryhelpers."""

import os

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import shapely

from urbanstreets.utils import ranks

# half width of the slits closed in a polygon, in metres
SLIT = 0.05
# simplification of the polygons, in metres
SIMPLIFY = 0.1
# lengths of the strips of a street that crosses itself in a bend, in points
STRIPS = (64, 16, 4)
# width under which a part of a polygon is a spike, in metres
SPIKE = 2.0
# smallest part or hole of a polygon, in m²
MIN_AREA = 1.0
# smallest part kept of a square, or of a street around it, in m²
CRUMB = 100.0
# GEOS releases the lock of Python: threads share its operations
THREADS = min(8, os.cpu_count() or 1)


def near(geometries: np.ndarray, tree: shapely.STRtree, distance: float) -> np.ndarray:
    """Mask of the geometries within distance of one of the tree"""

    def mask(part):
        res = np.zeros(len(part), dtype=bool)
        res[tree.query(part, predicate="dwithin", distance=distance)[0]] = True
        return res

    return gh.in_threads(mask, geometries, threads=THREADS)


def components(a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    """Group of each node from the pairs of joined nodes"""
    group = np.arange(size)
    while True:
        low = np.minimum(group[a], group[b])
        new = group.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if np.array_equal(new, group):
            return group
        group = new


def union(
    geometries: np.ndarray, group: np.ndarray, size: int, threads: int = THREADS
) -> np.ndarray:
    """Union of the geometries of each group, None for a group without any. threads
    is 1 when the caller already runs in threads"""
    res = np.full(size, None, dtype=object)
    joined = gh.union_by_group(gpd.GeoSeries(geometries), group, threads)
    res[joined.index.to_numpy(int)] = joined.to_numpy()
    return res


def without(
    geometries: np.ndarray, polygons: np.ndarray, threads: int = THREADS
) -> np.ndarray:
    """Geometries without what the polygons cover, see union for threads"""
    return gh.remove_polygons(
        gpd.GeoSeries(geometries), gpd.GeoSeries(polygons), threads=threads
    ).to_numpy()


def simplified(geometries: np.ndarray) -> np.ndarray:
    """Geometries without their details smaller than SIMPLIFY"""
    return gh.in_threads(shapely.simplify, geometries, SIMPLIFY, threads=THREADS)


def closed(geometries: np.ndarray) -> np.ndarray:
    """Close the slits left between the pieces of a union"""
    return gh.close_slits(gpd.GeoSeries(geometries), 2 * SLIT, THREADS).to_numpy()


def without_holes(geometries: np.ndarray) -> np.ndarray:
    """Polygons or multipolygons filled, None without any area"""
    return gh.clean_polygons(
        gpd.GeoSeries(geometries), min_hole=None, threads=THREADS
    ).to_numpy()


def polygonal(geometries: np.ndarray) -> np.ndarray:
    """Valid multipolygons of the geometries, without the parts and holes smaller
    than MIN_AREA, None without any area"""
    return gh.clean_polygons(
        gpd.GeoSeries(geometries), MIN_AREA, MIN_AREA, THREADS
    ).to_numpy()


def _strips(
    axis: np.ndarray, facade: np.ndarray, first: np.ndarray, last: np.ndarray
) -> np.ndarray:
    """Polygons between the axis and the facades, from the point first to the point
    last of each one"""
    count = last - first + 1
    number = np.repeat(np.arange(len(first)), count)
    rank = ranks(count)
    # along the axis, then back along the facades
    points = np.concatenate(
        [axis[np.repeat(first, count) + rank], facade[np.repeat(last, count) - rank]]
    )
    ring = np.r_[number, number]
    order = np.argsort(ring, kind="stable")
    return shapely.polygons(shapely.linearrings(points[order], indices=ring[order]))


def _turning(axis: np.ndarray, facade: np.ndarray) -> np.ndarray:
    """1 or -1 for the pairs of following points whose shape to the facade is convex,
    by its direction, 0 for the others: the facade goes back or crosses the rays"""
    corners = np.stack([axis[:-1], axis[1:], facade[1:], facade[:-1]], axis=1)
    edge = np.roll(corners, -1, axis=1) - corners
    after = np.roll(edge, -1, axis=1)
    turn = edge[..., 0] * after[..., 1] - edge[..., 1] * after[..., 0]
    return (turn > 0).all(axis=1).astype(int) - (turn < 0).all(axis=1)


def side_shapes(
    axis: np.ndarray, facade: np.ndarray, group: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Group and polygons between the axis and the facades: one by group, or shorter
    and shorter strips where it crosses itself (inside of a bend), down to the
    pairs of points. A strip is the union of its pairs of points: all of them are
    convex and turn the same way"""
    first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    last = np.r_[first[1:], len(group)] - 1
    polygons = _strips(axis, facade, first, last)
    valid = shapely.is_valid(polygons)
    owner, shapes = [group[first[valid]]], [polygons[valid]]
    first, last = first[~valid], last[~valid]

    # number of convex pairs before each point, in each direction
    turning = _turning(axis, facade)
    along, against = (np.r_[0, np.cumsum(turning == way)] for way in (1, -1))
    for size in STRIPS:
        count = np.ceil((last - first) / size).astype(int)
        strip = np.repeat(np.arange(len(first)), count)
        rank = ranks(count)
        first, last = first[strip] + rank * size, last[strip]
        last = np.minimum(first + size, last)
        whole = along[last] - along[first] == last - first
        whole |= against[last] - against[first] == last - first
        whole = np.flatnonzero(whole)
        polygons = _strips(axis, facade, first[whole], last[whole])
        valid = shapely.is_valid(polygons)
        owner.append(group[first[whole[valid]]])
        shapes.append(polygons[valid])
        left = np.ones(len(first), dtype=bool)
        left[whole[valid]] = False
        first, last = first[left], last[left]

    count = last - first
    i = np.repeat(first - np.cumsum(count) + count, count) + np.arange(count.sum())
    corners = np.stack([axis[i], axis[i + 1], facade[i + 1], facade[i]], axis=1)
    pieces = shapely.convex_hull(shapely.multipoints(corners))
    flat = shapely.get_type_id(pieces) == 3
    owner.append(group[i][flat])
    shapes.append(pieces[flat])
    return np.concatenate(owner), np.concatenate(shapes)


def without_spikes(polygons: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Polygons without their parts narrower than SPIKE, as where a facade is seen
    between two buildings. Their corners are not rounded, and what the polygons of
    kept cover stays"""
    options = {"join_style": "mitre", "mitre_limit": 2, "threads": THREADS}
    wide = gh.in_threads(shapely.buffer, polygons, -SPIKE / 2, **options)
    wide = gh.in_threads(shapely.buffer, wide, SPIKE / 2 + SLIT, **options)
    thin = gh.in_threads(shapely.difference, polygons, wide, threads=THREADS)
    thin = without(thin, kept)
    parts, index = shapely.get_parts(thin, return_index=True)
    # a corner is not a spike
    spike = shapely.area(parts) > MIN_AREA
    keys, local = np.unique(index[spike], return_inverse=True)
    res = polygons.copy()
    if len(keys):
        spikes = union(parts[spike], local, len(keys))
        res[keys] = shapely.difference(polygons[keys], spikes)
    return res


def attached_parts(polygons: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Polygons without the parts that an obstacle cuts from their street"""
    parts, index = shapely.get_parts(polygons, return_index=True)
    kept = shapely.dwithin(parts, lines[index], 0.5)
    res = np.full(len(polygons), None, dtype=object)
    keys, local = np.unique(index[kept], return_inverse=True)
    res[keys] = shapely.multipolygons(parts[kept], indices=local)
    return res


def trim_short_streets(
    polygons: np.ndarray,
    lines: np.ndarray,
    facades: np.ndarray,
    half: np.ndarray,
    longest: float = 30.0,
) -> np.ndarray:
    """A few far rays make spikes on a short street: keep it within its usual
    facades"""
    rows = np.flatnonzero(
        (shapely.length(lines) < longest) & ~shapely.is_missing(polygons)
    )
    sides = []
    for sign, column in ((1, 0), (-1, 1)):
        width = np.fmax(facades[rows, column], half[rows]) + 1
        sides.append(shapely.buffer(lines[rows], sign * width, single_sided=True))
    res = polygons.copy()
    res[rows] = shapely.intersection(polygons[rows], shapely.union(*sides))
    return res


def share(polygons: np.ndarray, lines: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Polygons without overlaps: each street keeps its own carriageway, the rest
    of a shared area goes to the longest one, as where carriageways cross"""
    return gh.remove_overlaps(
        gpd.GeoSeries(polygons),
        shapely.length(lines),
        cores=gpd.GeoSeries(shapely.buffer(lines, half)),
        threads=THREADS,
    ).to_numpy()
