"""Operations on the polygons shared by the right-of-way modules, on numpy arrays:
the generic ones are those of geometryhelpers."""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import shapely

# half width of the slits closed in a polygon, in metres
SLIT = 0.05
# smallest part or hole of a polygon, in m²
MIN_AREA = 1.0
# smallest part kept of a square, or of a street around it, in m²
CRUMB = 100.0
# GEOS releases the lock of Python: threads share its operations
THREADS = min(8, os.cpu_count() or 1)
# fewest geometries of a thread
CHUNK = 64


def in_threads(function: Callable, *arrays, **options) -> np.ndarray:
    """function(*arrays, **options), an operation on each row of the arrays, with
    the rows shared between threads: same result. Scalars are given as they are"""
    size = max(len(x) for x in arrays if np.ndim(x))
    # more parts than threads, a few geometries take most of the time
    count = min(size // CHUNK, 4 * THREADS)
    if count < 2 or THREADS < 2:
        return function(*arrays, **options)
    bounds = np.linspace(0, size, count + 1).astype(int)

    def part(k):
        rows = slice(bounds[k], bounds[k + 1])
        return function(*(x[rows] if np.ndim(x) else x for x in arrays), **options)

    with ThreadPoolExecutor(THREADS) as pool:
        return np.concatenate(list(pool.map(part, range(count))))


def near(geometries: np.ndarray, tree: shapely.STRtree, distance: float) -> np.ndarray:
    """Mask of the geometries within distance of one of the tree"""

    def mask(part):
        res = np.zeros(len(part), dtype=bool)
        res[tree.query(part, predicate="dwithin", distance=distance)[0]] = True
        return res

    return in_threads(mask, geometries)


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
    if not len(geometries):
        return res

    def join(rows):
        joined = gh.union_by_group(gpd.GeoSeries(geometries[rows]), group[rows])
        res[joined.index.to_numpy()] = joined.to_numpy()

    count = min(len(geometries) // CHUNK, 4 * threads)
    if count < 2 or threads < 2:
        join(slice(None))
        return res
    # whole groups, about as many geometries in each part
    order = np.argsort(group, kind="stable")
    ordered = group[order]
    bounds = np.linspace(0, len(order), count + 1).astype(int)[1:-1]
    bounds = np.unique(np.searchsorted(ordered, ordered[bounds]))
    parts = [x for x in np.split(order, bounds) if len(x)]
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(join, parts))
    return res


def closed(geometries: np.ndarray) -> np.ndarray:
    """Close the slits left between the pieces of a union"""
    return in_threads(
        lambda x: gh.close_slits(gpd.GeoSeries(x), 2 * SLIT).to_numpy(), geometries
    )


def without_holes(geometries: np.ndarray) -> np.ndarray:
    """Polygons or multipolygons filled, None without any area"""
    return in_threads(
        lambda x: gh.clean_polygons(gpd.GeoSeries(x), min_hole=None).to_numpy(),
        geometries,
    )


def polygonal(geometries: np.ndarray) -> np.ndarray:
    """Valid multipolygons of the geometries, without the parts and holes smaller
    than MIN_AREA, None without any area"""
    return in_threads(
        lambda x: gh.clean_polygons(gpd.GeoSeries(x), MIN_AREA, MIN_AREA).to_numpy(),
        geometries,
    )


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
    ).to_numpy()
