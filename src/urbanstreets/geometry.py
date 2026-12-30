"""Operations on the polygons shared by the right-of-way modules, on numpy arrays:
the generic ones are those of geometryhelpers."""

import os

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import shapely

# half width of the slits closed in a polygon, in metres
SLIT = 0.05
# simplification of the polygons, in metres
SIMPLIFY = 0.1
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
