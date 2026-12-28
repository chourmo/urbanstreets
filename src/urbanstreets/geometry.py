"""Vectorized operations on the polygons shared by the right-of-way modules."""

import numpy as np
import shapely

# half width of the slits closed in a polygon, in metres
SLIT = 0.05
# smallest part or hole of a polygon, in m²
MIN_AREA = 1.0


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


def union(geometries: np.ndarray, group: np.ndarray, size: int) -> np.ndarray:
    """Union of the geometries of each group, None for a group without any"""
    res = np.full(size, None, dtype=object)
    if len(geometries):
        order = np.argsort(group, kind="stable")
        keys, local = np.unique(group[order], return_inverse=True)
        collections = shapely.geometrycollections(geometries[order], indices=local)
        res[keys] = shapely.buffer(collections, 0)
    return res


def closed(geometries: np.ndarray) -> np.ndarray:
    """Close the slits left between the pieces of a union"""
    for distance in (SLIT, -SLIT):
        geometries = shapely.buffer(
            geometries, distance, join_style="mitre", mitre_limit=2
        )
    return geometries


def without_holes(geometries: np.ndarray) -> np.ndarray:
    """Polygons or multipolygons filled, None without any area"""
    parts, index = shapely.get_parts(geometries, return_index=True)
    kept = (shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)
    parts = shapely.polygons(shapely.get_exterior_ring(parts[kept]))
    res = np.full(len(geometries), None, dtype=object)
    keys, local = np.unique(index[kept], return_inverse=True)
    res[keys] = shapely.multipolygons(parts, indices=local)
    return res


def polygonal(geometries: np.ndarray) -> np.ndarray:
    """Valid polygons or multipolygons of the geometries, without the parts and
    holes smaller than MIN_AREA, None without any area"""
    parts, index = shapely.get_parts(shapely.make_valid(geometries), return_index=True)
    parts, sub = shapely.get_parts(parts, return_index=True)
    index = index[sub]
    kept = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) >= MIN_AREA)
    parts, index = parts[kept], index[kept]

    # drop the small holes, the first ring of a polygon is its outline
    rings, part = shapely.get_rings(parts, return_index=True)
    if len(rings):
        outline = np.r_[True, part[1:] != part[:-1]]
        big = outline | (shapely.area(shapely.polygons(rings)) >= MIN_AREA)
        parts = shapely.polygons(rings[big], indices=part[big])
    res = np.full(len(geometries), None, dtype=object)
    keys, local = np.unique(index, return_inverse=True)
    res[keys] = shapely.multipolygons(parts, indices=local)
    return res


def filled(polygons: np.ndarray) -> np.ndarray:
    parts, index = shapely.get_parts(polygons, return_index=True)
    parts = shapely.polygons(shapely.get_exterior_ring(parts))
    return shapely.multipolygons(parts, indices=index)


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
    size = np.argsort(np.argsort(shapely.length(lines), kind="stable"))
    cores = shapely.intersection(polygons, shapely.buffer(lines, half))
    i, j = shapely.STRtree(polygons).query(polygons, predicate="intersects")
    i, j = i[i != j], j[i != j]
    # what each neighbour takes: all of it when longer, else its carriageway
    longer = size[j] > size[i]
    theirs = np.where(longer, polygons[j], cores[j])
    mine = cores[i].copy()
    mine[longer] = shapely.difference(cores[i[longer]], cores[j[longer]])
    theirs = shapely.difference(theirs, mine)
    others = union(theirs, i, len(polygons))
    cut = ~shapely.is_missing(others)
    res = polygons.copy()
    res[cut] = shapely.difference(polygons[cut], others[cut])
    return res
