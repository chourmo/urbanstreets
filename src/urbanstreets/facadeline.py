"""Right-of-way bounded by the facades, joined in their order along the streets."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger(__name__)

# smallest depth of a recess, in metres
DEPTH = 1.0
# simplification of the polygons, in metres
SIMPLIFY = 0.1
# streets computed at once, to bound the memory, and blocks at the same time
BLOCK = 1000
THREADS = min(8, os.cpu_count() or 1)


def _samples(lines: np.ndarray, step: float) -> pd.DataFrame:
    """Points every step or a bit less along the lines, both ends included, with
    the unit normal to the left"""
    size = shapely.length(lines)
    count = np.maximum(np.ceil(size / step - 1e-9).astype(int), 1) + 1
    row = np.repeat(np.arange(len(lines)), count)
    rank = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    position = rank * (size / (count - 1))[row]
    line = lines[row]
    before = shapely.line_interpolate_point(line, np.maximum(position - 0.5, 0))
    after = shapely.line_interpolate_point(line, np.minimum(position + 0.5, size[row]))
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, position))
    along = shapely.get_coordinates(after) - shapely.get_coordinates(before)
    along /= np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-9)[:, None]
    return pd.DataFrame(
        {
            "row": row,
            "position": position,
            "size": size[row],
            "x": xy[:, 0],
            "y": xy[:, 1],
            "nx": -along[:, 1],
            "ny": along[:, 0],
        }
    )


def _close_recesses(distance: np.ndarray, group: np.ndarray, size: int) -> np.ndarray:
    """Replace the recesses of less than size values by a straight link between
    the facades on both sides"""
    size = size // 2 * 2 + 1
    first = np.r_[True, group[1:] != group[:-1]]
    place = np.arange(len(group)) + np.cumsum(first) * (size + 1)
    padded = np.full(place[-1] + 2 * size, 1e6)
    padded[place] = distance
    # lowest value around each one, then highest of these: narrow peaks vanish
    for lowest in (True, False):
        windows = sliding_window_view(np.pad(padded, size // 2, "edge"), size)
        padded = windows.min(axis=1) if lowest else windows.max(axis=1)
    opened = padded[place]
    recess = distance - opened > DEPTH
    closed = distance.copy()
    closed[recess] = np.interp(place[recess], place[~recess], distance[~recess])
    return closed


def _isolated(wall: np.ndarray, group: np.ndarray, size: float) -> np.ndarray:
    """Mask of the runs of less than size facades between two open parts"""
    new = np.r_[True, (group[1:] != group[:-1]) | (wall[1:] != wall[:-1])]
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(wall)] - 1
    inside = group[np.maximum(first - 1, 0)] == group[first]
    inside &= group[np.minimum(last + 1, len(wall) - 1)] == group[last]
    inside &= (first > 0) & (last < len(wall) - 1)
    short = wall[first] & inside & (last - first + 1 < size)
    return np.repeat(short, last - first + 1)


def _corners(ends: pd.DataFrame, longest: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangles between a junction and the nearest facades of two following
    streets around it: arc (row number) of the first street and geometry"""
    arms = ends.drop_duplicates("end").sort_values(["node", "angle"])
    node, angle = arms["node"].to_numpy(), arms["angle"].to_numpy()
    end = arms["end"].to_numpy()
    start = np.flatnonzero(np.r_[True, node[1:] != node[:-1]][: len(node)])
    count = np.diff(np.r_[start, len(arms)])
    start, count = np.repeat(start, count), np.repeat(count, count)
    rank = np.arange(len(arms))
    following = start + (rank - start + 1) % count
    turn = (angle[following] - angle) % (2 * np.pi)
    kept = (following != rank) & (turn > 0.17) & (turn < np.pi)
    pairs = pd.DataFrame({"a": end[kept], "b": end[following][kept]})

    ends = ends[ends["wall"]]
    left = ends[ends["left"]].drop(columns=["node", "angle", "left", "wall"])
    right = ends.loc[~ends["left"], ["end", "fx", "fy"]]
    pairs = pairs.merge(left, left_on="a", right_on="end")
    pairs = pairs.merge(right, left_on="b", right_on="end", suffixes=("", "_b"))
    link = np.hypot(pairs["fx"] - pairs["fx_b"], pairs["fy"] - pairs["fy_b"])
    pairs = pairs[link <= longest]
    points = pairs[["x", "y", "fx", "fy", "fx_b", "fy_b"]].to_numpy("float64")
    shape = shapely.convex_hull(shapely.multipoints(points.reshape(-1, 3, 2)))
    flat = shapely.get_type_id(shape) == 3
    return pairs["arc"].to_numpy()[flat], shape[flat]


def _side_shapes(
    axis: np.ndarray, facade: np.ndarray, group: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Group and polygon between the axis and the facades, one by group, or one by
    pair of points where it crosses itself (inside of a bend)"""
    first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    count = np.diff(np.r_[first, len(group)])
    number = np.repeat(np.arange(len(first)), count)
    # along the axis, then back along the facades
    back = np.repeat(2 * first + count - 1, count) - np.arange(len(group))
    points = np.concatenate([axis, facade[back]])
    order = np.argsort(np.r_[number, number], kind="stable")
    rings = shapely.linearrings(points[order], indices=np.sort(np.r_[number, number]))
    whole = shapely.polygons(rings)
    valid = shapely.is_valid(whole)

    i = np.flatnonzero((group[1:] == group[:-1]) & ~valid[number[:-1]])
    corners = np.stack([axis[i], axis[i + 1], facade[i + 1], facade[i]], axis=1)
    pieces = shapely.convex_hull(shapely.multipoints(corners))
    flat = shapely.get_type_id(pieces) == 3
    return (
        np.r_[group[first][valid], group[i][flat]],
        np.r_[whole[valid], pieces[flat]],
    )


def _block(
    lines: np.ndarray, table: pd.DataFrame, obstacles, options: dict
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Ends of the streets of a block, row number in table and polygons
    from the axis to the facades"""
    step, length, gap = (options[x] for x in ("step", "length", "gap"))
    base = _samples(lines, step)
    row, position = base["row"].to_numpy(), base["position"].to_numpy()
    axis = base[["x", "y"]].to_numpy()
    normal = base[["nx", "ny"]].to_numpy()
    size = base["size"].to_numpy()
    low = table["low"].to_numpy()[row]
    high = size - table["high"].to_numpy()[row]
    kept = (position >= low - 1e-6) & (position <= high + 1e-6)
    # a street shorter than its setbacks is measured in its middle
    alone = ~pd.Series(kept).groupby(row).transform("any").to_numpy()
    middle = pd.Series(np.abs(position - size / 2))[alone]
    kept[middle.groupby(row[alone]).idxmin().to_numpy(dtype=int)] = True

    square = np.zeros(len(base), dtype=bool)
    if options["places"] is not None:
        places = options["places"]
        # the parts of a street are sorted and start at 0
        key = places["arc"].to_numpy() * 2 + places["start"].to_numpy()
        ratio = np.minimum(position / np.maximum(size, 1e-9), 1)
        found = np.searchsorted(key, table["arc"].to_numpy()[row] * 2 + ratio, "right")
        square = places["value"].notna().to_numpy()[found - 1]

    ends, rows, shapes = [], [], []
    for side in (1, -1):
        mini = table[side].to_numpy()[row]
        use = np.flatnonzero(~np.isnan(mini))
        if not len(use):
            continue
        o, n, g, mini = axis[use], side * normal[use], row[use], mini[use]
        rays = shapely.linestrings(np.stack([o, o + length * n], axis=1))
        hits = gh.ray_distances(gpd.GeoSeries(rays, crs=obstacles.crs), obstacles)
        distance = hits["distance"].fillna(2 * length).to_numpy()

        # the nearest measure extends to the junctions
        known = np.flatnonzero(kept[use])
        after = np.searchsorted(known, np.arange(len(use)))
        right = known[np.minimum(after, len(known) - 1)]
        left = known[np.maximum(after - 1, 0)]
        nearest = np.where(g[right] == g, right, left)
        distance = _close_recesses(distance[nearest], g, int(gap / step))
        wall = distance <= length
        wall &= ~_isolated(wall, g, gap / step)
        wall &= ~square[use]
        facade = o + np.where(wall, distance, mini)[:, None] * n

        owner, shape = _side_shapes(o, facade, g)
        rows.append(owner)
        shapes.append(shape)

        first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        last = np.r_[first[1:], len(g)] - 1
        for number, tip in enumerate((first, last)):
            sign = side * (1 - 2 * number)
            measured = nearest[tip]
            out = sign * n[tip]
            ends.append(
                pd.DataFrame(
                    {
                        "arc": table["arc"].to_numpy()[g[tip]],
                        "end": table["arc"].to_numpy()[g[tip]] * 2 + number,
                        "node": table["target" if number else "source"].to_numpy()[
                            g[tip]
                        ],
                        # direction of the street from the junction
                        "angle": np.arctan2(-out[:, 0], out[:, 1]),
                        "left": sign == 1,
                        "x": o[tip, 0],
                        "y": o[tip, 1],
                        "fx": facade[measured, 0],
                        "fy": facade[measured, 1],
                        "wall": wall[measured],
                    }
                )
            )
    return pd.concat(ends), np.concatenate(rows), np.concatenate(shapes)


def facade_polygons(
    lines: np.ndarray,
    table: pd.DataFrame,
    obstacles: gpd.GeoSeries,
    union,
    places: pd.DataFrame | None = None,
    step: float = 1.0,
    length: float = 30.0,
    gap: float = 10.0,
    corner: float = 30.0,
) -> np.ndarray:
    """Polygons of the streets up to the line of their facades, see
    Streets.right_of_way.

    Parameters
    ----------
    lines : numpy.ndarray
        2D geometry of the streets.
    table : pandas.DataFrame
        One row per line: ``arc`` (row number), ``source`` and ``target`` nodes,
        ``low`` and ``high`` (setbacks from the junctions) and the minimum width
        of each side, ``1`` and ``-1`` (NaN for a side without polygon).
    obstacles : geopandas.GeoSeries
        What bounds the streets.
    union : callable
        Union of geometries by group (rightofway._union).
    places : pandas.DataFrame, optional
        Parts of the streets with their square flag (rightofway._intervals).

    Returns
    -------
    numpy.ndarray
        One geometry per line, None without area.
    """
    options = {"step": step, "length": length, "gap": gap, "places": places}
    # what crosses the axis of a street is over it and does not bound it
    shapes = obstacles.to_numpy()
    solid = shapes[np.isin(shapely.get_type_id(shapes), (3, 6))]
    solid = shapely.make_valid(solid)
    over = shapely.STRtree(solid).query(lines, predicate="intersects")[1]
    solid = np.delete(solid, np.unique(over))
    tree = shapely.STRtree(solid)

    res = np.full(len(lines), None, dtype=object)
    around = shapely.STRtree(shapes)

    def facades(start):
        part = slice(start, start + BLOCK)
        near = around.query(lines[part], predicate="dwithin", distance=length + 1)[1]
        near = obstacles.iloc[np.unique(near)]
        found, rows, pieces = _block(lines[part], table.iloc[part], near, options)
        res[part] = union(pieces, rows, len(lines[part]))
        return found

    def cut(start):
        part = slice(start, start + BLOCK)
        i, j = tree.query(res[part], predicate="intersects")
        inside = union(solid[j], i, len(res[part]))
        i = np.flatnonzero(~shapely.is_missing(inside))
        res[start + i] = shapely.difference(res[start + i], inside[i])

    # GEOS and numpy release the lock of Python; each block writes its own rows
    starts = range(0, len(lines), BLOCK)
    with ThreadPoolExecutor(THREADS) as pool:
        ends = list(pool.map(facades, starts))

    owner, triangles = _corners(pd.concat(ends, ignore_index=True), corner)
    owner = np.searchsorted(table["arc"].to_numpy(), owner)
    added = np.unique(owner)
    added = added[~shapely.is_missing(res[added])]
    pieces = np.r_[res[added], triangles]
    group = np.r_[added, owner]
    joined = union(pieces, group, len(lines))
    res[added] = joined[added]
    logger.info("facade line: %d corners", len(triangles))

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(cut, starts))
    return res


def attached_parts(polygons: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Polygons without the parts that an obstacle cuts from their street"""
    parts, index = shapely.get_parts(polygons, return_index=True)
    kept = shapely.dwithin(parts, lines[index], 0.5)
    res = np.full(len(polygons), None, dtype=object)
    keys, local = np.unique(index[kept], return_inverse=True)
    res[keys] = shapely.multipolygons(parts[kept], indices=local)
    return res
