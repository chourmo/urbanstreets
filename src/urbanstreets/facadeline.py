"""Right-of-way bounded by the facades, joined in their order along the streets."""

import logging
from concurrent.futures import ThreadPoolExecutor

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.lib.stride_tricks import sliding_window_view

from urbanstreets.geometry import THREADS, union

logger = logging.getLogger(__name__)

# smallest depth of a recess, in metres
DEPTH = 1.0
# largest angle between two streets side by side, in degrees
PARALLEL = 30.0
# simplification of the polygons, in metres
SIMPLIFY = 0.1
# lengths of the strips of a street that crosses itself in a bend, in points
STRIPS = (64, 16, 4)
# streets computed at once, to bound the memory and to share them between threads
BLOCK = 250


def samples(lines: np.ndarray, step: float) -> pd.DataFrame:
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


def _bridge_openings(
    distance: np.ndarray,
    wall: np.ndarray,
    group: np.ndarray,
    step: float,
    longest: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Distances and mask of the facades, with the openings of less than longest
    metres closed: by a straight link between two facades of the same street, or by
    the last facade kept to the end of the street, over half this length and no
    farther than the usual facades of the side. A link
    turns by less than 45 degrees from the street: farther facades do not face it"""
    if not wall.any():
        return distance, wall
    new = np.r_[True, (group[1:] != group[:-1]) | (wall[1:] != wall[:-1])]
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(wall)] - 1
    before, after = np.maximum(first - 1, 0), np.minimum(last + 1, len(wall) - 1)
    size = (last - first + 1) * step
    start = (before != first) & (group[before] == group[first])
    end = (after != last) & (group[after] == group[last])
    flat = np.abs(distance[after] - distance[before]) < size + step
    link = start & end & flat & (size + step < longest)
    tip = (start ^ end) & (size < longest / 2)
    opened = ~wall[first]

    def spread(runs):
        return np.repeat(runs & opened, last - first + 1)

    res = distance.copy()
    place = np.arange(len(wall))
    linked = spread(link)
    res[linked] = np.interp(place[linked], place[wall], distance[wall])
    # the last facade may be the far end of a yard: no farther than usual
    usual = pd.Series(np.where(wall, distance, np.nan)).groupby(group)
    usual = usual.transform("median").to_numpy()
    tips = spread(tip)
    kept = np.repeat(np.where(start, before, after), last - first + 1)
    res[tips] = np.minimum(distance[kept], usual)[tips]
    return res, wall | linked | tips


def street_axes(lines: np.ndarray, half: np.ndarray) -> dict:
    """The streets of other_streets, with their half widths on the left and on the
    right in columns, and a tree of their segments"""
    xy, line = shapely.get_coordinates(lines, return_index=True)
    inside = np.flatnonzero(line[1:] == line[:-1])
    segments = shapely.linestrings(np.stack([xy[inside], xy[inside + 1]], axis=1))
    tree = shapely.STRtree(segments)
    return {
        "lines": lines,
        "mini": half,
        "segments": segments,
        "owner": line[inside],
        "tree": tree,
    }


def other_streets(
    rays: np.ndarray, normal: np.ndarray, mini: np.ndarray, own: np.ndarray, axes: dict
) -> tuple[np.ndarray, np.ndarray]:
    """For each ray, distance to the middle of the space left with the first street
    side by side with its own, and distance to the first street across it; infinite
    without one. own is the street of each ray in axes, whose streets have a half
    width by side, left then right"""
    res = np.full(len(rays), np.inf)
    crossing = np.full(len(rays), np.inf)
    # a ray through one segment of a street meets it there: no need of the whole
    # street, much longer to intersect
    i, part = axes["tree"].query(rays, predicate="intersects")
    j = axes["owner"][part]
    order = np.lexsort((j, i))
    i, j, part = i[order], j[order], part[order]
    new = np.r_[True, (i[1:] != i[:-1]) | (j[1:] != j[:-1])][: len(i)]
    first = np.flatnonzero(new)
    several = np.diff(np.r_[first, len(i)]) > 1
    i, j, part = i[first], j[first], part[first]
    # most rays only meet their own street, where they start
    start = shapely.get_point(rays[i], 0)
    away = several | (own[i] != j)
    alone = np.flatnonzero(~away)
    away[alone] = ~shapely.dwithin(start[alone], axes["segments"][part[alone]], 1e-6)
    i, j, part, several, start = (x[away] for x in (i, j, part, several, start))
    other = np.where(several, axes["lines"][j], axes["segments"][part])
    points = shapely.intersection(rays[i], other)
    single = shapely.get_type_id(points) == 0
    i, j, points = i[single], j[single], points[single]
    far = shapely.distance(start[single], points)
    # closer, it is the street itself or the other way of a dual carriageway
    kept = far > 2
    i, j, points, far = i[kept], j[kept], points[kept], far[kept]
    line = axes["lines"][j]
    at = shapely.line_locate_point(line, points)
    before = shapely.line_interpolate_point(line, np.maximum(at - 0.5, 0))
    after = shapely.line_interpolate_point(line, at + 0.5)
    along = shapely.get_coordinates(after) - shapely.get_coordinates(before)
    size = np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-9)
    # sine of the angle between the two streets
    across = np.abs((along * normal[i]).sum(axis=1)) / size
    kept = across < np.sin(np.radians(PARALLEL))
    np.minimum.at(crossing, i[~kept], far[~kept])
    i, j, far, along = i[kept], j[kept], far[kept], along[kept]
    # the side of the other street that faces the ray, on its right when the ray
    # goes to its left
    right = along[:, 0] * normal[i, 1] - along[:, 1] * normal[i, 0] > 0
    other = axes["mini"][j, right.astype(int)]
    middle = np.where(
        far > mini[i] + other,
        (far + mini[i] - other) / 2,
        far * mini[i] / (mini[i] + other),
    )
    np.minimum.at(res, i, middle)
    return res, crossing


def _strips(
    axis: np.ndarray, facade: np.ndarray, first: np.ndarray, last: np.ndarray
) -> np.ndarray:
    """Polygons between the axis and the facades, from the point first to the point
    last of each one"""
    count = last - first + 1
    number = np.repeat(np.arange(len(first)), count)
    rank = np.arange(len(number)) - np.repeat(np.cumsum(count) - count, count)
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


def _side_shapes(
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
        rank = np.arange(len(strip)) - np.repeat(np.cumsum(count) - count, count)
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


def _block(
    lines: np.ndarray, table: pd.DataFrame, obstacles, options: dict
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Ends of the streets of a block, row number in table and polygons
    from the axis to the facades"""
    step, length, gap = (options[x] for x in ("step", "length", "gap"))
    base = samples(lines, step)
    row, position = base["row"].to_numpy(), base["position"].to_numpy()
    axis = base[["x", "y"]].to_numpy()
    normal = base[["nx", "ny"]].to_numpy()
    square = np.zeros(len(base), dtype=bool)
    if options["places"] is not None:
        places = options["places"]
        # the parts of a street are sorted and start at 0
        key = places["arc"].to_numpy() * 2 + places["start"].to_numpy()
        begin, full = (table[x].to_numpy()[row] for x in ("begin", "full"))
        ratio = np.minimum((begin + position) / np.maximum(full, 1e-9), 1)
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
        # from inside a building, over a street running under it, nothing is seen
        distance = hits["distance"].mask(hits["covered"]).fillna(2 * length).to_numpy()
        limit, crossing = other_streets(
            rays, n, mini, table["arc"].to_numpy()[g], options["axes"]
        )
        distance = np.minimum(distance, limit)
        # a ray going through another street does not measure this one, unless
        # all the rays of its street do
        clear = crossing >= np.minimum(distance, length)
        some = pd.Series(clear).groupby(g).transform("any").to_numpy()

        # the nearest measure replaces the others
        known = np.flatnonzero(clear | ~some)
        after = np.searchsorted(known, np.arange(len(use)))
        right = known[np.minimum(after, len(known) - 1)]
        left = known[np.maximum(after - 1, 0)]
        nearest = np.where(g[right] == g, right, left)
        distance = _close_recesses(distance[nearest], g, int(gap / step))
        wall = distance <= length
        wall &= ~_isolated(wall, g, gap / step)
        distance, wall = _bridge_openings(distance, wall, g, step, options["opening"])
        wall &= ~square[use]
        facade = o + np.where(wall, distance, mini)[:, None] * n

        owner, shape = _side_shapes(o, facade, g)
        rows.append(owner)
        shapes.append(shape)

        first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        last = np.r_[first[1:], len(g)] - 1
        for number, tip in enumerate((first, last)):
            ends.append(
                pd.DataFrame(
                    {
                        "end": table["arc"].to_numpy()[g[tip]] * 2 + number,
                        # side seen from this end towards the street
                        "left": side * (1 - 2 * number) == 1,
                        "x": o[tip, 0],
                        "y": o[tip, 1],
                        "fx": facade[tip, 0],
                        "fy": facade[tip, 1],
                        "wall": wall[tip],
                    }
                )
            )
    return pd.concat(ends), np.concatenate(rows), np.concatenate(shapes)


def facade_polygons(
    lines: np.ndarray,
    table: pd.DataFrame,
    obstacles: gpd.GeoSeries,
    places: pd.DataFrame | None,
    parallel: np.ndarray,
    parallel_mini: np.ndarray,
    step: float = 1.0,
    length: float = 30.0,
    gap: float = 10.0,
    opening: float = 50.0,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Polygons of the streets up to the line of their facades, see
    Streets.right_of_way.

    Parameters
    ----------
    lines : numpy.ndarray
        2D geometry of the streets, without their parts in the junctions.
    table : pandas.DataFrame
        One row per line: ``arc`` (number of the street), ``begin`` (length cut at
        its start), ``full`` (length before the cuts) and the minimum width of
        each side, ``1`` and ``-1`` (NaN for a side without polygon).
    obstacles : geopandas.GeoSeries
        What bounds the streets.
    places : pandas.DataFrame or None
        Parts of the streets with their square flag (rightofway._intervals).
    parallel, parallel_mini : numpy.ndarray
        Axes of the streets which may stop a facade measure, and their half
        widths, left and right in columns.

    Returns
    -------
    tuple[numpy.ndarray, pandas.DataFrame, numpy.ndarray]
        One geometry per line, None without area; the ends of the sides of the
        streets; the obstacles that are not over a street.
    """
    options = {"step": step, "length": length, "gap": gap, "places": places}
    options["opening"] = opening
    options["axes"] = street_axes(parallel, parallel_mini)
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
        res[part] = union(pieces, rows, len(lines[part]), threads=1)
        return found

    def cut(start):
        part = slice(start, start + BLOCK)
        # only obstacles make holes, and the inside of loops
        rows = np.flatnonzero(~shapely.is_missing(res[part]))
        rows = start + rows[~shapely.is_closed(lines[part][rows])]
        pieces, index = shapely.get_parts(res[rows], return_index=True)
        if len(pieces):
            pieces = shapely.polygons(shapely.get_exterior_ring(pieces))
            filled = shapely.multipolygons(pieces, indices=index)
            res[rows] = shapely.make_valid(filled)
        i, j = tree.query(res[part], predicate="intersects")
        inside = union(solid[j], i, len(res[part]), threads=1)
        i = np.flatnonzero(~shapely.is_missing(inside))
        res[start + i] = shapely.difference(res[start + i], inside[i])

    # GEOS and numpy release the lock of Python; each block writes its own rows
    starts = range(0, len(lines), BLOCK)
    with ThreadPoolExecutor(THREADS) as pool:
        ends = list(pool.map(facades, starts))

    ends = pd.concat(ends, ignore_index=True)

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(cut, starts))
    return res, ends, solid
