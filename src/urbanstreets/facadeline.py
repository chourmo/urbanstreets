"""Right-of-way bounded by the facades, joined in their order along the streets."""

import logging
from concurrent.futures import ThreadPoolExecutor

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.lib.stride_tricks import sliding_window_view

from urbanstreets.geometry import THREADS, side_shapes, union
from urbanstreets.ground import FACADE, MINIMUM, Ground, ground_limits
from urbanstreets.steps import right_angles, step_limits, swept

logger = logging.getLogger(__name__)

# smallest depth of a recess, in metres
DEPTH = 1.0
# largest angle between two streets side by side, in degrees
PARALLEL = 30.0
# streets computed at once, to bound the memory and to share them between threads
BLOCK = 250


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
    right in columns"""
    caster = gh.RayCaster(gpd.GeoSeries(lines))
    return {"lines": lines, "mini": half, "caster": caster}


def other_streets(
    rays: pd.DataFrame, mini: np.ndarray, axes: dict
) -> tuple[np.ndarray, np.ndarray]:
    """For each ray, distance to the middle of the space left with the first street
    side by side with its own, and distance to the first street across it; infinite
    without one"""
    res = np.full(len(rays), np.inf)
    crossing = np.full(len(rays), np.inf)
    found = axes["caster"].crossings(rays)
    # closer, it is the street itself or the other way of a dual carriageway; a street
    # that turns back faces itself
    found = found[found["distance"] > 2]
    i, j = found["ray"].to_numpy(int), found["obstacle"].to_numpy(int)
    far = found["distance"].to_numpy()
    start, normal = rays[["x", "y"]].to_numpy(), rays[["dx", "dy"]].to_numpy()
    normal = normal / np.hypot(normal[:, 0], normal[:, 1])[:, None]
    points = shapely.points(start[i] + far[:, None] * normal[i])
    line = axes["lines"][j]
    at = shapely.line_locate_point(line, points)
    along = gh.line_vectors(gpd.GeoSeries(line), at - 0.5, at + 0.5).to_numpy()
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


def _measure(
    rays: pd.DataFrame, group: np.ndarray, mini: np.ndarray, options: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the line of the facades of the rays of a side, and where there is
    one: the recesses and the openings are closed"""
    step, length, gap = (options[x] for x in ("step", "length", "gap"))
    hits = options["caster"].first(rays)
    # from inside a building, over a street running under it, nothing is seen
    distance = hits["distance"].mask(hits["covered"]).fillna(2 * length).to_numpy()
    limit, crossing = other_streets(rays, mini, options["axes"])
    distance = np.minimum(distance, limit)
    # a ray going through another street does not measure this one, unless
    # all the rays of its street do
    clear = crossing >= np.minimum(distance, length)
    some = pd.Series(clear).groupby(group).transform("any").to_numpy()

    # the nearest measure replaces the others
    known = np.flatnonzero(clear | ~some)
    after = np.searchsorted(known, np.arange(len(rays)))
    right = known[np.minimum(after, len(known) - 1)]
    left = known[np.maximum(after - 1, 0)]
    nearest = np.where(group[right] == group, right, left)
    distance = _close_recesses(distance[nearest], group, int(gap / step))
    wall = distance <= length
    wall &= ~_isolated(wall, group, gap / step)
    return _bridge_openings(distance, wall, group, step, options["opening"])


def _stored(
    stored: pd.DataFrame,
    row: np.ndarray,
    side: int,
    position: np.ndarray,
    mini: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stored width of the side at some positions along the streets, the closest one
    where there is none, and where it is not the minimum"""
    part = stored[stored["side"] == side]
    if not len(part):
        return mini.copy(), np.zeros(len(row), dtype=bool)
    # the parts of a street are sorted: a single increasing key
    owner, start = part["row"].to_numpy(int), part["start"].to_numpy(float)
    size = max(start.max(), position.max()) + 1
    found = np.searchsorted(owner * size + start, row * size + position, "right") - 1
    before = np.maximum(found, 0)
    after = np.minimum(found + 1, len(owner) - 1)
    found = np.where(owner[before] == row, before, after)
    distance = np.where(owner[found] == row, part["value"].to_numpy()[found], mini)
    return distance, distance > mini + 0.05


def _block(
    lines: np.ndarray, table: pd.DataFrame, options: dict
) -> tuple[pd.DataFrame, pd.DataFrame | None, np.ndarray, np.ndarray]:
    """Ends of the streets of a block, limits read with the ground, row number in
    table and polygons from the axis to the facades"""
    step, length = options["step"], options["length"]
    both = gh.perpendicular_rays(
        gpd.GeoSeries(lines), step, length, fit=True, tangent=1.0, geometry=False
    )
    # the same points on both sides
    points = both[both["side"] == 1]
    row, position = points["row"].to_numpy(), points["position"].to_numpy()
    places = options["places"]
    # the parts of a street are sorted and start at 0
    key = places["arc"].to_numpy() * 2 + places["start"].to_numpy()
    begin, full = (table[x].to_numpy()[row] for x in ("begin", "full"))
    ratio = np.minimum((begin + position) / np.maximum(full, 1e-9), 1)
    found = np.searchsorted(key, table["arc"].to_numpy()[row] * 2 + ratio, "right")
    square = places["value"].to_numpy(bool)[found - 1]
    origins = shapely.points(points[["x", "y"]].to_numpy())
    square[options["areas"].query(origins, predicate="within")[0]] = True

    ends, limits, rows, shapes = [], [], [], []
    for side in (1, -1):
        mini = table[side].to_numpy()[row]
        use = np.flatnonzero(~np.isnan(mini))
        if not len(use):
            continue
        rays = both[both["side"] == side].iloc[use].reset_index(drop=True)
        o, n = rays[["x", "y"]].to_numpy(), rays[["dx", "dy"]].to_numpy() / length
        g, mini = row[use], mini[use]
        number = table["arc"].to_numpy()[g]
        along = table["begin"].to_numpy()[g] + position[use]
        if options["stored"] is None:
            distance, wall = _measure(rays, g, mini, options)
            wall &= ~square[use]
            limit = np.where(wall, distance, mini)
        else:
            distance, wall = _stored(options["stored"], number, side, along, mini)
            limit = distance
        source = np.where(wall, FACADE, MINIMUM)
        # the stored widths of the streets that are not read are steps already
        new = np.ones(len(g), dtype=bool)
        if options["ground"] is not None:
            ring = table["ring"].to_numpy()[g]
            if "read" in table:
                # whole streets, those already known keep their facades
                new = table["read"].to_numpy(bool)[g]
            limit = np.where(wall, distance, mini)
            points = (x[new] for x in (o, n, g, mini, distance, wall))
            limit[new], source[new] = ground_limits(
                *(*points, (square[use] | ring)[new], step),
                *(options["ground"], options["crs"]),
            )
            # a limit read in an image bounds the junctions as a facade does
            wall = wall | (source != MINIMUM)
        axis, facade, owner = o, o + limit[:, None] * n, g
        if options["steps"]:
            weight = swept(o, n, limit, g)
            limit[new] = step_limits(*(x[new] for x in (limit, g, along, weight, mini)))
            facade = o + limit[:, None] * n
        if options["steps"] or options["stored"] is not None:
            axis, corners, owner = right_angles(o, limit, n, g)
        else:
            corners = facade
        if options["steps"] or options["ground"] is not None:
            limits.append(
                pd.DataFrame(
                    {
                        "row": number,
                        "side": side,
                        "position": along,
                        "limit": limit,
                        "source": source,
                        "square": square[use],
                    }
                )
            )
        owner, shape = side_shapes(axis, corners, owner)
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
    limits = pd.concat(limits) if limits else None
    return pd.concat(ends), limits, np.concatenate(rows), np.concatenate(shapes)


def facade_polygons(
    lines: np.ndarray,
    table: pd.DataFrame,
    obstacles: gpd.GeoSeries,
    places: pd.DataFrame,
    areas: np.ndarray,
    parallel: np.ndarray,
    parallel_mini: np.ndarray,
    step: float = 1.0,
    length: float = 30.0,
    gap: float = 10.0,
    opening: float = 50.0,
    ground: Ground | None = None,
    steps: bool = False,
    stored: pd.DataFrame | None = None,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame | None]:
    """Polygons of the streets up to the line of their facades, see
    Streets.right_of_way.

    Parameters
    ----------
    lines : numpy.ndarray
        2D geometry of the streets, without their parts in the junctions.
    table : pandas.DataFrame
        One row per line: ``arc`` (number of the street), ``begin`` (length cut at
        its start), ``full`` (length before the cuts) and the minimum width of
        each side, ``1`` and ``-1`` (NaN for a side without polygon); with ground,
        ``ring`` too, True for the roundabouts, which do not use it, and optionally
        ``read``, False for the streets that keep their facades, and ``drawn``, False
        for those whose polygon is not needed.
    obstacles : geopandas.GeoSeries
        What bounds the streets.
    places : pandas.DataFrame
        Parts of the streets: ``arc``, ``start``, ``end`` (from 0 to 1) and ``value``,
        True in a square, where the facades are not those of the street.
    areas : numpy.ndarray
        Polygons in which the streets are in a square too.
    parallel, parallel_mini : numpy.ndarray
        Axes of the streets which may stop a facade measure, and their half
        widths, left and right in columns.
    ground : Ground, optional
        Images that bound the sides without regular facades.
    steps : bool, default False
        Limits as steps parallel to the streets, see step_limits.
    stored : pandas.DataFrame, optional
        Widths already known, instead of the distance to the obstacles: ``row`` (arc
        in table), ``side``, ``start`` and ``end`` (in metres before the cuts) and
        ``value``, sorted.

    Returns
    -------
    tuple
        One geometry per line, None without area; the ends of the sides of the
        streets; the obstacles that are not over a street; and with ground or steps, the
        limits: ``row`` (arc in table), ``side``, ``position``, ``limit``,
        ``source`` (see ground_limits) and ``square``.
    """
    options = {"step": step, "length": length, "gap": gap, "places": places}
    options |= {"opening": opening, "ground": ground, "crs": obstacles.crs}
    options |= {"steps": steps, "stored": stored, "areas": shapely.STRtree(areas)}
    if stored is None:
        options["axes"] = street_axes(parallel, parallel_mini)
        options["caster"] = gh.RayCaster(obstacles)
    # what crosses the axis of a street is over it and does not bound it
    shapes = obstacles.to_numpy()
    solid = shapes[np.isin(shapely.get_type_id(shapes), (3, 6))]
    solid = shapely.make_valid(solid)
    over = shapely.STRtree(solid).query(lines, predicate="intersects")[1]
    solid = np.delete(solid, np.unique(over))
    tree, walls = shapely.STRtree(solid), gpd.GeoSeries(solid)

    res = np.full(len(lines), None, dtype=object)

    def facades(start):
        part = slice(start, start + BLOCK)
        found, limits, rows, pieces = _block(lines[part], table.iloc[part], options)
        if "drawn" in table:
            kept = table["drawn"].to_numpy(bool)[part][rows]
            rows, pieces = rows[kept], pieces[kept]
        res[part] = union(pieces, rows, len(lines[part]), threads=1)
        return found, limits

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
        pairs = pd.DataFrame({"row": i, "polygon": j})
        res[part] = gh.remove_polygons(gpd.GeoSeries(res[part]), walls, pairs)

    # GEOS and numpy release the lock of Python; each block writes its own rows
    starts = range(0, len(lines), BLOCK)
    with ThreadPoolExecutor(THREADS) as pool:
        found = list(pool.map(facades, starts))

    ends = pd.concat([x for x, _ in found], ignore_index=True)
    limits = None
    if steps or ground is not None:
        limits = pd.concat([x for _, x in found if x is not None], ignore_index=True)

    if stored is None:
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(cut, starts))
    return res, ends, solid, limits
