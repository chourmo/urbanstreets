"""Right-of-way with polygons of their own for the junctions.

The streets are cut where they leave a junction and the junction fills the space
between the cuts, after the intersection geometry of A/B Street
(https://a-b-street.github.io/docs/tech/map/geometry/index.html). Close junctions
and roundabouts are grouped. The sides of a group are followed along the network,
not sorted by angle around a centre.
"""

from dataclasses import dataclass

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.facades import LENGTH
from urbanstreets.geometry import THREADS, components, union, without, without_holes

# largest angle between a street and its continuation, in degrees
STRAIGHT = 30.0
# two streets leaving a group within this angle and distance are cut together
SIDE, CLOSE = 60.0, 15.0
# rays of corner_distances: distance between two of them and length of street whose
# facade has to stay at its usual distance, in metres
CORNER_STEP, HOLD = 0.5, 2.0


@dataclass(frozen=True)
class JunctionOptions:
    """Thresholds of the junctions, in metres.

    Parameters
    ----------
    margin : float, default 3
        Added to the half carriageway of the widest crossing street.
    rest : float, default 5
        Shortest street left between two junctions, else they are grouped.
    inner : float, default 30
        Longest street inside a group, between two of its junctions.
    acute : float, default 25
        Farthest cut of a street leaving at a small angle from another one.
    corner : float, default 30
        Longest link between the facades of two following streets.
    reach : float, default 25
        Farthest cut of a street up to its corners, see corner_distances.
    setback : float, default 1.5
        A facade this far behind its usual distance is still on the street, at a
        corner.
    tram : float, default 150
        Longest tram between two drawn polygons, as in a turn: a band around its axis
        joins the junction or the square that it touches. 0 for none.
    """

    margin: float = 3.0
    rest: float = 5.0
    inner: float = 30.0
    acute: float = 25.0
    corner: float = 30.0
    reach: float = 25.0
    setback: float = 1.5
    tram: float = 150.0


def corner_distances(
    lines: np.ndarray,
    usual: np.ndarray,
    obstacles: gpd.GeoSeries,
    wanted: np.ndarray,
    options: JunctionOptions,
) -> np.ndarray:
    """Length along each end of the streets before the facades of both sides are
    back at their usual distance.

    usual are the distances to the facades on the left and on the right of the lines,
    one row by line, and wanted the ends to measure, as (2, number of lines). The side
    that comes back the farthest from the end gives the distance: it is the corner
    with the farther of the two neighbouring streets. Returns (2, number of lines),
    NaN without facade on both sides."""
    res = np.full(wanted.shape, np.nan)
    end, street = np.nonzero(wanted)
    size = shapely.length(lines)[street]
    long = np.minimum(size, options.reach)
    kept = long >= HOLD
    end, street, size, long = end[kept], street[kept], size[kept], long[kept]
    if not len(street):
        return res
    parts = gh.line_substrings(
        gpd.GeoSeries(lines[street]),
        np.where(end == 1, size - long, 0.0),
        np.where(end == 1, size, long),
        normalized=False,
    ).to_numpy()
    # all read from their end at the junction
    parts = np.where(end == 1, shapely.reverse(parts), parts)
    rays = gh.perpendicular_rays(
        gpd.GeoSeries(parts, crs=obstacles.crs),
        CORNER_STEP,
        LENGTH,
        tangent=1.0,
        geometry=False,
    )
    hits = gh.RayCaster(obstacles, threads=THREADS).first(rays)
    row, side = rays["row"].to_numpy(), rays["side"].to_numpy()
    # the left of a street seen from its end is its right when read backwards
    column = np.where((side == 1) == (end[row] == 0), 0, 1)
    near = hits["distance"].mask(hits["covered"]).to_numpy(float, na_value=np.nan)
    on = near <= usual[street[row], column] + options.setback

    order = np.lexsort((rays["position"].to_numpy(), side, row))
    row, side, on = row[order], side[order], on[order]
    position = rays["position"].to_numpy()[order]
    # number of rays on the facade up to each one, along the same side
    first = np.r_[True, (row[1:] != row[:-1]) | (side[1:] != side[:-1])]
    rank = np.arange(len(on))
    since = np.where(~on, rank, np.where(first, rank - 1, 0))
    count = rank - np.maximum.accumulate(since)
    held = np.flatnonzero(count == round(HOLD / CORNER_STEP) + 1)
    found = pd.DataFrame(
        {"row": row[held], "side": side[held], "at": position[held] - HOLD}
    )
    # the first place of each side, the farther of the two sides
    found = found.groupby(["row", "side"])["at"].min().groupby("row").max()
    res[end[found.index], street[found.index]] = found.to_numpy()
    return res


def _angles(lines: np.ndarray, at_end: int) -> np.ndarray:
    """Direction of the lines from one of their ends, over their first metres"""
    size = shapely.length(lines)
    reach = np.minimum(size / 2, 8.0)
    ends = (size, size - reach) if at_end else (0.0, reach)
    way = gh.line_vectors(gpd.GeoSeries(lines), *ends)
    return np.arctan2(way["dy"], way["dx"]).to_numpy()


def plan(
    lines: np.ndarray,
    table: pd.DataFrame,
    ring: np.ndarray,
    options: JunctionOptions,
    known: pd.DataFrame | None = None,
    obstacles: gpd.GeoSeries | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cuts of the streets and sides of the junctions.

    known are the ``start`` and ``end`` of the streets out of the junctions, in metres
    along the lines, by row number: the cuts are then those, and the missing streets
    are inside a junction.

    With obstacles, each street goes back to its corners, measured from the ``left``
    and ``right`` distances of table (see corner_distances), instead of the facades
    of the crossing street, except at the roundabouts.

    Returns the table with ``cut_0`` and ``cut_1`` (length left to the junction at
    each end), ``inner`` (inside a junction) and ``group_0``, ``group_1`` (-1
    without junction); and the pairs of sides that follow each other around the
    junctions: ``a`` (its left side) and ``b`` (its right side), as street * 2 +
    end.
    """
    n = len(lines)
    size = shapely.length(lines)
    codes, nodes = pd.factorize(
        np.r_[table["source"].to_numpy(), table["target"].to_numpy()]
    )
    ends = pd.DataFrame(
        {
            "street": np.tile(np.arange(n), 2),
            "end": np.repeat([0, 1], n),
            "node": codes,
            "angle": np.r_[_angles(lines, 0), _angles(lines, 1)],
            "half": np.tile(table["half"].to_numpy(), 2),
            "wall": np.tile(table["wall"].fillna(0).to_numpy(), 2),
        }
    )
    ends["key"] = ends["street"] * 2 + ends["end"]
    # both ways of a dual carriageway are a single branch
    ends["branch"] = np.round(ends["angle"] / 0.02).astype(int)
    degree = ends.drop_duplicates(["node", "branch"]).groupby("node").size()
    degree = degree.reindex(range(len(nodes)), fill_value=0).to_numpy()
    junction = degree[codes] >= 3
    on_ring = np.zeros(len(nodes), dtype=bool)
    on_ring[codes[np.tile(ring, 2)]] = True
    junction |= on_ring[codes]

    # half of the widest street that crosses: neither the straight continuation
    # nor the other way of a dual carriageway
    near = ends[["key", "node", "angle", "branch"]].merge(
        ends[["key", "node", "angle", "branch", "half", "wall"]], on="node"
    )
    turn = (near["angle_y"] - near["angle_x"]) % (2 * np.pi)
    crossing = (near["key_x"] != near["key_y"]) & (near["branch_x"] != near["branch_y"])
    crossing &= np.abs(turn - np.pi) > np.radians(STRAIGHT)
    widest = near[crossing].groupby("key_x")[["half", "wall"]].max()
    widest = widest.reindex(ends["key"]).fillna(0)
    other = widest["half"].to_numpy()
    base = np.where(junction, other + options.margin, 0.0)
    cut = base.reshape(2, n)

    both = junction.reshape(2, n).all(axis=0)
    a, b = codes[:n], codes[n:]
    # up to the corners, else up to the facades of the crossing street
    reach = np.minimum(widest["wall"].to_numpy(), options.reach).reshape(2, n)
    if obstacles is not None and known is None:
        usual = table[["left", "right"]].to_numpy(float)
        # around a roundabout the facades draw back, there is no corner
        wanted = (cut > 0) & ~on_ring[codes].reshape(2, n)
        corner = corner_distances(lines, usual, obstacles, wanted, options)
        reach = np.where(np.isnan(corner), reach, corner)
    reach = np.where(cut > 0, np.maximum(cut, reach), 0)
    inner = ring | (both & (size - cut.sum(axis=0) < options.rest))
    # a road closed to cars between two junctions only joins them
    if "link" in table:
        inner |= both & table["link"].to_numpy(bool)
    # close junctions whose cuts meet at the corners are one
    short = size < options.inner
    inner |= both & short & (size - reach.sum(axis=0) < options.rest)
    if known is not None:
        inner = ring | ~np.isin(np.arange(n), known.index)
    group = components(a[inner], b[inner], len(nodes))
    if known is None:
        inner |= both & (group[a] == group[b]) & (size < options.inner)

    # around each node: right side then left side of each branch
    sides = pd.concat([ends.assign(left=0), ends.assign(left=1)], ignore_index=True)
    has = table[[1, -1]].notna().to_numpy()
    street, end, left = (sides[x].to_numpy() for x in ("street", "end", "left"))
    # the left of the street seen from its end is its right when read backwards
    column = np.where((left == 1) == (end == 0), 0, 1)
    sides = sides[has[street, column] | inner[street]]
    sides = sides.sort_values(["node", "branch", "left", "key"], ignore_index=True)
    node, left = sides["node"].to_numpy(), sides["left"].to_numpy()
    key = sides["key"].to_numpy()
    start = np.flatnonzero(np.r_[True, node[1:] != node[:-1]])
    count = np.diff(np.r_[start, len(sides)])
    start, count = np.repeat(start, count), np.repeat(count, count)
    rank = np.arange(len(sides))
    following = start + (rank - start + 1) % count
    good = (left == 1) & (left[following] == 0)
    after = np.full(2 * n, -1)
    after[key[good]] = key[following[good]]

    # follow the inner streets until the next street that leaves the group
    is_junction = np.zeros(2 * n, dtype=bool)
    is_junction[ends["key"].to_numpy()] = junction
    begin = np.flatnonzero((after >= 0) & is_junction & ~np.repeat(inner, 2))
    stop = after[begin]
    for _ in range(200):
        walk = stop >= 0
        walk[walk] = inner[stop[walk] // 2]
        if not walk.any():
            break
        stop[walk] = after[stop[walk] ^ 1]
    kept = stop >= 0
    kept[kept] = ~inner[stop[kept] // 2]
    pairs = pd.DataFrame({"a": begin[kept], "b": stop[kept]})

    # a small angle between two streets needs a farther cut
    angle = np.empty(2 * n)
    angle[ends["key"].to_numpy()] = ends["angle"].to_numpy()
    half = np.repeat(table["half"].to_numpy(), 2)
    i, j = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    turn = (angle[j] - angle[i]) % (2 * np.pi)
    xy = np.r_[
        shapely.get_coordinates(shapely.get_point(lines, 0)),
        shapely.get_coordinates(shapely.get_point(lines, -1)),
    ]
    nodes_xy = np.empty((len(nodes), 2))
    nodes_xy[codes] = xy
    node = codes[np.r_[np.arange(n), np.arange(n) + n]].reshape(2, n).T.ravel()
    # streets of the same node only, not across a group
    small = (turn > 0.02) & (turn < np.pi / 2) & (i // 2 != j // 2)
    small &= node[i] == node[j]
    i, j, turn = i[small], j[small], turn[small]
    clear = np.zeros(2 * n)
    np.maximum.at(clear, i, (half[j] + half[i] * np.cos(turn)) / np.sin(turn))
    np.maximum.at(clear, j, (half[i] + half[j] * np.cos(turn)) / np.sin(turn))
    clear = np.minimum(clear, options.acute).reshape(n, 2).T
    cut = np.where(cut > 0, np.maximum.reduce([cut, clear, reach]), 0)
    cut = _aligned(lines, cut, pairs, angle, node, nodes_xy, options)
    # keep a part of each street
    total = cut.sum(axis=0)
    room = np.maximum(size - options.rest, size / 2)
    cut = cut * np.minimum(1, room / np.maximum(total, 1e-9))
    if known is not None:
        known = known.reindex(range(n))
        cut = np.stack([known["start"], size - known["end"]])
        cut = np.maximum(np.nan_to_num(cut), 0)

    number = np.where(junction, group[codes], -1).reshape(2, n)
    table = table.assign(
        cut_0=cut[0], cut_1=cut[1], inner=inner, group_0=number[0], group_1=number[1]
    )
    return table, pairs


def _aligned(lines, cut, pairs, angle, node, nodes_xy, options) -> np.ndarray:
    """Cut two close streets leaving a group side by side at the same place, so
    that the edge of the junction goes straight across both"""
    i, j = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    turn = (angle[j] - angle[i]) % (2 * np.pi)
    kept = ((turn < np.radians(SIDE)) | (turn > 2 * np.pi - 0.1)) & (i // 2 != j // 2)
    apart = np.hypot(*(nodes_xy[node[i]] - nodes_xy[node[j]]).T)
    kept &= (apart > 0.1) & (apart < CLOSE)
    i, j = i[kept], j[kept]
    ahead = np.stack(
        [np.cos(angle[i]) + np.cos(angle[j]), np.sin(angle[i]) + np.sin(angle[j])], 1
    )
    ahead /= np.hypot(*ahead.T)[:, None]
    length = shapely.length(lines)
    reach = []
    for key in (i, j):
        street, end = key // 2, key % 2
        at = np.where(end == 1, length[street] - cut[end, street], cut[end, street])
        point = shapely.line_interpolate_point(lines[street], at)
        reach.append((shapely.get_coordinates(point) * ahead).sum(axis=1))
    res = cut.copy()
    for key, own, other in ((i, reach[0], reach[1]), (j, reach[1], reach[0])):
        along = np.maximum(
            np.cos(angle[key]) * ahead[:, 0] + np.sin(angle[key]) * ahead[:, 1], 0.5
        )
        more = cut[key % 2, key // 2] + np.maximum(other - own, 0) / along
        more = np.where(cut[key % 2, key // 2] > 0, np.minimum(more, options.acute), 0)
        np.maximum.at(res, (key % 2, key // 2), more)
    return res


def junction_polygons(
    lines: np.ndarray,
    table: pd.DataFrame,
    pairs: pd.DataFrame,
    ends: pd.DataFrame,
    solid: np.ndarray,
    streets: np.ndarray,
    options: JunctionOptions,
) -> tuple[np.ndarray, np.ndarray]:
    """Number of ends of streets and polygon of the junctions, from the ends of the
    streets (row number in lines as arc) and without the solid obstacles nor the
    streets. A group cut by a street gives several junctions"""
    n = len(lines)
    size = shapely.length(lines)
    half = table["half"].to_numpy()
    inner = table["inner"].to_numpy()
    number = table[["group_0", "group_1"]].to_numpy()
    cut = table[["cut_0", "cut_1"]].to_numpy()

    owner, pieces = [], []
    # carriageways inside the junction
    for end in (0, 1):
        rows = np.flatnonzero((number[:, end] >= 0) & ~inner & (cut[:, end] > 0))
        low = size[rows] - cut[rows, 1] if end else np.zeros(len(rows))
        high = size[rows] if end else cut[rows, 0]
        part = gh.line_substrings(
            gpd.GeoSeries(lines[rows]), low, high, normalized=False
        )
        owner.append(number[rows, end])
        pieces.append(shapely.buffer(part.to_numpy(), half[rows], cap_style="flat"))
        tip = shapely.get_point(lines[rows], -1 if end else 0)
        owner.append(number[rows, end])
        pieces.append(shapely.buffer(tip, half[rows]))
    rows = np.flatnonzero(inner)
    owner.append(number[rows, 0])
    pieces.append(shapely.buffer(lines[rows], half[rows]))

    # between two following streets, up to the line between their facades
    points = np.full((2 * n, 2, 4), np.nan)
    wall = np.zeros((2 * n, 2), dtype=bool)
    left = ends["left"].to_numpy(dtype=int)
    points[ends["end"].to_numpy(), left] = ends[["x", "y", "fx", "fy"]].to_numpy()
    wall[ends["end"].to_numpy(), left] = ends["wall"].to_numpy()
    i, j = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    first, second = points[i, 1], points[j, 0]
    # a side without facade, often looking down the crossing street, goes to the
    # usual facades of a street built on both sides; a facade across a side
    # without one is limited to the usual facades, or to the carriageway
    single = wall[i, 1] != wall[j, 0]
    usual = np.fmax(table["wall"].to_numpy(), half)
    built = np.fmax(table["built"].to_numpy(), half)
    for side, key, own in ((first, i, wall[i, 1]), (second, j, wall[j, 0])):
        away = side[:, 2:] - side[:, :2]
        far = np.maximum(np.hypot(*away.T), 1e-9)
        ratio = usual[key // 2] / far
        walled = np.where(single, np.minimum(ratio, 1), 1)
        # never short of the street itself, as with bike lanes far from the road
        ratio = np.where(own, walled, np.maximum(built[key // 2] / far, 1))
        side[:, 2:] = side[:, :2] + away * ratio[:, None]
    link = np.hypot(*(first[:, 2:] - second[:, 2:]).T)
    kept = link <= options.corner
    corners = np.concatenate([first[kept], second[kept]], axis=1).reshape(-1, 4, 2)
    owner.append(number[i[kept] // 2, i[kept] % 2])
    pieces.append(shapely.convex_hull(shapely.multipoints(corners)))

    owner, pieces = np.concatenate(owner), np.concatenate(pieces)
    flat = (shapely.get_type_id(pieces) == 3) & (owner >= 0)
    groups, local = np.unique(owner[flat], return_inverse=True)
    polygons = _carve(union(pieces[flat], local, len(groups)), [solid, streets])

    # the nodes of the groups, once for each end of a street
    nodes = np.r_[shapely.get_point(lines, 0), shapely.get_point(lines, -1)]
    group = number.T.ravel()
    kept = np.isin(group, groups)
    return _around_nodes(polygons, nodes[kept], np.searchsorted(groups, group[kept]))


def merge_overlaps(
    polygons: np.ndarray, smallest: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Group of each polygon and polygon of each group, the groups joining the
    polygons that share more than smallest m²"""
    i, j = shapely.STRtree(polygons).query(polygons, predicate="intersects")
    i, j = i[i < j], j[i < j]
    shared = shapely.area(shapely.intersection(polygons[i], polygons[j])) > smallest
    group = components(i[shared], j[shared], len(polygons))
    keys, local = np.unique(group, return_inverse=True)
    kept = ~shapely.is_missing(polygons)
    return local, union(polygons[kept], local[kept], len(keys))


def _around_nodes(
    polygons: np.ndarray, nodes: np.ndarray, group: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Number of nodes and polygon of the junctions: the largest part of the polygon
    of each group, and its other parts that have a node"""
    parts, index = shapely.get_parts(polygons, return_index=True)
    order = np.lexsort((-shapely.area(parts), index))
    parts, index = parts[order], index[order]
    keys, first = np.unique(index, return_index=True)
    largest = np.full(len(polygons), -1)
    largest[keys] = first
    # the nodes out of the parts, as under a building, go with the largest one
    part = largest[group]
    i, j = shapely.STRtree(parts).query(nodes, predicate="intersects")
    own = index[j] == group[i]
    part[i[own]] = j[own]
    count = np.bincount(part[part >= 0], minlength=len(parts))
    kept = count > 0
    kept[first] = True
    return count[kept], parts[kept]


def _carve(polygons: np.ndarray, layers: list) -> np.ndarray:
    """Polygons with small gaps and holes filled, without the layers"""
    for distance in (1.0, -1.0):
        polygons = gh.in_threads(
            shapely.buffer,
            polygons,
            distance,
            join_style="mitre",
            mitre_limit=2,
            threads=THREADS,
        )
    polygons = without_holes(polygons)
    for layer in layers:
        polygons = without(polygons, layer)
    return polygons
