"""Limits of the sides of the streets as straight segments, parallel to the axis or
slanted, joined by redents at right angles, and the tables of their parts.

A part of a side is flat, or has a ``slope``: how much its width grows along the
street, by unit of its positions. Its ``value`` is the width in its middle."""

import numpy as np
import pandas as pd

# widest limit, and difference under which two widths are the same, in metres
WIDEST, SAME = 45.0, 0.5
# cost of a segment more, and of a slanted one rather than flat, in m³: squares of the
# distances between the limits and the segments, along the street
SEGMENT, SLANTED = 5.0, 5.0
# shortest segment, in metres, twice this length when it is slanted, and its cost under
SHORTEST, SHORT = 3.0, 20.0
# steepest slant, 1 for 45 degrees
STEEPEST = 1.0
# rays of the longest segment, and values computed at once, to bound the memory
LONGEST, CELLS = 200, 1_000_000
# largest ground swept between two rays, in metres, outside of a bend
SWEPT = 8.0


def swept(
    origin: np.ndarray, normal: np.ndarray, limit: np.ndarray, group: np.ndarray
) -> np.ndarray:
    """Length of the usual limit of the side seen by each ray, in metres: more than on
    the axis outside of a bend, less inside of it"""
    usual = pd.Series(limit).groupby(group).transform("median").to_numpy()
    point = origin + usual[:, None] * normal
    along = np.stack([-normal[1:, 1], normal[1:, 0]], axis=1)
    way = np.where((np.diff(origin, axis=0) * along).sum(axis=1) >= 0, 1, -1)
    ahead = (np.diff(point, axis=0) * along).sum(axis=1) * way
    ahead = np.where(group[1:] == group[:-1], np.clip(ahead, 0, SWEPT), 0)
    return (np.r_[ahead, 0] + np.r_[0, ahead]) / 2


def _best_segments(
    limit: np.ndarray,
    weight: np.ndarray,
    position: np.ndarray,
    count: np.ndarray,
) -> pd.DataFrame:
    """The segments closest to the limits for their number, by dynamic programming:
    the best ones up to a ray are the best ones up to an earlier one, and a segment
    between them. One line by row, filled up to count, the longest first. Returns
    the ``line``, first ray, ray after the last one, and the middle, the width there,
    the slope and the weight of each segment"""
    lines, longest = limit.shape
    sums = np.zeros((6, lines, longest + 1))
    terms = (1, position, limit, position**2, position * limit, limit**2)
    for total, term in zip(sums, terms, strict=True):
        np.cumsum(weight * term, axis=1, out=total[:, 1:])
    cost = np.full((lines, longest + 1), np.inf)
    cost[:, 0] = 0
    start = np.zeros((lines, longest + 1), dtype=int)
    # lines not finished at each ray
    active = np.searchsorted(-count, -np.arange(longest), "left")

    def fitted(now, before):
        """Width in the middle, slope, and errors of a flat and of a slanted segment"""
        size, x, y, xx, xy, yy = now - before
        x, y = x / size, y / size
        xx, yy = xx - size * x * x, np.maximum(yy - size * y * y, 0)
        xy = xy - size * x * y
        slope = np.divide(xy, xx, out=np.zeros_like(xy), where=xx > 1e-6)
        slant = np.maximum(yy - slope * xy, 0) + SLANTED
        slant[(np.abs(slope) > STEEPEST) | (size < 2 * SHORTEST)] = np.inf
        return size, x, y, slope, yy, slant

    for stop, used in enumerate(active, 1):
        first = max(stop - LONGEST, 0)
        now, before = sums[:, :used, stop, None], sums[:, :used, first:stop]
        size, _, _, _, flat, slant = fitted(now, before)
        total = np.minimum(flat, slant) + SEGMENT + cost[:used, first:stop]
        short = size < SHORTEST
        if first == 0:
            # a whole side may be short
            short[:, 0] &= count[:used] != stop
        total[short] += SHORT
        best = total.argmin(axis=1)
        cost[:used, stop] = total[np.arange(used), best]
        start[:used, stop] = first + best

    # back from the end of each line
    line, stop, found = np.arange(lines), count.copy(), []
    while len(line):
        first = start[line, stop]
        size, x, y, slope, flat, slant = fitted(
            sums[:, line, stop], sums[:, line, first]
        )
        slope = np.where(slant < flat, slope, 0.0)
        found.append(np.column_stack([line, first, stop, x, y, slope, size]))
        line, stop = line[first > 0], first[first > 0]
    names = ["line", "first", "stop", "middle", "value", "slope", "size"]
    res = pd.DataFrame(np.concatenate(found), columns=names)
    return res.astype({"line": int, "first": int, "stop": int})


def _segments(
    limit: np.ndarray,
    weight: np.ndarray,
    position: np.ndarray,
    first: np.ndarray,
) -> pd.DataFrame:
    """_best_segments of the sides that start at the rays first, by groups of sides of
    about the same length, in their order: ``first`` and ``stop`` are rows of limit"""
    count = np.diff(np.r_[first, len(limit)])
    order = np.argsort(-count, kind="stable")
    res, begin = [], 0
    while begin < len(order):
        longest = count[order[begin]]
        rows = order[begin : begin + max(CELLS // longest, 1)]
        begin += len(rows)
        place = first[rows, None] + np.arange(longest)
        inside = np.arange(longest) < count[rows, None]
        place = np.where(inside, place, 0)
        table = _best_segments(
            np.where(inside, limit[place], 0.0),
            np.where(inside, weight[place], 0.0),
            np.where(inside, position[place] - position[first[rows], None], 0.0),
            count[rows],
        )
        origin = first[rows[table["line"]]]
        table[["first", "stop"]] += origin[:, None]
        table["middle"] += position[origin]
        res.append(table.assign(line=rows[table["line"]]))
    return pd.concat(res).sort_values("first", ignore_index=True)


def straight_limits(
    limit: np.ndarray,
    group: np.ndarray,
    position: np.ndarray,
    weight: np.ndarray,
    mini: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Limits of some sides as straight segments, parallel to the axis or slanted.

    Parameters
    ----------
    limit : numpy.ndarray
        Distance of the limit on each ray, in metres.
    group, position : numpy.ndarray
        Side of each ray, and its position along it: the rays of a side follow each
        other.
    weight : numpy.ndarray
        Length of the side seen by each ray, see swept.
    mini : numpy.ndarray
        Minimum width of the side, the same on all its rays: a width close to it is the
        minimum.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The width of the segment on each ray, and the number of this segment.
    """
    if not len(limit):
        return limit.copy(), np.array([], dtype=int)
    limit = np.minimum(limit, WIDEST)
    new = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    table = _segments(limit, np.maximum(weight, 1e-6), position, new)

    # a flat part longer than the longest segment is a single one
    flat = table["slope"].eq(0)
    same = flat & flat.shift(fill_value=False) & table["line"].eq(table["line"].shift())
    same &= table["value"].diff().abs() < SAME
    table["value"] *= table["size"]
    whole = table.groupby((~same).cumsum().to_numpy()).agg(
        first=("first", "first"),
        stop=("stop", "last"),
        middle=("middle", "first"),
        slope=("slope", "first"),
        value=("value", "sum"),
        size=("size", "sum"),
    )
    first, stop = whole["first"].to_numpy(), whole["stop"].to_numpy()
    value = (whole["value"] / whole["size"]).to_numpy()
    slope, middle = whole["slope"].to_numpy(), whole["middle"].to_numpy()

    # the widths at both ends: not under the limits and the minimum, nor close to it
    low = np.minimum(mini[first], np.minimum.reduceat(limit, first))
    ends = []
    for ray in (first, stop - 1):
        end = np.maximum(
            value + slope * (position[ray] - middle), np.maximum(low, SAME)
        )
        ends.append(np.where(np.abs(end - mini[ray]) < SAME, mini[ray], end))
    part = np.repeat(np.arange(len(first)), stop - first)
    length = np.maximum(position[stop - 1] - position[first], 1e-9)
    along = (position - position[first][part]) / length[part]
    return ends[0][part] + along * (ends[1] - ends[0])[part], part


def right_angles(
    axis: np.ndarray,
    limit: np.ndarray,
    normal: np.ndarray,
    group: np.ndarray,
    part: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points of the axis, of the limits and group for side_shapes, with a point more
    at each redent, between two parts: it goes along the ray of the widest one, down to
    the narrowest. Two parts with about the same width are joined by a straight line"""
    facade = axis + limit[:, None] * normal
    change = (group[1:] == group[:-1]) & (part[1:] != part[:-1])
    change &= np.abs(np.diff(limit)) > SAME
    after = np.flatnonzero(change) + 1
    wide = np.where(limit[after - 1] > limit[after], after - 1, after)
    low = np.minimum(limit[after - 1], limit[after])
    corner = axis[wide] + low[:, None] * normal[wide]
    return (
        np.insert(axis, after, axis[wide], axis=0),
        np.insert(facade, after, corner, axis=0),
        np.insert(group, after, group[after]),
    )


def segment_intervals(limits: pd.DataFrame, cut: pd.DataFrame) -> pd.DataFrame:
    """Parts of the sides from the ``limit`` and the ``part`` of each ray, see
    straight_limits, in metres along the rows of cut (its index), from their ``begin``
    to their ``stop``"""
    if not len(limits):
        names = ["row", "side", "start", "end", "value", "slope"]
        return pd.DataFrame(columns=names, dtype=float)
    limits = limits.sort_values(["row", "side", "position"], kind="stable")
    row, side = limits["row"].to_numpy(int), limits["side"].to_numpy()
    position, value = limits["position"].to_numpy(), limits["limit"].to_numpy()
    part = limits["part"].to_numpy()
    first = np.r_[True, (row[1:] != row[:-1]) | (side[1:] != side[:-1])]
    new = np.flatnonzero(np.r_[True, part[1:] != part[:-1]] | first)
    last = np.r_[new[1:], len(part)] - 1
    # a redent is between two rays
    middle = (position[new] + position[np.maximum(new - 1, 0)]) / 2
    start = np.where(first[new], cut["begin"].reindex(row[new]).to_numpy(), middle)
    closing = np.r_[first[new][1:], True]
    end = np.where(closing, cut["stop"].reindex(row[new]), np.r_[start[1:], 0])
    size = position[last] - position[new]
    slope = np.divide(
        value[last] - value[new], size, out=np.zeros(len(new)), where=size > 0
    )
    value = value[new] + slope * ((start + end) / 2 - position[new])
    res = {"row": row[new], "side": side[new], "start": start, "end": end}
    return pd.DataFrame(res | {"value": value, "slope": slope})


def slopes(parts: pd.DataFrame) -> np.ndarray:
    """Slope of the parts of the sides, 0 for those without one"""
    if "slope" not in parts:
        return np.zeros(len(parts))
    return parts["slope"].to_numpy(float, na_value=0.0)


def highest(parts: pd.DataFrame) -> np.ndarray:
    """Width of the parts at their widest end"""
    size = (parts["end"] - parts["start"]).to_numpy(float)
    return parts["value"].to_numpy(float) + np.abs(slopes(parts)) * size / 2


def cut_parts(parts: pd.DataFrame, start, end) -> pd.DataFrame:
    """The parts from start to end, inside of what they were: the value of those with a
    slope is the one in their new middle"""
    slope = slopes(parts)
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    moved = (start + end - (parts["start"] + parts["end"]).to_numpy(float)) / 2
    value = parts["value"].to_numpy(float) + slope * moved
    return parts.assign(start=start, end=end, value=value, slope=slope)


def widths_at(
    parts: pd.DataFrame, row: np.ndarray, side: np.ndarray, position: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Width at some positions along the sides of the rows, in the closest part where
    there is none, NaN for a side without any, and place of this part in parts"""
    none = np.full(len(row), np.nan), np.full(len(row), -1)
    if not len(parts) or not len(row):
        return none
    start, end = (parts[x].to_numpy(float) for x in ("start", "end"))
    owner = parts["row"].to_numpy(int) * 2 + (parts["side"].to_numpy(int) == 1)
    asked = row * 2 + (side == 1)
    # a single increasing key
    size = max(end.max(), position.max()) + 1
    order = np.argsort(owner * size + start, kind="stable")
    key = (owner * size + start)[order]
    found = np.searchsorted(key, asked * size + position, "right") - 1
    before, after = (
        order[np.maximum(found, 0)],
        order[np.minimum(found + 1, len(key) - 1)],
    )
    found = np.where((owner[before] == asked) & (found >= 0), before, after)
    at = np.clip(position, start[found], end[found]) - (start[found] + end[found]) / 2
    value = parts["value"].to_numpy(float)[found] + slopes(parts)[found] * at
    mine = owner[found] == asked
    return np.where(mine, value, np.nan), np.where(mine, found, -1)
