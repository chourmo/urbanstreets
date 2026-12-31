"""Limits of the sides of the streets as steps parallel to the axis, joined at right
angles, and the way they are kept in the columns of the streets."""

from itertools import pairwise

import numpy as np
import pandas as pd

# distance between two widths of a step, and widest one, in metres
RESOLUTION, WIDEST = 0.5, 45.0
# cost of a redent, in m² between the steps and the limits
REDENT = 5.0
# cost of a step beyond the limit, against 1 for a step before it: of two widths as
# good as each other, the closest to the axis
BEYOND = 1.01
# rest of a division above which a width is rounded up
ROUND_UP = 0.8
# shortest step, smallest redent and shortest recess or projection, in metres
SHORTEST, SMALLEST, NOTCH = 3.0, 1.0, 6.0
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


def _best_steps(
    limit: np.ndarray, weight: np.ndarray, first: np.ndarray, count: np.ndarray
) -> np.ndarray:
    """The steps with the smallest area to the limits plus REDENT for each redent,
    over all the possible ones: by dynamic programming along the lines, on all of
    their widths. The lines are together in arrays, and leave them at their end:
    count is sorted, the longest first"""
    levels = np.arange(RESOLUTION, WIDEST + RESOLUTION, RESOLUTION)
    longest, lines = count[0], len(count)
    # lines not finished at each rank
    active = np.searchsorted(-count, -np.arange(longest), "left")
    cost = np.zeros((lines, len(levels)))
    away, beyond = np.empty_like(cost), np.empty_like(cost)
    row = np.arange(lines)
    best, jumped = [], []
    for i, size in enumerate(active):
        now, a, b = cost[:size], away[:size], beyond[:size]
        level = now.argmin(axis=1)
        moved = now[row[:size], level][:, None] + REDENT
        best.append(level)
        jumped.append(now > moved)
        np.minimum(now, moved, out=now)
        at = first[:size] + i
        np.subtract(levels, limit[at, None], out=a)
        np.multiply(a, BEYOND, out=b)
        np.negative(a, out=a)
        np.maximum(a, b, out=a)
        a *= weight[at, None]
        now += a
    # back from the best width at the end
    level = cost.argmin(axis=1)
    res = np.empty(len(limit))
    for i in range(longest - 1, -1, -1):
        size = active[i]
        now = level[:size]
        res[first[:size] + i] = levels[now]
        level[:size] = np.where(jumped[i][row[:size], now], best[i], now)
    return res


def _width(limit: np.ndarray, weight: np.ndarray) -> float:
    """Width of a step: the weighted median of its limits, rather rounded down"""
    order = np.argsort(limit)
    total = np.cumsum(np.maximum(weight[order], 1e-6))
    middle = np.searchsorted(total, total[-1] / (1 + BEYOND))
    value = limit[order][min(middle, len(limit) - 1)]
    return max(np.floor(value / RESOLUTION + 1 - ROUND_UP), 1) * RESOLUTION


def _tidy(
    steps: list[list], limit: np.ndarray, weight: np.ndarray, position: list[float]
) -> list[list]:
    """Steps [first ray, ray after the last one, width] of a side without the short
    ones, the small redents and the short notches"""

    def size(step):
        return position[step[1] - 1] - position[step[0]]

    def median(*parts):
        rows = np.concatenate([np.arange(x[0], x[1]) for x in parts])
        return _width(limit[rows], weight[rows])

    while len(steps) > 1:
        sizes = [size(x) for x in steps]
        short = sizes.index(min(sizes))
        if sizes[short] < SHORTEST:
            # to the narrowest neighbour
            near = [i for i in (short - 1, short + 1) if 0 <= i < len(steps)]
            near = min(near, key=lambda i: steps[i][2])
            i = min(short, near)
            joined = [steps[i][0], steps[i + 1][1], steps[near][2]]
            steps[i : i + 2] = [joined]
            continue
        gaps = [abs(b[2] - a[2]) for a, b in pairwise(steps)]
        i = gaps.index(min(gaps))
        if gaps[i] < SMALLEST:
            joined = [steps[i][0], steps[i + 1][1], median(*steps[i : i + 2])]
            steps[i : i + 2] = [joined]
            continue
        notches = [
            i
            for i in range(1, len(steps) - 1)
            if sizes[i] < NOTCH and abs(steps[i - 1][2] - steps[i + 1][2]) < SMALLEST
        ]
        if not notches:
            break
        i = min(notches, key=lambda i: sizes[i])
        around = steps[i - 1], steps[i + 1]
        steps[i - 1 : i + 2] = [[around[0][0], around[1][1], median(*around)]]
    return steps


def step_limits(
    limit: np.ndarray,
    group: np.ndarray,
    position: np.ndarray,
    weight: np.ndarray,
    mini: np.ndarray,
) -> np.ndarray:
    """Limits of some sides as steps parallel to the axis.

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
        Minimum width of the side, the same on all its rays: a step close to it is at
        the minimum.

    Returns
    -------
    numpy.ndarray
        The width of the step of each ray.
    """
    if not len(limit):
        return limit.copy()
    first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    count = np.diff(np.r_[first, len(group)])
    order = np.argsort(-count, kind="stable")
    res = _best_steps(limit, weight, first[order], count[order])
    # the sides with redents, one by one: each change depends on the previous ones
    change = np.flatnonzero((group[1:] == group[:-1]) & (np.diff(res) != 0)) + 1
    side = np.searchsorted(first, change, "right") - 1
    numbers, starts = np.unique(side, return_index=True)
    places = position.tolist()
    for number, part in zip(numbers, np.split(change, starts)[1:], strict=True):
        begin, end = first[number], first[number] + count[number]
        cuts = [int(begin), *part.tolist(), int(end)]
        widths = res[cuts[:-1]].tolist()
        steps = [list(x) for x in zip(cuts[:-1], cuts[1:], widths, strict=True)]
        for a, b, width in _tidy(steps, limit, weight, places):
            res[a:b] = width
    return np.where(np.abs(res - mini) < RESOLUTION, mini, res)


def right_angles(
    axis: np.ndarray, limit: np.ndarray, normal: np.ndarray, group: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points of the axis, of the limits and group for side_shapes, with a point more
    at each redent: it goes along the ray of the widest step, down to the narrowest"""
    facade = axis + limit[:, None] * normal
    change = (group[1:] == group[:-1]) & (np.abs(np.diff(limit)) > 0.05)
    after = np.flatnonzero(change) + 1
    wide = np.where(limit[after - 1] > limit[after], after - 1, after)
    low = np.minimum(limit[after - 1], limit[after])
    corner = axis[wide] + low[:, None] * normal[wide]
    return (
        np.insert(axis, after, axis[wide], axis=0),
        np.insert(facade, after, corner, axis=0),
        np.insert(group, after, group[after]),
    )


def step_intervals(limits: pd.DataFrame, cut: pd.DataFrame) -> pd.DataFrame:
    """Parts of the sides with the same limit, in metres along the rows of cut (its
    index), from their ``begin`` to their ``stop``"""
    limits = limits.sort_values(["row", "side", "position"], kind="stable")
    row, side = limits["row"].to_numpy(int), limits["side"].to_numpy()
    position, value = limits["position"].to_numpy(), limits["limit"].to_numpy()
    first = np.r_[True, (row[1:] != row[:-1]) | (side[1:] != side[:-1])]
    new = np.flatnonzero(np.r_[True, value[1:] != value[:-1]] | first)
    # a redent is between two rays
    middle = (position[new] + position[np.maximum(new - 1, 0)]) / 2
    start = np.where(first[new], cut["begin"].reindex(row[new]).to_numpy(), middle)
    last = np.r_[first[new][1:], True]
    end = np.where(last, cut["stop"].reindex(row[new]), np.r_[start[1:], 0])
    res = {"row": row[new], "side": side[new], "start": start, "end": end}
    return pd.DataFrame(res | {"value": value[new]})
