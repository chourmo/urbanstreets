"""Streets followed by the lines of transit, ways between their stops, and the use of
the streets by transit."""

import logging
from dataclasses import dataclass

import geometryhelpers as gh
import geopandas as gpd
import listandstruct as ls
import numpy as np
import pandas as pd
import pandasgraph as pg
import shapely

logger = logging.getLogger(__name__)

# parts of lines matched at once: bounds the memory
BATCH = 20_000
# positions on a street where its distance to a line is measured
SAMPLES = np.linspace(0.1, 0.9, 5)
# cost of a part of a line without way, and of each of its meters
HOLE, HOLE_METER = 300.0, 20.0
# the cost of all the links of the graph has this added: none is zero
LEAST = 0.01
# a line this much shorter on the streets lost a loop, in meters and as a part
SHORTER, SHORTER_PART = 100.0, 0.03
# its parts are then cut at this length, in meters
CUT = 150.0
# the streets near the stops without way are searched this much farther
STOP_FACTOR = 4
# a street followed over less than this is only touched, in meters
TOUCHED = 1.0
# cost of a part of a line without street: higher than any route
GAP = 1e5
# length of street that gives its direction at a node, in meters
TURN_LENGTH = 5.0
# grid of the points that choose the streets around the stops, in meters
STOP_GRID = 500.0
# farther than this from the stops, the ways only follow the main roads, in meters
LOCAL = 2000.0
# two stops of a street closer than this are at the same place, in meters
SAME_STOP = 20.0
# a stop closer than this to its street has no side, in meters
ON_STREET = 2.0
# speeds that give the time of the longest way between two stops, and of the first
# search, in m/s
SLOW, FAST = 25 / 3.6, 60 / 3.6
# a stop can be a little before the previous one in the same street, in meters
BACKWARD = 20.0

DAYS = {
    "monday": "lundi",
    "tuesday": "mardi",
    "wednesday": "mercredi",
    "thursday": "jeudi",
    "friday": "vendredi",
    "saturday": "samedi",
    "sunday": "dimanche",
}


@dataclass(frozen=True)
class LineMatchOptions:
    """Settings of the match of lines to the streets.

    Parameters
    ----------
    max_distance : float, default 40
        Farthest street followed from a line, in metres.
    far_distance : float, default 500
        The same for the parts of a line without way closer to it.
    stop_distance : float, default 25
        Farthest street from a stop, in metres.
    precision : float, default 5
        A street this far from the line costs twice its length, in metres.
    stop_cost : float, default 3
        Length as unlikely as a stop one metre farther from its street, in metres.
    u_turn : float, default 200
        Length added for a turn back at a stop, in metres.
    wrong_way : float, optional, default 7
        Lengths added to the one of a street followed against its direction: the
        lanes of the buses against the traffic are not all known. None forbids it.
    """

    max_distance: float = 40.0
    far_distance: float = 500.0
    stop_distance: float = 25.0
    precision: float = 5.0
    stop_cost: float = 3.0
    u_turn: float = 200.0
    wrong_way: float | None = 7.0


@dataclass(frozen=True)
class StopRouteOptions:
    """Settings of the ways between stops.

    Parameters
    ----------
    max_distance : float, default 60
        Farthest street from a stop, in metres.
    max_streets : int, default 6
        Number of streets compared for each stop, the nearest ones.
    distance_cost : float, default 3
        Seconds of travel as unlikely as a stop one metre farther from its street.
    left_cost : float, default 10
        Seconds added for a stop on the left of the traffic, more than 2 m from the
        street.
    detour : float, default 2.5
        Longest way between two stops, as a part of the straight line.
    detour_length : float, default 600
        Length added to this longest way, in metres.
    u_turn : float, default 120
        Seconds added for a turn back on the same street.
    max_rail_turn : float, default 100
        On the railways, a larger angle between two tracks is a turn back too, in
        degrees.
    """

    max_distance: float = 60.0
    max_streets: int = 6
    distance_cost: float = 3.0
    left_cost: float = 10.0
    detour: float = 2.5
    detour_length: float = 600.0
    u_turn: float = 120.0
    max_rail_turn: float = 100.0


def _single_lines(lines: gpd.GeoSeries, crs) -> np.ndarray:
    """The lines in one part, in 2D and in crs, None without length"""
    if not isinstance(lines, (gpd.GeoSeries, gpd.GeoDataFrame)):
        raise TypeError("lines must be a GeoSeries or a GeoDataFrame")
    if lines.crs is None:
        raise ValueError("lines must have a CRS")
    geoms = shapely.force_2d(lines.geometry.to_crs(crs).to_numpy())
    types = shapely.get_type_id(geoms)
    if not np.isin(types, [-1, 1, 5]).all():
        raise ValueError("lines must be LineString or MultiLineString")
    result = np.full(len(geoms), None, dtype=object)
    valid = np.flatnonzero((types >= 0) & (shapely.length(geoms) > 0))
    # the parts of a line are joined, in their order
    coords, owner = shapely.get_coordinates(geoms[valid], return_index=True)
    result[valid] = shapely.linestrings(coords, indices=owner)
    return result


def _ranks(count: np.ndarray) -> np.ndarray:
    """0, 1, 2... in each group of count items"""
    return np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)


def _join_dead_ends(geoms, source, target) -> tuple[np.ndarray, np.ndarray]:
    """Source and target with one node for the dead ends at the same place: some
    streets touch with another node, at another altitude"""
    ends = np.r_[shapely.get_point(geoms, 0), shapely.get_point(geoms, -1)]
    table = pd.DataFrame(shapely.get_coordinates(ends).round(1), columns=["x", "y"])
    table["node"] = np.r_[source, target]
    table = table[table.groupby("node")["node"].transform("size") == 1]
    joined = table.groupby(["x", "y"])["node"].transform("min")
    new = pd.Series(joined.to_numpy(), index=table["node"])

    def change(nodes):
        at = new.index.get_indexer(nodes)
        return np.where(at >= 0, new.to_numpy()[at], nodes) if len(new) else nodes

    return change(source), change(target)


def _direction(geoms: np.ndarray, end: bool) -> pd.Series:
    """Bearing of each line at its start, or at its end"""
    length = shapely.length(geoms)
    start = np.maximum(length - TURN_LENGTH, 0) if end else 0.0
    stop = length if end else np.minimum(TURN_LENGTH, length)
    way = gh.line_vectors(gpd.GeoSeries(geoms), start=start, end=stop)
    return gh.bearing(way["dx"], way["dy"])


class _Network:
    """Directed arcs of the streets of a mode, and the graph that goes from arc to
    arc: the arc i is the street i along its geometry, n + i against it. costs are
    those of the arcs, their length if None."""

    def __init__(
        self, geoms, source, target, forward, backward, rail, options, costs=None
    ):
        n = len(geoms)
        self.lines = gpd.GeoSeries(geoms)
        self.length = shapely.length(geoms)
        self.open = np.r_[forward, backward]
        source, target = _join_dead_ends(geoms, source, target)
        arcs = pd.DataFrame(
            {"source": np.r_[source, target], "target": np.r_[target, source]}
        )[self.open]
        links = pg.arc_links(arcs["source"], arcs["target"])
        first, then = links["arc"].to_numpy(), links["next"].to_numpy()
        back = first % n == then % n
        if rail:
            both = np.r_[geoms, shapely.reverse(geoms)]
            turn = gh.angle_diff(
                _direction(both[first], True), _direction(both[then], False)
            )
            back |= np.asarray(turn, dtype=float) > options.max_rail_turn
        if costs is None:
            costs = np.r_[self.length, self.length]
        self.graph = pg.ArcGraph(
            pd.Series(costs)[self.open],
            links.assign(penalty=np.where(back, options.u_turn, 0.0)),
        )

    def candidates(self, points: np.ndarray, options) -> pd.DataFrame:
        """Arcs close to each point, in the directions open to the mode, with the
        distance and the side of the point (1 on the left of the arc, -1 right)"""
        n = len(self.lines)
        near = gh.nearby_lines(
            gpd.GeoSeries(points),
            self.lines,
            options.max_distance,
            max_lines=options.max_streets,
        )
        street = near["line"].to_numpy(dtype=np.int64)
        position = near["position"].to_numpy() / self.length[street]
        position = np.clip(position, 0, 1)
        distance, side = near["distance"].to_numpy(), near["side"].to_numpy()
        both = pd.DataFrame(
            {
                "row": np.r_[near.index, near.index],
                "arc": np.r_[street, n + street],
                "position": np.r_[position, 1 - position],
                "distance": np.r_[distance, distance],
                "side": np.r_[side, -side],
            }
        )
        return both[self.open[both["arc"].to_numpy()]].reset_index(drop=True)


class _Roads:
    """Streets open to a mode, with the nodes numbered from 0, and the cost of
    each direction"""

    def __init__(self, geoms, source, target, forward, backward, options):
        self.lines = geoms
        self.length = shapely.length(geoms)
        source, target = _join_dead_ends(geoms, source, target)
        number, nodes = pd.factorize(np.r_[source, target])
        self.source, self.target = np.split(number.astype(np.int64), 2)
        self.nodes = len(nodes)
        self.points = np.empty(len(nodes), dtype=object)
        self.points[self.source] = shapely.get_point(geoms, 0)
        self.points[self.target] = shapely.get_point(geoms, -1)
        self.open = np.r_[forward, backward]
        self.wrong = np.where(self.open, 0.0, options.wrong_way or 0.0)
        never = options.wrong_way is None
        self.closed = np.where(~self.open & never, np.inf, 0.0)
        self.tree = shapely.STRtree(geoms)
        self.samples = shapely.line_interpolate_point(
            geoms[:, None], SAMPLES[None, :], normalized=True
        )
        self.options = options

    def cost(self, arc, distance, length) -> np.ndarray:
        """Cost of a length of each arc, at a distance from the line, infinite for a
        closed arc even if the length is zero"""
        meter = 1 + distance / self.options.precision + self.wrong[arc]
        return length * meter + self.closed[arc]

    def near(self, parts: np.ndarray, far: np.ndarray) -> tuple:
        """Number of the part, street, and mean distance between them, for the streets
        close to each part of a line. far tells the parts that need a wide search."""
        o = self.options
        # many lines share the same parts: each one is compared once
        same = pd.factorize(pd.Series(shapely.to_wkb(parts)))[0] * 2 + far
        _, first, number = np.unique(same, return_index=True, return_inverse=True)
        single = parts[first]
        part, street = self.tree.query(
            single,
            predicate="dwithin",
            distance=np.where(far[first], o.far_distance, o.max_distance),
        )
        points = self.samples[street]
        distance = shapely.distance(points, single[part][:, None])
        # a street goes on after the end of the part: only what is beside it counts
        ends = [shapely.get_point(single, k)[part][:, None] for k in (0, -1)]
        beside = np.ones(distance.shape, dtype=bool)
        for end in ends:
            beside &= distance < shapely.distance(points, end) - 1e-6
        count = beside.sum(axis=1)
        mean = (distance * beside).sum(axis=1) / np.maximum(count, 1)
        distance = np.where(count > 0, mean, distance.min(axis=1))

        # back to all the parts
        order = np.argsort(part, kind="stable")
        street, distance = street[order], distance[order]
        size = np.bincount(part, minlength=len(single))
        start = (np.cumsum(size) - size)[number]
        size = size[number]
        row = np.repeat(start, size) + _ranks(size)
        return np.repeat(np.arange(len(parts)), size), street[row], distance[row]


class _Links:
    """Links of the graph, each with its cost, its arc (-1 without, -2 for a hole) and
    the part of the arc followed"""

    def __init__(self):
        self.parts = []

    def add(self, source, target, cost, arc=-1, start=0.0, end=1.0) -> None:
        self.parts.append(np.broadcast_arrays(source, target, cost, arc, start, end))

    def ways(self, sources: np.ndarray, targets: np.ndarray) -> pd.DataFrame:
        """Links of the way of lowest cost from each source to its target, in their
        order. The sources are in separate graphs: one search finds all the ways."""
        source, target, cost, arc, start, end = (
            np.concatenate(column) for column in zip(*self.parts, strict=True)
        )
        self.parts = []
        links = pd.DataFrame({"source": source, "target": target, "cost": cost + LEAST})
        ends = pd.DataFrame({"source": sources, "target": targets})
        ways = pg.lowest_cost_ways(links, ends)
        link = ways.pop("link").to_numpy()
        return ways.rename(columns={"way": "line"}).assign(
            arc=arc[link],
            start=start[link],
            end=end[link],
            source=source[link],
            target=target[link],
        )


def _follow(roads: _Roads, parts, line, near, far) -> tuple[pd.DataFrame, np.ndarray]:
    """Arcs followed by each line, 0, 1, 2... given by its parts from stop to stop, and
    the parts with a hole.

    Each part has its own copy of the streets near it. The lines go from the copy of a
    part to the next one at the stop between them, on one of the streets close to it,
    in one direction. As in a hidden Markov model whose states are these streets, all
    the stops of a line are placed together, by the way of lowest cost from its first
    stop to its last one."""
    o, n = roads.options, len(roads.lines)
    links = _Links()
    count = np.bincount(line)
    last = np.cumsum(count) - 1
    first = last - count + 1
    size = roads.nodes + 1

    def node(part, number):
        return part * size + number

    # the streets of each part
    part, street, distance = near
    for arc, a, b in (
        (street, roads.source, roads.target),
        (street + n, roads.target, roads.source),
    ):
        cost = roads.cost(arc, distance, roads.length[street])
        links.add(node(part, a[street]), node(part, b[street]), cost, arc)
    inside = np.unique(np.r_[links.parts[0][0], links.parts[0][1]])

    # the stops: one before each part, one after the last part of each line
    stop = np.arange(len(parts)) + line
    points = np.empty(len(parts) + len(count), dtype=object)
    points[stop] = shapely.get_point(parts, 0)
    points[stop[last] + 1] = shapely.get_point(parts[last], -1)
    after, before = np.full((2, len(points)), -1)
    after[stop] = before[stop + 1] = np.arange(len(parts))
    alone = np.zeros(len(points), dtype=bool)
    alone[stop[far]] = alone[stop[far] + 1] = True
    at, road = roads.tree.query(
        points,
        predicate="dwithin",
        distance=np.where(alone, STOP_FACTOR, 1) * o.stop_distance,
    )
    aside = shapely.distance(roads.lines[road], points[at])
    position = shapely.line_locate_point(roads.lines[road], points[at], normalized=True)
    after, before = after[at], before[at]
    starts, ends = before < 0, after < 0

    # the distance of a street to a part is the same at the stop
    key = part * n + street
    order = np.argsort(key)
    key, known = key[order], distance[order]

    def beside(part):
        asked = part * n + road
        row = np.minimum(np.searchsorted(key, asked), len(key) - 1)
        found = key[row] == asked if len(key) else np.zeros(len(asked), dtype=bool)
        return np.where(found, known[row], aside) if len(key) else aside

    came, goes = beside(before), beside(after)
    stops = len(parts) * size + 2 * np.arange(len(at))
    source = len(parts) * size + 2 * len(at) + np.arange(len(count))
    target = source + len(count)
    # the same street at two stops that follow each other
    table = pd.DataFrame({"at": at, "road": road, "row": np.arange(len(at))})
    both = table.assign(at=at + 1).merge(table, on=["at", "road"])
    one, two = both["row_x"].to_numpy(), both["row_y"].to_numpy()
    kept = ~ends[one]
    one, two = one[kept], two[kept]
    for side, a, b in (
        (0, roads.source, roads.target),
        (1, roads.target, roads.source),
    ):
        arc, here = road + side * n, stops + side
        done = 1 - position if side else position
        length = roads.length[road]
        m = ~starts
        links.add(
            node(before, a[road])[m],
            here[m],
            (roads.cost(arc, came, done * length) + aside * o.stop_cost)[m],
            arc[m],
            0.0,
            done[m],
        )
        m = ~ends
        links.add(
            here[m],
            node(after, b[road])[m],
            roads.cost(arc, goes, (1 - done) * length)[m],
            arc[m],
            done[m],
            1.0,
        )
        more = (done[two] - done[one]) * length[one]
        m = more >= -TOUCHED * 10
        cost = roads.cost(arc[one], goes[one], np.maximum(more, 0))
        links.add(
            here[one][m],
            here[two][m],
            (cost + aside[two] * o.stop_cost)[m],
            arc[one][m],
            done[one][m],
            np.maximum(done[two], done[one])[m],
        )
        links.add(here, stops + 1 - side, o.u_turn)
        links.add(source[line[after[starts]]], here[starts], aside[starts])
        links.add(here[ends], target[line[before[ends]]], 0.0)

    # the holes: a part can be left anywhere for another place, at a cost that grows
    # with the length of the line between both. The places are only measured in the far
    # parts: elsewhere, a hole only tells that a part needs a wider search
    length = shapely.length(parts)
    hub = node(np.arange(len(parts)), roads.nodes)
    part = inside // size
    place = length[part] / 2
    m = far[part]
    place[m] = shapely.line_locate_point(parts[part[m]], roads.points[inside[m] % size])
    leave = HOLE + HOLE_METER * (length[part] - place)
    links.add(inside, hub[part], leave, -2)
    links.add(hub[part], inside, HOLE_METER * place, -2)
    whole = HOLE_METER * length
    for side in (0, 1):
        out = after[~ends]
        links.add((stops + side)[~ends], hub[out], HOLE + whole[out], -2)
        out = before[~starts]
        links.add(hub[out], (stops + side)[~starts], whole[out], -2)
    following = np.setdiff1d(np.arange(len(parts)), first)
    cost = whole[following - 1] + whole[following]
    links.add(hub[following - 1], hub[following], cost, -2)
    links.add(source, hub[first], HOLE + whole[first], -2)
    links.add(hub[last], target, whole[last], -2)

    ways = links.ways(source, target)
    holes = ways["arc"].to_numpy() == -2
    ends = ways[["source", "target"]].to_numpy()[holes].ravel()
    holed = np.unique(ends[ends < len(parts) * size] // size)
    ways["hole"] = np.cumsum(holes)
    return ways[ways["arc"] >= 0].drop(columns=["source", "target"]), holed


def _match_parts(roads: _Roads, parts, line, far) -> tuple[pd.DataFrame, np.ndarray]:
    """Arcs followed by all the lines, by batches of whole lines, one row by arc"""
    near = roads.near(parts, far)
    size = np.bincount(line)
    batch = ((np.cumsum(size) - size) // BATCH)[line]
    found, holed = [], []
    for number in np.unique(batch):
        first, last = np.searchsorted(batch, [number, number + 1])
        a, b = np.searchsorted(near[0], [first, last])
        rows, holes = _follow(
            roads,
            parts[first:last],
            line[first:last] - line[first],
            (near[0][a:b] - first, near[1][a:b], near[2][a:b]),
            far[first:last],
        )
        rows["line"] += line[first]
        found.append(rows)
        holed.append(holes + first)
    ways = pd.concat(found, ignore_index=True)
    # one row for the parts that follow each other on an arc
    label = ways[["line", "arc", "hole"]].to_numpy()
    new = np.flatnonzero(
        np.r_[True, (label[1:] != label[:-1]).any(axis=1)][: len(ways)]
    )
    if len(new):
        end = np.maximum.reduceat(ways["end"].to_numpy(), new)
        ways = ways.iloc[new].assign(end=end)
    n = len(roads.lines)
    length = roads.length[ways["arc"].to_numpy() % n]
    ways["length"] = (ways["end"] - ways["start"]) * length
    # a street only touched is left out, not a short one crossed
    kept = (ways["length"] > TOUCHED) | ((ways["start"] == 0) & (ways["end"] == 1))
    return ways[kept].reset_index(drop=True), np.concatenate(holed)


def _holes(ways: pd.DataFrame) -> np.ndarray:
    """True for the arcs after a hole in their line"""
    line, hole = ways["line"].to_numpy(), ways["hole"].to_numpy()
    return np.r_[False, (line[1:] == line[:-1]) & (hole[1:] != hole[:-1])][: len(ways)]


def _errors(ways: pd.DataFrame, total: np.ndarray) -> np.ndarray:
    """Error of each line, in meters: its difference of length with the streets, and
    the cost of its gaps"""
    lines = len(total)
    found = np.bincount(ways["line"], weights=ways["length"], minlength=lines)
    gaps = np.bincount(ways["line"], weights=_holes(ways), minlength=lines)
    return np.abs(total - found) + HOLE * gaps


def _better(ways: pd.DataFrame, again: pd.DataFrame, chosen, total) -> pd.DataFrame:
    """The ways, with the lines of chosen taken from again (numbered from 0) where
    their error is lower"""
    again = again.assign(line=chosen[again["line"]])
    lower = _errors(again, total)[chosen] < _errors(ways, total)[chosen]
    chosen = chosen[lower]
    ways = pd.concat(
        [ways[~ways["line"].isin(chosen)], again[again["line"].isin(chosen)]]
    )
    return ways.sort_values("line", kind="stable", ignore_index=True)


def _match_all(roads: _Roads, parts, line) -> pd.DataFrame:
    """Arcs followed by the lines, near them, then in a wider place for the parts
    without way"""
    far = np.zeros(len(parts), dtype=bool)
    ways, holed = _match_parts(roads, parts, line, far)
    if len(holed):
        far[holed] = True
        chosen = np.unique(line[holed])
        rows = np.isin(line, chosen)
        number = np.searchsorted(chosen, line[rows])
        again, _ = _match_parts(roads, parts[rows], number, far[rows])
        total = np.bincount(line, weights=shapely.length(parts))
        ways = _better(ways, again, chosen, total)
    return ways


def match_lines(
    streets: gpd.GeoDataFrame,
    arcs: gpd.GeoSeries | gpd.GeoDataFrame,
    lines: pd.Series | None,
    forward: pd.Series,
    backward: pd.Series,
    options: LineMatchOptions | None = None,
) -> pd.DataFrame:
    """Streets followed by each line, see Streets.match_lines. streets is given by
    Streets.df_for_mode, forward and backward are the directions open."""
    options = options or LineMatchOptions()
    parts = _single_lines(arcs, streets.crs)
    label = pd.Series(arcs.index if lines is None else lines).reset_index(drop=True)
    if len(label) != len(parts):
        raise ValueError("lines must have one value for each row")
    empty = pd.DataFrame(
        {
            "line": label[:0],
            "arc": streets.index[:0],
            "sens": np.zeros(0, dtype=bool),
            "start": np.zeros(0),
            "end": np.zeros(0),
            "wrong_way": np.zeros(0, dtype=bool),
            "gap": np.zeros(0, dtype=bool),
        }
    )
    kept = ~shapely.is_missing(parts)
    parts, label = parts[kept], label[kept].reset_index(drop=True)
    if not len(parts) or not len(streets):
        return empty
    # the lines, and the distinct ones: many follow the same trace
    if lines is None:
        line = np.arange(len(label))
    else:
        line = pd.factorize(label)[0]
        line = np.cumsum(np.r_[0, np.diff(line) != 0])
    label = label[np.r_[True, np.diff(line) != 0]].reset_index(drop=True)
    if label.duplicated().any() and lines is not None:
        raise ValueError("the arcs of a line must follow each other")
    shape = pd.Series(pd.factorize(pd.Series(shapely.to_wkb(parts)))[0])
    lists = ls.list_array(shape, ids=pd.Series(line))
    same = pd.factorize(ls.hash_list_array(lists))[0]
    first = np.unique(same, return_index=True)[1]
    kept = np.isin(line, first)
    parts, line = parts[kept], np.searchsorted(first, line[kept])

    names = [streets.attrs["source"], streets.attrs["target"]]
    source, target = (streets[name].to_numpy(dtype="int64") for name in names)
    roads = _Roads(
        shapely.force_2d(streets.geometry.to_numpy()),
        source,
        target,
        forward.to_numpy(bool),
        backward.to_numpy(bool),
        options,
    )
    ways = _match_all(roads, parts, line)
    total = np.bincount(line, weights=shapely.length(parts))
    found = np.bincount(ways["line"], weights=ways["length"], minlength=len(total))
    chosen = np.flatnonzero(total - found > np.maximum(SHORTER, SHORTER_PART * total))
    if len(chosen):
        # a shortest way leaves out the loops between two stops: shorter parts
        rows = np.flatnonzero(np.isin(line, chosen))
        length = shapely.length(parts[rows])
        count = np.ceil(length / CUT).astype(int)
        cut = np.repeat(rows, count)
        step, rank = np.repeat(length / count, count), _ranks(count)
        pieces = gh.line_substrings(
            gpd.GeoSeries(parts[cut]), rank * step, (rank + 1) * step, normalized=False
        ).to_numpy()
        again = _match_all(roads, pieces, np.searchsorted(chosen, line[cut]))
        ways = _better(ways, again, chosen, total)
    if ways.empty:
        return empty

    n = len(roads.lines)
    arc = ways["arc"].to_numpy(dtype=np.int64)
    street, reverse = arc % n, arc >= n
    start, end = ways["start"].to_numpy(), ways["end"].to_numpy()
    found = pd.DataFrame(
        {
            "number": ways["line"],
            "arc": streets.index[street],
            "sens": ~reverse,
            # along the geometry of the street
            "start": np.where(reverse, 1 - end, start),
            "end": np.where(reverse, 1 - start, end),
            "wrong_way": ~roads.open[arc],
            "gap": _holes(ways),
        }
    )
    _log(found, ways["length"], total, len(label))
    # back to all the lines: some have the same arcs
    rows = pd.DataFrame({"row": np.arange(len(label)), "number": same})
    found = rows.merge(found, on="number").drop(columns="number")
    found.insert(0, "line", label.array[found.pop("row")])
    return found


def route_stops(
    streets: gpd.GeoDataFrame,
    stops: gpd.GeoSeries,
    lines: pd.Series,
    forward: pd.Series,
    backward: pd.Series,
    rail: bool = False,
    options: StopRouteOptions | None = None,
    main: pd.Series | None = None,
) -> gpd.GeoSeries:
    """Ways between the stops of lines, see Streets.route_stops. streets is given by
    Streets.df_for_mode with its travel times, forward and backward are the directions
    open. main tells the roads used far from the stops, all of them if None."""
    options = options or StopRouteOptions()
    if not isinstance(stops, gpd.GeoSeries):
        raise TypeError("stops must be a GeoSeries")
    if stops.crs is None:
        raise ValueError("stops must have a CRS")
    if len(stops) != len(lines):
        raise ValueError("lines must have one value for each stop")
    result = np.full(len(stops), None, dtype=object)
    points = stops.to_crs(streets.crs).to_numpy()
    if not (shapely.get_type_id(points) == 0).all():
        raise ValueError("stops must be points")

    # one row per distinct line: many have the same stops
    line = pd.factorize(pd.Series(lines).array)[0]
    line = np.cumsum(np.r_[0, np.diff(line) != 0][: len(line)])
    xy = shapely.get_coordinates(points)
    place = pd.DataFrame(xy).groupby([0, 1], sort=False).ngroup()
    if len(stops):
        lists = ls.list_array(place, ids=pd.Series(line))
        same = pd.factorize(ls.hash_list_array(lists))[0]
        first = np.unique(same, return_index=True)[1]
        rank = pd.Series(line).groupby(line).cumcount().to_numpy()
        kept = np.flatnonzero(np.isin(line, first))
        ways = _route_points(
            streets, points[kept], line[kept], forward, backward, rail, options, main
        )
        # back to all the lines, by the rank of the stop
        start = np.full(len(lists), -1)
        new = np.flatnonzero(np.r_[True, np.diff(line[kept]) != 0])
        start[line[kept][new]] = new
        result = ways[start[first[same[line]]] + rank]
    return gpd.GeoSeries(result, index=stops.index, crs=streets.crs).to_crs(stops.crs)


def _route_points(
    streets, points, line, forward, backward, rail, options, main
) -> np.ndarray:
    """Way to each point from the one before in its line, None without way"""
    ways = np.full(len(points), None, dtype=object)
    xy = shapely.get_coordinates(points)
    follows = np.r_[False, line[1:] == line[:-1]]
    straight = np.r_[0, np.hypot(*np.diff(xy, axis=0).T)] * follows
    longest = options.detour * straight + options.detour_length

    # only the streets that the ways can reach, at most half the longest one away, and
    # far from the stops only the main roads
    reach = longest / 2 + options.max_distance
    reach = np.maximum(reach, np.r_[reach[1:] * follows[1:], 0])
    cells = pd.DataFrame(xy // STOP_GRID).assign(reach=reach)
    cells = cells.groupby([0, 1], as_index=False)["reach"].max().to_numpy()
    around = shapely.points((cells[:, :2] + 0.5) * STOP_GRID)
    geoms = shapely.force_2d(streets.geometry.to_numpy())
    tree = shapely.STRtree(geoms)
    near = np.zeros(len(geoms), dtype=bool)
    near[tree.query(around, "dwithin", distance=cells[:, 2] + STOP_GRID)[1]] = True
    if main is not None:
        local = np.minimum(cells[:, 2], LOCAL) + STOP_GRID
        every = main.to_numpy(bool).copy()
        every[tree.query(around, "dwithin", distance=local)[1]] = True
        near &= every
    times = streets[["travel_time", "reverse_travel_time"]].to_numpy("float64")
    near &= np.isfinite(times).all(axis=1)
    if not near.any():
        return ways
    names = [streets.attrs["source"], streets.attrs["target"]]
    source, target = (streets[name].to_numpy(dtype="int64")[near] for name in names)
    network = _Network(
        geoms[near],
        source,
        target,
        forward.to_numpy(bool)[near],
        backward.to_numpy(bool)[near],
        rail,
        options,
        costs=times[near].T.ravel(),
    )

    c = network.candidates(points, options)
    left = (c["side"] > 0) & (c["distance"] > ON_STREET)
    c["cost"] = c["distance"] * options.distance_cost + left * options.left_cost
    row = c["row"].to_numpy()
    # a stop without street cuts its line in two
    seen = np.zeros(len(points), dtype=bool)
    seen[row] = True
    new = ~follows | np.r_[True, ~seen[:-1]]
    sequence = np.cumsum(new) - 1
    step = pd.Series(sequence).groupby(sequence).cumcount().to_numpy()
    c = c.assign(sequence=sequence[row], step=step[row])
    moved = np.flatnonzero(~new & seen)
    moves = pd.DataFrame(
        {
            "limit": longest[moved] / SLOW,
            "first_limit": np.minimum(
                straight[moved] / FAST + 60, longest[moved] / SLOW
            ),
        },
        index=pd.MultiIndex.from_arrays([sequence[moved], step[moved]]),
    )
    parts = pg.route_parts(
        network.graph.match(c, moves, backward=BACKWARD / SLOW, gap_cost=GAP)
    )
    parts = parts[parts["end"] > parts["start"]]
    if len(parts):
        # the parts of the streets, joined in the order of the way
        arc = parts["arc"].to_numpy(dtype=np.int64)
        n = len(network.lines)
        street, against = arc % n, arc >= n
        start, end = parts["start"].to_numpy(), parts["end"].to_numpy()
        pieces = gh.line_substrings(
            network.lines.iloc[street].reset_index(drop=True),
            np.where(against, 1 - end, start),
            np.where(against, 1 - start, end),
            normalized=True,
        ).to_numpy()
        pieces[against] = shapely.reverse(pieces[against])
        at = pd.MultiIndex.from_arrays([sequence, step]).get_indexer(
            pd.MultiIndex.from_frame(parts[["sequence", "step"]])
        )
        coords, piece = shapely.get_coordinates(pieces, return_index=True)
        to, number = np.unique(at, return_inverse=True)
        ways[to] = shapely.remove_repeated_points(
            shapely.linestrings(coords, indices=number[piece])
        )
    logger.info(
        "route_stops: %d distinct lines, %d stops, %d of them without street within "
        "%g m, %d ways of %d not found",
        len(np.unique(line)),
        len(points),
        int((~seen).sum()),
        options.max_distance,
        int(shapely.is_missing(ways[follows]).sum()),
        int(follows.sum()),
    )
    return ways


def _log(found: pd.DataFrame, length: pd.Series, total: np.ndarray, lines: int) -> None:
    share = np.bincount(found["number"], weights=length, minlength=len(total)) / total
    logger.info(
        "match_lines: %d lines, %d distinct ones, %d with streets more than 10 %% "
        "shorter or longer than the line, %d with a gap (%d gaps); %d streets followed "
        "against their direction",
        lines,
        len(total),
        int((np.abs(share - 1) > 0.1).sum()),
        found.loc[found["gap"], "number"].nunique(),
        int(found["gap"].sum()),
        found.loc[found["wrong_way"], "arc"].nunique(),
    )


def _most_used(
    parts: pd.DataFrame, values: pd.DataFrame, length: pd.Series
) -> pd.DataFrame:
    """Highest total of the values at one place of each arc and direction: two lines
    with their terminus in the same street follow different parts of it"""
    start, end = parts["start"].to_numpy(), parts["end"].to_numpy()
    # the stops of both directions are not exactly at the same place
    margin = SAME_STOP / 2 / length.loc[parts["arc"]].to_numpy(dtype=np.float64)
    margin = np.minimum(margin, (end - start) * 0.49)
    places = pd.DataFrame(
        {
            "arc": np.r_[parts["arc"], parts["arc"]],
            "sens": np.r_[parts["sens"], parts["sens"]],
            "place": np.r_[
                np.where(start > 0, start + margin, 0),
                np.where(end < 1, end - margin, 1),
            ],
            # at the same place, a line leaves before another one comes
            "comes": np.repeat([False, True], len(parts))[::-1],
        }
    ).sort_values(["arc", "sens", "place", "comes"])
    change = pd.concat([values, -values], ignore_index=True).loc[places.index]
    key = [places["arc"], places["sens"]]
    return change.groupby(key).cumsum().groupby(key).max()


def transit_usage(
    matched: pd.DataFrame,
    lines: pd.DataFrame,
    streets_length: pd.Series,
    day: str,
    trips: str,
    network: str,
    route: str,
) -> pd.DataFrame:
    """Use of the streets by the lines matched to them, see Streets.transit_usage"""
    missing = [c for c in (day, trips, network, route) if c not in lines.columns]
    if missing:
        raise ValueError(f"lines needs columns {missing}")
    names = lines[day].map(DAYS)
    if names.isna().any():
        raise ValueError(f"{day} must contain days among {', '.join(DAYS)}")
    counts = pd.crosstab(
        lines.index, names.to_numpy(), values=lines[trips].to_numpy(), aggfunc="sum"
    )
    counts = counts.reindex(columns=list(DAYS.values())).fillna(0).astype("int64")
    about = lines[[network, route]]
    about = about[~about.index.duplicated()]

    # a line counts once in each direction of a street, even if it goes through it
    # again
    key = ["arc", "sens"]
    matched = matched[matched["line"].isin(counts.index)]
    once = matched.groupby(["line", *key], sort=False, as_index=False).agg(
        start=("start", "min"), end=("end", "max"), wrong_way=("wrong_way", "first")
    )
    row = counts.index.get_indexer(once["line"])
    trips_of = counts.iloc[row].reset_index(drop=True)
    usage = _most_used(once, trips_of, streets_length)
    key = [once["arc"], once["sens"]]
    about = about.loc[once["line"]].set_axis(once.index)
    groups = about.groupby(key)
    usage["reseaux"] = groups[network].nunique()
    usage["routes"] = groups[route].nunique()
    usage = usage.astype("int32[pyarrow]")
    wrong_way = once.groupby(["arc", "sens"])["wrong_way"].first()
    usage["contresens"] = wrong_way.astype("bool[pyarrow]")
    return usage.reset_index()
