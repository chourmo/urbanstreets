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

# points matched at once: bounds the memory
BATCH = 200_000
# a street followed over less than this is only touched, in meters
TOUCHED = 1.0
# cost of a part of a line without street: higher than any route
GAP = 1e5
# length of street that gives its direction at a node, in meters
TURN_LENGTH = 5.0
# grid of the points that choose the streets around the lines, in meters
GRID = 100.0
# the same around the stops
STOP_GRID = 500.0
# farther than this from the stops, the ways only follow the main roads, in meters
LOCAL = 2000.0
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
    step : float, default 20
        Distance between the points of a line that are matched, in metres.
    max_distance : float, default 25
        Farthest street from a point, in metres.
    max_streets : int, default 6
        Number of streets compared for each point, the nearest ones.
    precision : float, default 5
        Usual distance between a line and its street, in metres.
    length_precision : float, default 5
        Usual difference between the length of a line from a point to the next one
        and the length on the streets, in metres.
    detour : float, default 400
        Longest way on the streets between two points, in metres, in addition to
        their distance along the line.
    u_turn : float, default 120
        Length added for a turn back on the same street, in metres.
    max_rail_turn : float, default 100
        On the railways, a larger angle between two tracks is a turn back too, in
        degrees.
    """

    step: float = 20.0
    max_distance: float = 25.0
    max_streets: int = 6
    precision: float = 5.0
    length_precision: float = 5.0
    detour: float = 400.0
    u_turn: float = 120.0
    max_rail_turn: float = 100.0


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


def _single_lines(lines: gpd.GeoSeries, crs) -> tuple[np.ndarray, np.ndarray]:
    """The distinct lines, in one part and in 2D, and the number of the one of each
    row, -1 without geometry"""
    if not isinstance(lines, (gpd.GeoSeries, gpd.GeoDataFrame)):
        raise TypeError("lines must be a GeoSeries or a GeoDataFrame")
    if lines.crs is None:
        raise ValueError("lines must have a CRS")
    geoms = shapely.force_2d(lines.geometry.to_crs(crs).to_numpy())
    types = shapely.get_type_id(geoms)
    if not np.isin(types, [-1, 1, 5]).all():
        raise ValueError("lines must be LineString or MultiLineString")
    number = np.full(len(geoms), -1)
    valid = np.flatnonzero((types >= 0) & (shapely.length(geoms) > 0))
    number[valid], _ = pd.factorize(pd.Series(shapely.to_wkb(geoms[valid])))
    _, first = np.unique(number[valid], return_index=True)
    # the parts of a line are joined, in their order
    coords, owner = shapely.get_coordinates(geoms[valid[first]], return_index=True)
    return shapely.linestrings(coords, indices=owner), number


def _points(lines: np.ndarray, step: float) -> pd.DataFrame:
    """Points at the same interval along each line, at most step, ends included"""
    length = shapely.length(lines)
    count = np.maximum(np.ceil(length / step).astype(int), 1) + 1
    line = np.repeat(np.arange(len(lines)), count)
    rank = np.arange(len(line)) - np.repeat(np.cumsum(count) - count, count)
    along = rank * (length / (count - 1))[line]
    point = shapely.line_interpolate_point(lines[line], along)
    return pd.DataFrame({"line": line, "along": along, "point": point})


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


def _match_points(network: _Network, points: pd.DataFrame, options) -> pd.DataFrame:
    """Arcs followed between the points of some lines"""
    c = network.candidates(points["point"].to_numpy(), options)
    c["cost"] = (c["distance"] / options.precision) ** 2 / 2
    # the points without street are skipped
    seen = np.unique(c["row"].to_numpy())
    line = points["line"].to_numpy()[seen]
    along = points["along"].to_numpy()[seen]
    new = np.r_[True, line[1:] != line[:-1]][: len(line)]
    step = np.arange(len(line)) - np.flatnonzero(new)[np.cumsum(new) - 1]
    at = np.searchsorted(seen, c["row"].to_numpy())
    c = c.assign(sequence=line[at], step=step[at])
    moved = np.flatnonzero(~new)
    expected = along[moved] - along[moved - 1]
    moves = pd.DataFrame(
        {"limit": expected + options.detour, "expected": expected},
        index=pd.MultiIndex.from_arrays([line[moved], step[moved]]),
    )
    matched = network.graph.match(
        c,
        moves,
        scale=options.length_precision,
        backward=options.step,
        gap_cost=GAP,
    )
    return pg.route_parts(matched)


def match_lines(
    streets: gpd.GeoDataFrame,
    lines: gpd.GeoSeries | gpd.GeoDataFrame,
    forward: pd.Series,
    backward: pd.Series,
    rail: bool = False,
    options: LineMatchOptions | None = None,
) -> pd.DataFrame:
    """Streets followed by each line, see Streets.match_lines. streets is given by
    Streets.df_for_mode, forward and backward are the directions open."""
    options = options or LineMatchOptions()
    distinct, number = _single_lines(lines, streets.crs)
    points = _points(distinct, options.step)

    geoms = shapely.force_2d(streets.geometry.to_numpy())
    # only the streets that the ways between the points can reach: a way goes at most
    # half the detour and half the step away. One point by cell of a grid is enough
    reach = (options.detour + options.step) / 2 + options.max_distance + GRID
    cells = shapely.get_coordinates(points["point"].to_numpy()) // GRID
    cells = pd.DataFrame(cells).drop_duplicates().to_numpy()
    near = np.zeros(len(geoms), dtype=bool)
    tree = shapely.STRtree(shapely.points((cells + 0.5) * GRID))
    near[tree.query(geoms, predicate="dwithin", distance=reach)[0]] = True
    empty = pd.DataFrame(
        {
            "line": lines.index[:0],
            "arc": streets.index[:0],
            "sens": np.zeros(0, dtype=bool),
            "start": np.zeros(0),
            "end": np.zeros(0),
        }
    )
    if not near.any():
        return empty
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
    )

    # whole lines, by batches of points
    size = np.bincount(points["line"])
    batch = (np.cumsum(size) - size) // BATCH
    parts = [
        _match_points(network, part, options)
        for _, part in points.groupby(batch[points["line"].to_numpy()])
    ]
    parts = pd.concat(parts, ignore_index=True)
    if parts.empty:
        return empty

    # one row for the parts that follow each other on an arc
    line = parts["sequence"].to_numpy()
    arc = parts["arc"].to_numpy(dtype=np.int64)
    new = np.flatnonzero(np.r_[True, (line[1:] != line[:-1]) | (arc[1:] != arc[:-1])])
    line, arc = line[new], arc[new]
    start = np.minimum.reduceat(parts["start"].to_numpy(), new)
    end = np.maximum.reduceat(parts["end"].to_numpy(), new)
    n = len(network.lines)
    street, reverse = arc % n, arc >= n
    kept = (end - start) * network.length[street] > TOUCHED
    found = pd.DataFrame(
        {
            "number": line,
            "arc": streets.index[near][street],
            "sens": ~reverse,
            # along the geometry of the street
            "start": np.where(reverse, 1 - end, start),
            "end": np.where(reverse, 1 - start, end),
        }
    )[kept]
    _log(found, network.length[street[kept]], distinct, number)
    # back to all the lines: some have the same geometry
    rows = pd.DataFrame({"row": np.arange(len(number)), "number": number})
    found = rows.merge(found, on="number").drop(columns="number")
    found.insert(0, "line", lines.index[found.pop("row")])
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


def _log(found, street_length, distinct, number) -> None:
    length = (found["end"] - found["start"]).to_numpy() * street_length
    total = np.bincount(found["number"], weights=length, minlength=len(distinct))
    share = total / shapely.length(distinct)
    logger.info(
        "match_lines: %d lines, %d distinct geometries, %d with streets more than "
        "10 %% shorter or longer than the line",
        len(number),
        len(distinct),
        int((np.abs(share - 1) > 0.1).sum()),
    )


def transit_usage(
    matched: pd.DataFrame,
    lines: pd.DataFrame,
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

    # a line counts once in each direction of a street, even if a wrong detour goes
    # through it again
    once = matched[["line", "arc", "sens"]].drop_duplicates()
    row = counts.index.get_indexer(once["line"])
    key = [once["arc"], once["sens"]]
    usage = counts.iloc[row].set_axis(once.index).groupby(key).sum()
    about = about.loc[once["line"]].set_axis(once.index)
    groups = about.groupby(key)
    usage["reseaux"] = groups[network].nunique()
    usage["routes"] = groups[route].nunique()
    return usage.astype("int32[pyarrow]").reset_index()
