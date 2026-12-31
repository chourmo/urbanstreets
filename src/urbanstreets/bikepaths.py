"""Dedicated bike paths that run along a road become bike lanes of the road.

The bike network and the road network have different topologies: a bike path
meets side paths, branches and crossings where the road has none, and the
reverse. Paths are compared instead of arcs: between two nodes of the roads, the
shortest path on the bike paths and the shortest path on the roads open to cars
are similar when the road path is not much longer, stays close to the bike path
and is on the same level. The bike paths of a similar path are dropped, and the
roads that they run along get a bike lane on their side.
"""

import logging
from dataclasses import dataclass

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import shapely

from urbanstreets import geometry, inspection
from urbanstreets.network import (
    Arcs,
    arcs_around,
    outside_links,
    replace_part,
    split_arcs,
)
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.thresholds import (
    CUT_SNAP,
    LENGTH_RATIO,
    MIN_LENGTH,
    PARALLEL_DISTANCE,
)
from urbanstreets.utils import is_false, is_true, ranks

# columns of the sentiers compared as bike paths, during the transfer
FLAGGED, ORIGINAL = "_sentier_lateral", "_nature_detaillee"
# counts of the last pass added to those of the other passes
SUMMED = ["arcs_dropped", "connectors_dropped", "km_dropped", "dropped_cleabs"]
SUMMED += ["lanes", "lanes_kept", "two_way", "reconnected", "split", "arcs_added"]
SUMMED += ["walk_opened", "bikes_opened"]


@dataclass
class BikePathOptions:
    """Thresholds of the transfer of bike paths to the roads.

    Parameters
    ----------
    max_ratio : float, default 1.25
        Maximum length of the road path, as a multiple of the length of the
        bike path between the same nodes.
    max_distance : float, default 40.0
        Maximum Hausdorff distance, in metres, between the bike path and the
        road path.
    snap : float, default 10.0
        Bike path ends are joined to a road node by a bike path shorter than
        this length, or when they are closer than this distance to it, in
        metres; a node to reconnect closer than this distance to the end of a
        road joins this end, instead of splitting the road.
    angle : float, default 30.0
        Maximum angle, in degrees, between a road and the bike path that runs
        along it.
    cover : float, default 0.5
        Minimum part of the length of a road of the path that the bike path runs
        along, for the road to get the bike lane.
    path_cover : float, default 0.5
        Minimum part of the length of the road path that gets the bike lane,
        for the path to be kept.
    level_length : float, default 20.0
        Maximum length, in metres, of the roads of the path on another level
        than the nearest bike path: a short bridge is often coded on one network
        only.
    skip : int, default 1
        Number of later passes: pass k compares the paths that run past k
        entries, if they have a bike path not transferred yet; 0 for a single
        pass between consecutive entries.
    short_length : float, default 20.0
        After the transfer, a bike path left shorter than this length, in
        metres, is dropped if it is a dead end, or if it joins two roads and
        bikes can ride between its ends on other arcs; 0 keeps them.
    short_detour : float, default 30.0
        Maximum extra length, in metres, of the bike route between the ends of
        a short bike path that joins two roads, without it.
    departure_length : float, default 20.0
        A dedicated way that runs along a road (within max_distance) over at
        least this length, in metres, then leaves it over at least this length,
        is cut where it leaves the road: the part along the road can be
        transferred alone; 0 for no cut.
    facing : bool, default True
        After the other passes, the bike paths left are compared again, between
        the points of the roads facing their nodes: a bike path often leaves a
        road between two of its nodes, or ends on a side road. The road is cut
        there, for the bike lane to stop with the bike path. Not for the sentiers.
    facing_distance : float, default 20
        Largest distance in meters between a node and the point of the road facing
        it: farther, the bike path is often on its own route.
    sentiers : bool, default True
        Sentiers that run along a road are bike paths (nature_detaillee set to
        ``Mixte``), and transferred as such: closed to cars, open to bikes, and
        within sentier_distance of a road of the same name, or, without name,
        within unnamed_distance of a road, over sentier_cover of their length.
        The roads that get one are opened to walk; the sentiers that are not
        transferred get their detailed nature back.
    sentier_distance : float, default 40.0
        Distance in metres of a named sentier to the road of the same name.
    unnamed_distance : float, default 15.0
        Distance in metres of a sentier without name to a road.
    sentier_cover : float, default 0.8
        Minimum part of the length of the sentier along the road.
    """

    max_ratio: float = LENGTH_RATIO
    max_distance: float = PARALLEL_DISTANCE
    snap: float = CUT_SNAP
    angle: float = 30.0
    cover: float = 0.5
    path_cover: float = 0.5
    level_length: float = MIN_LENGTH
    skip: int = 1
    short_length: float = MIN_LENGTH
    short_detour: float = 30.0
    departure_length: float = MIN_LENGTH
    facing: bool = True
    facing_distance: float = 20
    sentiers: bool = True
    sentier_distance: float = PARALLEL_DISTANCE
    unnamed_distance: float = 15.0
    sentier_cover: float = 0.8


def _in_threads(function, *values, **options) -> np.ndarray:
    """A function of shapely on the rows of values, on several threads"""
    return gh.in_threads(function, *values, threads=geometry.THREADS, **options)


def flag_lateral_sentiers(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, options: BikePathOptions
) -> np.ndarray:
    """Positions of the sentiers that run along a road, see BikePathOptions.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        Arcs with access and renamed values, with a ``nature`` column.
    schema : BDTopoRouteSchema
        Names of the columns.
    options : BikePathOptions
        Thresholds.

    Returns
    -------
    numpy.ndarray
        Positions of the sentiers in df.
    """
    sc = schema
    empty = np.array([], dtype="int64")
    if "nature" not in df:
        return empty

    no_car = is_false(df[sc.acces_vl])
    sentier = df["nature"].eq("Sentier").fillna(False).to_numpy(bool)
    bike_path = df[sc.nature_detaillee].isin(sc.bike_paths).fillna(False).to_numpy(bool)
    paths = np.flatnonzero(sentier & no_car & ~is_false(df[sc.acces_velo]) & ~bike_path)
    roads = np.flatnonzero(~no_car & ~sentier)
    if not len(paths) or not len(roads):
        return empty
    geo = np.asarray(df.geometry.values)
    name = df[sc.nom_rue].to_numpy(dtype=object, na_value=None)
    tree = shapely.STRtree(geo[roads])
    length = shapely.length(geo[paths])
    # a point every 5 m along each sentier, near when a road is close enough
    count = np.maximum(2, np.ceil(length / 5).astype(int) + 1)
    path = np.repeat(np.arange(len(paths)), count)
    step = ranks(count)
    points = _in_threads(
        shapely.line_interpolate_point,
        geo[paths][path],
        step / (count - 1)[path],
        normalized=True,
    )

    def near_same_name(points, names):
        i, j = tree.query(
            points, predicate="dwithin", distance=options.sentier_distance
        )
        res = np.zeros(len(points), dtype=bool)
        res[i[names[i] == name[roads[j]]]] = True
        return res

    named = pd.notna(name[paths])[path]
    found = np.zeros(len(path), dtype=bool)
    if named.any():
        found[named] = _in_threads(
            near_same_name, points[named], name[paths][path[named]]
        )
    if not named.all():
        found[~named] = geometry.near(points[~named], tree, options.unnamed_distance)
    part = np.bincount(path, weights=found, minlength=len(paths)) / count
    return paths[part >= options.sentier_cover]


def transfer_bike_paths(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    options: BikePathOptions | None = None,
    kind: str = "bike",
    inspect: bool = False,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Transfer the dedicated bike paths that run along a road to the road.

    A bike path that runs within ``max_distance`` of a road over at least
    ``departure_length``, then away from it over at least ``departure_length``,
    is first cut at its last point within ``max_distance``: the cut is an entry,
    joined to the nearest road node within twice ``max_distance``, so that the
    part along the road is compared alone; the cuts of the bike paths that are
    not transferred are joined again.

    Entries are the nodes of the bike paths on a road open to cars, or joined to
    one by a bike path shorter than ``snap`` (a connector), or a free bike path
    end closer than ``snap`` to it. Between two consecutive entries of the bike
    paths (no other entry on the path between them), the shortest path on the
    bike paths and the shortest path on the roads open to cars and bikes closer
    than ``max_distance`` to a bike path are compared, both undirected: the road
    path is kept if it is at most ``max_ratio`` times longer, within
    ``max_distance`` of the bike path (Hausdorff distance), on the same level
    (the roads on another level than the nearest bike path are shorter than
    ``level_length`` in all), open to walk if the bike path is, and if the bike
    path runs along at least ``path_cover`` of its length (``angle``,
    ``cover``). Then, for k up to ``skip``, the paths that run past k entries
    and have a bike path not transferred yet are compared the same way: a bike
    path refused alone is often transferred with its neighbour. At last, with
    ``facing``, the bike paths left (not the sentiers) are compared the same way
    between the points of the roads facing their nodes, where the roads are cut.

    The bike paths of the kept paths are dropped, with the connectors left
    without bike path. Each road of a kept path that the bike path runs along
    (``angle``, ``cover``) gets a bike lane on the side of the bike path, both
    ways, of the type of the bike path (the type of the longest length), unless
    it has a lane on this side already; bikes can then ride it both ways. A road with
    a restricted access gets the public access of the bike paths of its path. Other
    arcs that met a dropped bike path between its ends (paths, kept bike paths)
    are extended to the nearest road of the path: to its end if closer than
    ``snap``, else to a new node that splits the road.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        Arcs with access, directions and renamed values, not merged.
    schema : BDTopoRouteSchema
        Names and values of the columns.
    options : BikePathOptions, optional
        Thresholds, the defaults if None.
    kind : str, default "bike"
        ``"bike"`` for the dedicated bike paths, ``"bus"`` for the roads reserved
        to buses (closed to cars, open to buses): they become bus lanes
        (``voie_bus_gauche`` / ``voie_bus_droit``, {type, sens, decalage}) of the
        roads they run along, in their own direction, and the roads are opened
        to buses in this direction; no walk rule and no short links for buses.
        In both cases the lane gets ``decalage``, the median distance in metres
        between the dedicated way and the road.
    inspect : bool, default False
        Add to the counts the table of the candidate paths of each pass
        (``candidates``), see urbanstreets.inspection.

    Returns
    -------
    geopandas.GeoDataFrame
        The arcs, without the transferred bike paths, with the new lanes and
        the split roads.
    dict
        Counts of each step, and the cleabs of the dropped bike paths
        (``dropped_cleabs``).
    """
    opt = options or BikePathOptions()
    lateral = np.array([], dtype="int64")
    if kind == "bike" and opt.sentiers:
        lateral = flag_lateral_sentiers(df, schema, opt)
    core, _ = _dedicated_masks(df, schema, kind)
    core[lateral] = True
    if not core.any():
        return df, _empty_counts() | {
            "sentiers": 0,
            "walk_opened": 0,
            "bikes_opened": 0,
            "bike_paths": 0,
            "bike_paths_km": 0.0,
        }
    # every comparison is made near the dedicated ways: on this part only
    distance = max(
        2 * opt.max_distance,
        opt.facing_distance,
        opt.snap,
        opt.short_length + opt.short_detour,
    )
    part = arcs_around(df, schema, core, distance)
    flagged = np.isin(np.flatnonzero(part), lateral)
    links = outside_links(df, schema, part)
    data, counts = _transfer_part(
        df.loc[part], schema, opt, kind, flagged, links, inspect
    )
    return replace_part(df, part, data), counts


def _transfer_part(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    opt: BikePathOptions,
    kind: str,
    lateral: np.ndarray,
    links: tuple[np.ndarray, np.ndarray],
    inspect: bool,
) -> tuple[gpd.GeoDataFrame, dict]:
    """The transfer on the part of the network around the dedicated ways; lateral is
    the mask of the sentiers along a road, links the nodes joined outside the part"""
    flagged = int(lateral.sum())
    nature = schema.nature_detaillee
    if flagged:
        df = df.copy()
        # their detailed nature is given back to the sentiers left
        df[FLAGGED] = lateral
        df[ORIGINAL] = df[nature]
        df.loc[lateral, nature] = schema.bike_paths[1]
    df, departures, cuts = _cut_departures(df, schema, opt, kind)
    net = _PathTransfer(df, schema, kind, links)
    net.departures = departures
    counts = {
        "sentiers": flagged,
        "walk_opened": 0,
        "bikes_opened": 0,
        "bike_paths": int(net.dedicated.sum()),
        "bike_paths_km": float(net.length[net.dedicated].sum() / 1000),
    }
    counts["departures"] = len(departures)
    data, found = _transfer(df, net, opt, cuts, opt.skip, inspect)
    counts |= found
    counts |= {"facing_paths": 0, "facing_accepted": 0, "road_cuts": 0}
    if kind == "bike" and opt.facing:
        data, found = _transfer_facing(data, schema, opt, links, inspect)
        counts["facing_paths"] = found.pop("paths", 0)
        counts["facing_accepted"] = found.pop("accepted", 0)
        counts["road_cuts"] = found.pop("cuts", 0)
        for key in SUMMED:
            counts[key] = counts[key] + found.get(key, type(counts[key])())
        if inspect and "candidates" in found:
            tables = [counts["candidates"], found["candidates"]]
            counts["candidates"] = pd.concat(tables, ignore_index=True)
    if kind == "bike":
        data, short = _drop_short_links(data, schema, opt)
        counts |= short
    else:
        counts |= {"short_links": 0, "short_dead_ends": 0, "short_cleabs": []}
    if flagged:
        left = data.index[data[FLAGGED].to_numpy(bool)]
        data.loc[left, nature] = data.loc[left, ORIGINAL]
        data = data.drop(columns=[FLAGGED, ORIGINAL])
        counts["sentiers_left"] = len(left)
    return data, counts


def _transfer(
    df: gpd.GeoDataFrame,
    net: "_PathTransfer",
    opt: BikePathOptions,
    cuts: dict | None,
    skip: int,
    inspect: bool,
    first_pass: int = 0,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Compare the paths between the entries of net and transfer the similar ones;
    cuts are the arcs cut before, joined again when no part is transferred"""
    schema = net.schema
    counts = {}
    net.max_distance = opt.max_distance
    entry_of, link_len, connectors = net.entries(opt.snap)
    candidates = net.candidate_paths(entry_of, link_len, connectors, skip)
    first = candidates.loc[candidates["inside"] == 0].reset_index(drop=True)
    counts["paths"] = len(first)
    accepted, refused, lanes = net.compare(first, opt)
    counts |= refused
    records = [net.candidates(first, first_pass)] if inspect else None
    counts["skip_paths"] = counts["skip_accepted"] = 0
    for k in range(1, skip + 1):
        done = set(np.concatenate([b for b, _ in accepted] or [[]]).tolist())
        later = candidates.loc[candidates["inside"] == k]
        new = [not done.issuperset(arcs) for arcs in later["arcs"]]
        later = later.loc[new].reset_index(drop=True)
        more, _, more_lanes = net.compare(later, opt)
        if inspect:
            records.append(net.candidates(later, first_pass + k))
        counts["skip_paths"] += len(later)
        counts["skip_accepted"] += len(more)
        accepted, lanes = accepted + more, lanes + more_lanes

    removed, connectors_removed = net.removed_arcs(accepted, connectors)
    counts["arcs_dropped"] = len(removed) + len(connectors_removed)
    counts["connectors_dropped"] = len(connectors_removed)
    counts["km_dropped"] = float(net.length[removed].sum() / 1000)
    drop = np.concatenate([removed, connectors_removed]).astype(int)
    counts["dropped_cleabs"] = df["cleabs"].to_numpy()[drop].tolist()
    if inspect:
        counts["candidates"] = pd.concat(records, ignore_index=True)

    data = df.copy()
    counts |= net.set_lanes(data, lanes)
    counts |= net.open_roads(data, accepted)
    lost = net.lost_nodes(accepted, drop, connectors)
    data, reconnected, road_parts, split = net.reconnect(
        data, lost, accepted, drop, opt.snap
    )
    counts |= reconnected
    removed = df.index[drop].union(split)
    # cut arcs with no part transferred, nor on a similar path (a new lane, open
    # to walk), are joined again
    roads = [np.asarray(r, dtype="int64") for _, r in accepted]
    changed = df.index[np.unique(np.concatenate(roads or [[]])).astype(int)]
    joined, parts, counts["departure_cuts"] = _join_unused_cuts(
        data, schema, cuts, removed, road_parts, changed
    )
    # one copy of the frame for all the changes
    data = pd.concat([data.drop(index=removed.union(parts)), road_parts, joined])
    return data, counts


def _transfer_facing(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    opt: BikePathOptions,
    links: tuple[np.ndarray, np.ndarray],
    inspect: bool,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Compare again the bike paths left, but the sentiers, between the points of
    the roads facing the ends of their arcs: at each node, the nearest road within
    facing_distance that runs along the bike path (angle), cut there unless one of its
    ends is closer than snap. The node of a side road faces the road too"""
    dedicated, target = _dedicated_masks(df, schema, "bike")
    if FLAGGED in df:
        dedicated &= ~df[FLAGGED].to_numpy(bool)
    paths, roads = np.flatnonzero(dedicated), np.flatnonzero(target)
    if not len(paths) or not len(roads):
        return df, {}
    arcs = Arcs(df, schema)
    node = np.r_[arcs.src[paths], arcs.tgt[paths]]
    ends = pd.DataFrame({"node": node, "path": np.r_[paths, paths]})
    ends["end"] = np.repeat([0, -1], len(paths))
    line, last = arcs.geo[ends["path"]], (ends["end"] == -1).to_numpy()
    point = shapely.get_point(line, ends["end"].to_numpy())
    i, j = shapely.STRtree(arcs.geo[roads]).query(
        point, predicate="dwithin", distance=opt.facing_distance
    )
    if not len(i):
        return df, {}
    road = roads[j]
    pos = shapely.line_locate_point(arcs.geo[road], point[i])
    # directions of the road there, and of the 10 m of the bike path at this end
    size = arcs.length[ends["path"]]
    at = np.where(last, size, 0.0)
    inward = np.where(last, np.maximum(size - 10, 0), np.minimum(size, 10))
    way = gh.line_vectors(gpd.GeoSeries(line), at, inward).iloc[i]
    along = gh.line_vectors(gpd.GeoSeries(arcs.geo[road]), pos - 2, pos + 2)
    angle = gh.angle_diff(
        gh.bearing(way["dx"].to_numpy(), way["dy"].to_numpy()),
        gh.bearing(along["dx"].to_numpy(), along["dy"].to_numpy()),
        symmetric=True,
    ).to_numpy()
    found = pd.DataFrame({"node": ends["node"].to_numpy()[i], "road": road, "pos": pos})
    found["distance"] = shapely.distance(arcs.geo[road], point[i])
    found = found[angle <= opt.angle].sort_values(["distance", "road"], kind="stable")
    found = found.drop_duplicates("node").sort_values(["road", "pos"], kind="stable")
    if found.empty:
        return df, {}

    # an end of the road, else a cut, the same one for the points closer than snap
    road, pos = found["road"].to_numpy(), found["pos"].to_numpy()
    at_src = pos <= opt.snap
    at_tgt = ~at_src & (arcs.length[road] - pos <= opt.snap)
    facing = np.where(at_src, arcs.src[road], arcs.tgt[road])
    cut = np.flatnonzero(~at_src & ~at_tgt)
    cuts = None
    if len(cut):
        # sorted by road and position: a new cut on another road, or farther
        # than snap from the previous point
        start = np.r_[True, np.diff(road[cut]) != 0]
        start[1:] |= np.diff(pos[cut]) > opt.snap
        arc, where = road[cut][start], pos[cut][start]
        new = int(max(arcs.src.max(), arcs.tgt.max())) + 1 + np.arange(len(arc))
        facing[cut] = new[np.cumsum(start) - 1]
        df, cuts = _split_arcs(df, schema, arc, where, new)
    net = _PathTransfer(df, schema, "bike", links)
    if FLAGGED in df:
        net.dedicated &= ~df[FLAGGED].to_numpy(bool)
    net.facing = pd.Series(facing, index=found["node"].to_numpy(), dtype="int64")
    data, counts = _transfer(df, net, opt, cuts, 1, inspect, opt.skip + 1)
    counts["cuts"] = counts.pop("departure_cuts")
    counts["paths"] += counts["skip_paths"]
    counts["accepted"] += counts["skip_accepted"]
    return data, counts


def _cut_departures(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, opt: BikePathOptions, kind: str
) -> tuple[gpd.GeoDataFrame, list, int]:
    """Nodes where a dedicated way leaves a road: points every 5 m along the
    dedicated ways, near when closer than max_distance to a road; a change from
    near to far (or back) with departure_length on each side is a departure. Inside
    an arc, the arc is cut there; at a node between a near arc and a far arc, the
    node itself. Returns the arcs, the departure nodes and the cuts (original row,
    labels of its parts in order, cut nodes)"""
    if opt.departure_length <= 0:
        return df, [], None
    dedicated, target = _dedicated_masks(df, schema, kind)
    ded, roads = np.flatnonzero(dedicated), np.flatnonzero(target)
    if not len(ded) or not len(roads):
        return df, [], None
    net = Arcs(df, schema)
    step = 5.0
    n = np.floor(net.length[ded] / step).astype(int) + 1
    arc = np.repeat(np.arange(len(ded)), n)
    pos = ranks(n) * step
    pos = np.minimum(pos, net.length[ded][arc])
    points = shapely.line_interpolate_point(net.geo[ded][arc], pos)
    tree = shapely.STRtree(net.geo[roads])
    near = geometry.near(points, tree, opt.max_distance)

    # runs of samples of each arc with the same state
    new_run = np.r_[True, (arc[1:] != arc[:-1]) | (near[1:] != near[:-1])]
    run = np.cumsum(new_run) - 1
    runs = (
        pd.DataFrame({"arc": arc, "near": near, "pos": pos})
        .groupby(run)
        .agg(
            arc=("arc", "first"),
            near=("near", "first"),
            s=("pos", "min"),
            e=("pos", "max"),
        )
    )
    runs["len"] = runs["e"] - runs["s"]
    a, ln = runs["arc"].to_numpy(), runs["len"].to_numpy()
    nxt = np.r_[a[1:] == a[:-1], False]
    long_ = ln >= opt.departure_length
    k = np.flatnonzero(nxt & long_ & np.r_[long_[1:], False])
    cut_arc = ded[a[k]]
    # at the last sample near the road (or the first one, coming back to it),
    # within max_distance of the road
    near_run = runs["near"].to_numpy()
    along = np.where(near_run[k], runs["e"].to_numpy()[k], runs["s"].to_numpy()[k + 1])

    # whole arcs: near (most samples near) or far, a node between both kinds
    frac = pd.Series(near).groupby(arc).mean().to_numpy()
    long_arc = net.length[ded] >= opt.departure_length
    is_near = (frac >= 0.9) & long_arc
    is_far = (frac <= 0.1) & long_arc
    ends = (
        pd.DataFrame(
            {
                "node": np.r_[net.src[ded], net.tgt[ded]],
                "near": np.r_[is_near, is_near],
                "far": np.r_[is_far, is_far],
            }
        )
        .groupby("node")[["near", "far"]]
        .any()
    )
    departures = ends.index[(ends["near"] & ends["far"]).to_numpy()].tolist()

    cuts = None
    if len(cut_arc):
        df, cuts = _split_arcs(df, schema, cut_arc, along)
        departures += [n for nodes in cuts["nodes"] for n in nodes]
    return df, departures, cuts


def _dedicated_masks(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Dedicated ways of the kind (bike paths, or roads reserved to buses), and
    the roads they can be transferred to"""
    sc = schema

    no_car = is_false(df[sc.acces_vl])
    bike_path = df[sc.nature_detaillee].isin(sc.bike_paths).fillna(False).to_numpy(bool)
    if kind == "bike":
        dedicated = bike_path & no_car
        return dedicated, ~dedicated & ~is_false(df[sc.acces_velo]) & ~no_car
    bus = is_true(df[sc.acces_transit])
    dedicated = no_car & bus & ~bike_path
    return dedicated, ~dedicated & ~no_car & ~is_false(df[sc.acces_transit])


def _split_arcs(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    arcs: np.ndarray,
    pos: np.ndarray,
    nodes: np.ndarray | None = None,
    apply: bool = True,
) -> tuple:
    """Arcs (positions) cut at positions along their geometry, a new node at each
    cut (nodes, in the order of arcs and positions, or after the largest id); the
    parts replace the arcs at the end of the frame"""
    sc = schema
    order = np.lexsort((pos, arcs))
    arcs, pos = arcs[order], pos[order]
    network = Arcs(df, sc)
    if nodes is None:
        nodes = network.next_id + np.arange(len(arcs))
    else:
        nodes = np.asarray(nodes)[order]
    rows, table = split_arcs(df, sc, network, arcs, pos, nodes)
    part, split = table["row"].to_numpy(), np.unique(arcs)
    first_label = int(df.index.max()) + 1
    rows.index = pd.RangeIndex(first_label, first_label + len(rows))
    if not apply:
        # the parts, and the labels of the arcs they replace
        return rows, df.index[split]
    out = pd.concat([df.drop(index=df.index[split]), rows])
    # the cuts of each arc: its original row, its parts in order, its new nodes
    cuts = {
        "rows": df.iloc[split],
        "parts": pd.Series(rows.index.to_numpy()).groupby(part).agg(list).tolist(),
        "nodes": pd.Series(nodes).groupby(arcs).agg(list).tolist(),
    }
    return out, cuts


def _join_unused_cuts(
    data: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    cuts: dict | None,
    removed: pd.Index,
    added: gpd.GeoDataFrame,
    changed: pd.Index,
) -> tuple:
    """Join again the parts of a cut arc when they are all kept (not in removed),
    without change (not in changed), and their cut nodes meet no other arc (in
    data without removed, with added); returns the joined rows, the labels of
    their parts and the number of cuts kept"""
    none = (data.iloc[:0], data.index[:0])
    if cuts is None or not len(cuts["parts"]):
        return *none, 0
    sc = schema
    kept = ~data.index.isin(removed)
    degree = pd.concat(
        [
            data.loc[kept, sc.source],
            data.loc[kept, sc.target],
            added[sc.source],
            added[sc.target],
        ]
    ).value_counts()
    removed_set = set(removed.tolist()) | set(changed.tolist())
    join = np.array(
        [
            not any(p in removed_set for p in parts)
            and all(degree.get(n, 0) == 2 for n in nodes)
            for parts, nodes in zip(cuts["parts"], cuts["nodes"], strict=True)
        ],
        dtype=bool,
    )
    n_kept = int(sum(len(n) for n, j in zip(cuts["nodes"], join, strict=True) if not j))
    if not join.any():
        return *none, n_kept
    sel = [ps for ps, j in zip(cuts["parts"], join, strict=True) if j]
    parts = [p for ps in sel for p in ps]
    group = np.repeat(np.arange(len(sel)), [len(ps) for ps in sel])
    coords, idx = shapely.get_coordinates(
        np.asarray(data.loc[parts].geometry.array), include_z=True, return_index=True
    )
    line = group[idx]
    # the first point of a part is the last one of the previous part
    first_of_part = np.r_[True, idx[1:] != idx[:-1]]
    first_of_line = np.r_[True, line[1:] != line[:-1]]
    keep = ~first_of_part | first_of_line
    lines = shapely.linestrings(coords[keep], indices=line[keep])
    rows = cuts["rows"].iloc[np.flatnonzero(join)].copy()
    rows[sc.source] = data.loc[[ps[0] for ps in sel], sc.source].to_numpy()
    rows[sc.target] = data.loc[[ps[-1] for ps in sel], sc.target].to_numpy()
    rows = rows.set_geometry(gpd.GeoSeries(lines, index=rows.index, crs=data.crs))
    return rows, pd.Index(parts), n_kept


def _drop_short_links(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, opt: BikePathOptions
) -> tuple[gpd.GeoDataFrame, dict]:
    """Drop the bike paths shorter than short_length that are a dead end, or
    that join two roads open to cars and bikes when bikes can ride between their
    ends on the other arcs at most short_detour longer"""
    counts = {"short_links": 0, "short_dead_ends": 0, "short_cleabs": []}
    if opt.short_length <= 0:
        return df, counts
    sc = schema
    src = df[sc.source].to_numpy(dtype="int64")
    tgt = df[sc.target].to_numpy(dtype="int64")
    # the GEOS length is 2D
    length = shapely.length(np.asarray(df.geometry.values))

    no_car, no_bike = is_false(df[sc.acces_vl]), is_false(df[sc.acces_velo])
    dedicated = (
        df[sc.nature_detaillee].isin(sc.bike_paths).fillna(False).to_numpy(bool)
        & no_car
    )
    road = ~dedicated & ~no_bike & ~no_car
    road_nodes = np.union1d(src[road], tgt[road])
    degree = pd.Series(np.concatenate([src, tgt])).value_counts()
    short = dedicated & (length < opt.short_length)
    dead = short & (
        (degree.reindex(src).to_numpy() == 1) | (degree.reindex(tgt).to_numpy() == 1)
    )
    link = short & ~dead & np.isin(src, road_nodes) & np.isin(tgt, road_nodes)

    drop = dead.copy()
    if link.any():
        # bike routes between the ends of the links, without any of them, in the
        # directions the link is open to
        # bikes ride along the geometry unless False, against it unless True
        forward_ok = ~is_false(df[sc.dir_velo])
        backward_ok = ~is_true(df[sc.dir_velo])
        ride = ~no_bike & ~link
        along, against = ride & forward_ok, ride & backward_ok
        graph = pg.PandasGraph(
            pd.Series(np.concatenate([src[along], tgt[against]])),
            pd.Series(np.concatenate([tgt[along], src[against]])),
            weights=pd.Series(np.concatenate([length[along], length[against]])),
            directed=True,
        )
        nodes = np.asarray(graph.nodes)
        ok = np.ones(len(df), bool)
        pos = np.flatnonzero(link)
        for forward in (True, False):
            # the links open this way
            p = pos[(forward_ok if forward else backward_ok)[pos]]
            a, b = (src[p], tgt[p]) if forward else (tgt[p], src[p])
            inside = np.isin(a, nodes) & np.isin(b, nodes)
            ok[p[~inside]] = False
            p, a, b = p[inside], a[inside], b[inside]
            if not len(p):
                continue
            idx = pd.MultiIndex.from_arrays([a, b])
            limit = pd.Series(length[p] + opt.short_detour, index=idx)
            found = graph.shortest_distances(idx, limit=limit)
            reach = np.zeros(len(p), bool)
            reach[pd.Index(idx).get_indexer(found.index)] = True
            ok[p[~reach]] = False
        drop |= link & ok
        counts["short_links"] = int((link & ok).sum())
    counts["short_dead_ends"] = int(dead.sum())
    counts["short_cleabs"] = df["cleabs"].to_numpy()[drop].tolist()
    return df.loc[~drop], counts


def _empty_counts() -> dict:
    return {
        "paths": 0,
        "no_road": 0,
        "too_far": 0,
        "other_level": 0,
        "walk": 0,
        "few_lanes": 0,
        "accepted": 0,
        "skip_paths": 0,
        "skip_accepted": 0,
        "arcs_dropped": 0,
        "connectors_dropped": 0,
        "km_dropped": 0.0,
        "dropped_cleabs": [],
        "lanes": 0,
        "lanes_kept": 0,
        "two_way": 0,
        "reconnected": 0,
        "split": 0,
        "arcs_added": 0,
        "short_links": 0,
        "short_dead_ends": 0,
        "short_cleabs": [],
        "departures": 0,
        "departure_cuts": 0,
        "facing_paths": 0,
        "facing_accepted": 0,
        "road_cuts": 0,
    }


class _PathTransfer(Arcs):
    """Transfer of the dedicated ways to the roads: compares their paths, sets the
    lanes of the roads and reconnects the ways left, on the arrays of the arcs"""

    def __init__(
        self,
        df: gpd.GeoDataFrame,
        schema: BDTopoRouteSchema,
        kind: str,
        links: tuple[np.ndarray, np.ndarray],
    ):
        sc = self.schema = schema
        self.kind = kind
        # pairs of nodes joined by the network outside this part
        self.links = links
        super().__init__(df, schema)
        self.cleabs = df["cleabs"].to_numpy()
        self.crs = df.crs
        self.level = (
            df[sc.position_sol].astype("double[pyarrow]").fillna(0).to_numpy(float)
        )
        self.nature = df[sc.nature_detaillee].to_numpy(dtype=object, na_value=None)

        self.access = df[[sc.acces_pieton, sc.acces_velo]]
        self.walk = ~is_false(df[sc.acces_pieton])
        # sentiers: the roads that get one are opened to walk, not refused
        self.sentier = np.zeros(len(df), dtype=bool)
        if "nature" in df and kind == "bike":
            self.sentier = df["nature"].eq("Sentier").fillna(False).to_numpy(bool)
        self.dedicated, self.target = _dedicated_masks(df, schema, kind)
        self.lane_cols = (
            schema.amenagement_cyclable if kind == "bike" else schema.voie_bus
        )
        self.dir_tc = df[sc.dir_transit].to_numpy(dtype=object, na_value=None)
        self.lane_types = {
            side: df[cols["type"]].to_numpy(dtype=object, na_value=None)
            for side, cols in self.lane_cols.items()
        }

        target = np.flatnonzero(self.target)
        self._near = {}
        self.road_nodes = np.unique(
            np.concatenate([self.src[target], self.tgt[target]])
        )

    def _lookup(self, arcs: np.ndarray) -> pd.Series:
        """Position of the shortest arc between two nodes, by (min, max) node"""
        u = np.minimum(self.src[arcs], self.tgt[arcs])
        v = np.maximum(self.src[arcs], self.tgt[arcs])
        k = pd.DataFrame({"u": u, "v": v, "len": self.length[arcs], "arc": arcs})
        k = k.sort_values("len", kind="stable").drop_duplicates(["u", "v"])
        return k.set_index(["u", "v"])["arc"]

    @staticmethod
    def _flat(paths: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        arr = pa.array(paths["path"])
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        return arr.flatten().to_numpy(), arr.offsets.to_numpy()

    @staticmethod
    def _path_arcs(flat: np.ndarray, offs: np.ndarray, lookup: pd.Series) -> list:
        """Arcs of each path, from the flat node ids and offsets of the paths, in
        one lookup"""
        last = np.zeros(len(flat), bool)
        last[offs[1:] - 1] = True
        first = np.flatnonzero(~last)
        a, b = flat[first], flat[first + 1]
        idx = pd.MultiIndex.from_arrays([np.minimum(a, b), np.maximum(a, b)])
        arcs = lookup.reindex(idx).to_numpy().astype(int)
        # each path has one arc less than nodes
        return np.split(arcs, (offs[1:-1] - np.arange(1, len(offs) - 1)))

    # ------------------------------------------------------------------------------
    # entries and paths

    def entries(self, snap: float) -> tuple[dict, dict, np.ndarray]:
        """Road node of each entry of the bike paths, the length to it, and the
        connectors"""
        ded = np.flatnonzero(self.dedicated)
        nodes = np.union1d(self.src[ded], self.tgt[ded])
        on_road = nodes[np.isin(nodes, self.road_nodes)]
        entry = pd.Series(on_road, index=on_road, dtype="int64")
        link = pd.Series(0.0, index=on_road)

        # connectors: a short bike path between a road node and a bike path node;
        # the shortest one of each bike path node (the first on equal lengths)
        short = ded[self.length[ded] < snap]
        s_road = np.isin(self.src[short], self.road_nodes)
        t_road = np.isin(self.tgt[short], self.road_nodes)
        one = s_road ^ t_road
        connectors = short[one]
        sr = s_road[one]
        c = pd.DataFrame(
            {
                "p": np.where(sr, self.tgt[connectors], self.src[connectors]),
                "r": np.where(sr, self.src[connectors], self.tgt[connectors]),
                "len": self.length[connectors],
            }
        )
        c = c.loc[~c["p"].isin(entry.index)]
        c = c.sort_values(["p", "len"], kind="stable").drop_duplicates("p")
        entry = pd.concat([entry, pd.Series(c["r"].to_numpy(), index=c["p"])])
        link = pd.concat([link, pd.Series(c["len"].to_numpy(), index=c["p"])])

        # points of the roads facing the nodes of the bike paths left, before the
        # road nodes: a bike path often ends on a side road
        facing = getattr(self, "facing", pd.Series(dtype="int64"))
        entry = pd.concat([entry[~entry.index.isin(facing.index)], facing])
        link = link[~link.index.isin(facing.index)]
        link = pd.concat([link, pd.Series(0.0, index=facing.index)])

        # free bike path ends close to a road node
        paths = np.setdiff1d(ded, connectors)
        degree = pd.Series(np.concatenate([self.src[paths], self.tgt[paths]]))
        degree = degree.value_counts()
        free = degree.index[(degree == 1).to_numpy()].to_numpy(dtype="int64")
        free = free[~np.isin(free, entry.index)]
        if len(free) and snap > 0:
            entry, link = self._nearest_road_nodes(free, snap, entry, link)

        # departures: where a dedicated way leaves a road, joined to the nearest
        # road node (the part along the road is compared alone)
        dep = np.asarray(getattr(self, "departures", []), dtype="int64")
        dep = dep[~np.isin(dep, entry.index)]
        if len(dep):
            entry, link = self._nearest_road_nodes(
                dep, 2 * self.max_distance, entry, link
            )
        self.paths = paths
        self.path_lookup = self._lookup(paths)
        entry_of = dict(zip(entry.index.tolist(), entry.tolist(), strict=True))
        link_len = dict(zip(link.index.tolist(), link.tolist(), strict=True))
        return entry_of, link_len, connectors

    def _nearest_road_nodes(self, nodes, max_distance, entry, link):
        """The nearest road node of each node within max_distance, added to the
        entries and their link lengths"""
        points = gpd.GeoSeries(self.node_points(nodes), index=nodes)
        roads = gpd.GeoSeries(self.node_points(self.road_nodes), index=self.road_nodes)
        found = gh.nearest_points(points, roads, max_distance=max_distance)
        found = found.dropna(subset=["target"])
        entry = pd.concat(
            [
                entry,
                pd.Series(found["target"].to_numpy(dtype="int64"), index=found.index),
            ]
        )
        link = pd.concat([link, found["distance"]])
        return entry, link

    def candidate_paths(
        self, entry_of: dict, link_len: dict, connectors: np.ndarray, skip: int = 0
    ) -> pd.DataFrame:
        """Bike paths between entries with at most skip entries inside: their
        arcs, the road nodes of their ends, their length with the links to the
        roads and their number of entries inside, shortest first, one for each
        pair of road nodes and number of entries inside"""
        paths = self.paths
        graph = pg.PandasGraph(
            pd.Series(self.src[paths]),
            pd.Series(self.tgt[paths]),
            weights=pd.Series(self.length[paths]),
            directed=False,
        )
        comp = graph.components()
        ent = comp.loc[comp.index.isin(list(entry_of))]
        ent = ent.rename("comp").rename_axis("node").reset_index()
        pairs = ent.merge(ent, on="comp", suffixes=("_u", "_v"))
        pairs = pairs.loc[pairs["node_u"] < pairs["node_v"]]
        columns = ["arcs", "u", "v", "length", "inside"]
        if pairs.empty:
            return pd.DataFrame(columns=columns)
        dp = graph.shortest_paths(
            pd.MultiIndex.from_arrays(
                [pairs["node_u"].to_numpy(), pairs["node_v"].to_numpy()]
            )
        )
        flat, offs = self._flat(dp)
        pair = np.repeat(np.arange(len(dp)), np.diff(offs))
        interior = np.ones(len(flat), bool)
        interior[offs[:-1]] = False
        interior[offs[1:] - 1] = False
        is_entry = np.isin(flat, np.fromiter(entry_of, dtype="int64"))
        inside = np.bincount(pair[interior & is_entry], minlength=len(dp))

        path_arcs = self._path_arcs(flat, offs, self.path_lookup)
        keep = np.flatnonzero(inside <= skip)
        u = dp.index.get_level_values(0).to_numpy()[keep]
        v = dp.index.get_level_values(1).to_numpy()[keep]
        entry = pd.Series(entry_of)
        link = pd.Series(link_len)
        ru, rv = entry.reindex(u).to_numpy(), entry.reindex(v).to_numpy()
        total = (
            dp["cost"].to_numpy(dtype=float)[keep]
            + link.reindex(u).to_numpy()
            + link.reindex(v).to_numpy()
        )
        ok = ru != rv
        keep, ru, rv, total = keep[ok], ru[ok], rv[ok], total[ok]
        res = pd.DataFrame(
            {
                "arcs": [path_arcs[i] for i in keep],
                "u": np.minimum(ru, rv),
                "v": np.maximum(ru, rv),
                "length": total,
                "inside": inside[keep].astype(int),
            },
            columns=columns,
        )
        res = res.loc[~self._only_link(res)].sort_values("length", kind="stable")
        return res.drop_duplicates(["inside", "u", "v"]).reset_index(drop=True)

    def _only_link(self, paths: pd.DataFrame) -> np.ndarray:
        """Paths that meet a road joined to the roads of their ends by bike paths
        only: without them, this road would leave the network"""
        if paths.empty:
            return np.zeros(0, dtype=bool)
        rest = np.flatnonzero(~self.dedicated)
        part = pg.PandasGraph(
            pd.Series(np.r_[self.src[rest], self.links[0]]),
            pd.Series(np.r_[self.tgt[rest], self.links[1]]),
            directed=False,
        ).components()
        arcs = paths["arcs"].tolist()
        path = np.repeat(np.arange(len(arcs)), [len(a) for a in arcs])
        arcs = np.concatenate(arcs).astype(int)
        path, node = np.r_[path, path], np.r_[self.src[arcs], self.tgt[arcs]]
        on_road = np.isin(node, self.road_nodes)
        path, node = path[on_road], node[on_road]
        other = (
            part.reindex(node).to_numpy()
            != (part.reindex(paths["u"].to_numpy()).to_numpy()[path])
        )
        return np.bincount(path[other], minlength=len(paths)) > 0

    # ------------------------------------------------------------------------------
    # comparison

    def candidates(self, paths: pd.DataFrame, passe: int) -> gpd.GeoDataFrame:
        """Inspection table of the paths of the last comparison: their arcs,
        the reason of the refusal (``self.status``), their cleabs"""
        arcs = paths["arcs"].tolist()
        n = np.array([len(a) for a in arcs], dtype=int)
        flat = np.concatenate(arcs).astype(int) if len(arcs) else np.array([], int)
        geometry = shapely.multilinestrings(
            self.geo[flat], indices=np.repeat(np.arange(len(arcs)), n)
        )
        status = np.asarray(self.status, dtype=object)
        reason = np.where(status == "accepted", None, status)
        cleabs = self.cleabs
        return inspection.candidates(
            geometry,
            reason,
            [cleabs[np.asarray(a, dtype=int)].tolist() for a in arcs],
            length=paths["length"].to_numpy(dtype="float64"),
            passe=str(passe),
            crs=self.crs,
        )

    def compare(
        self, candidates: pd.DataFrame, opt: BikePathOptions
    ) -> tuple[list, dict, list]:
        """Accepted paths (bike path arcs, road arcs), refusal counts, and the
        lanes (road arc, side, type), first path first; the status of each
        candidate is in ``self.status``"""
        reasons = ["no_road", "too_far", "other_level", "walk", "few_lanes"]
        refused = dict.fromkeys(reasons, 0)
        accepted, lanes = [], []
        self.status = np.full(len(candidates), "accepted", dtype=object)
        if candidates.empty:
            return accepted, refused | {"accepted": 0}, lanes
        idx = pd.MultiIndex.from_arrays(
            [candidates["u"].to_numpy(), candidates["v"].to_numpy()]
        )
        limit = pd.Series(candidates["length"].to_numpy() * opt.max_ratio, index=idx)
        near = self._near_roads(opt.max_distance)
        if len(near):
            roads = pg.PandasGraph(
                pd.Series(self.src[near]),
                pd.Series(self.tgt[near]),
                weights=pd.Series(self.length[near]),
                directed=False,
            )
            inside = np.isin(idx.get_level_values(0), roads.nodes) & np.isin(
                idx.get_level_values(1), roads.nodes
            )
            road_paths = roads.shortest_paths(idx[inside], limit=limit[inside])
            flat, offs = self._flat(road_paths)
            road_arcs = self._path_arcs(flat, offs, self._lookup(near))
        else:
            road_paths, road_arcs = pd.DataFrame(index=idx[:0]), []
        found = pd.Index(idx).get_indexer(road_paths.index)
        status = self.status
        status[:] = "no_road"
        if not len(found):
            refused["no_road"] = len(candidates)
            refused["accepted"] = 0
            return accepted, refused, lanes

        # flat arcs of the candidates with a road path: bike arcs and road arcs
        cand = np.asarray(found)
        bike_lists = candidates["arcs"].to_numpy()[cand]
        n_bike = np.array([len(a) for a in bike_lists])
        n_road = np.array([len(a) for a in road_arcs])
        bc = np.repeat(np.arange(len(cand)), n_bike)
        ba = np.concatenate(bike_lists).astype(int)
        rc = np.repeat(np.arange(len(cand)), n_road)
        ra = np.concatenate(road_arcs).astype(int)
        bike_geom = np.array(
            [shapely.union_all(self.geo[a]) for a in bike_lists], dtype=object
        )
        road_geom = shapely.multilinestrings(self.geo[ra], indices=rc)
        dist = _in_threads(
            shapely.hausdorff_distance, bike_geom, road_geom, densify=0.1
        )
        too_far = dist > opt.max_distance

        # nearest bike arc of each road arc (from its middle): level and lanes
        pairs = pd.DataFrame({"c": rc, "road": ra, "k": np.arange(len(ra))}).merge(
            pd.DataFrame({"c": bc, "bike": ba}), on="c"
        )
        mids = shapely.line_interpolate_point(self.geo[ra], 0.5, normalized=True)
        pairs["d"] = shapely.distance(
            mids[pairs["k"].to_numpy()], self.geo[pairs["bike"].to_numpy()]
        )
        first = pairs.sort_values(["k", "d"], kind="stable").drop_duplicates("k")
        nearest = first.sort_values("k")["bike"].to_numpy()
        other = self.level[nearest] != self.level[ra]
        other_len = np.bincount(
            rc, weights=np.where(other, self.length[ra], 0), minlength=len(cand)
        )
        other_level = other_len > opt.level_length
        if self.kind == "bike":
            walkable = self.walk[ba] & ~self.sentier[ba]
            walk_bike = np.bincount(bc, weights=walkable, minlength=len(cand)) > 0
            road_closed = np.bincount(rc, weights=~self.walk[ra], minlength=len(cand))
            walk = walk_bike & (road_closed > 0)
        else:
            walk = np.zeros(len(cand), dtype=bool)
        sides = self._sides_all(bike_geom, rc, ra, opt)
        along = np.bincount(
            sides["c"].to_numpy(),
            weights=self.length[sides["arc"].to_numpy()],
            minlength=len(cand),
        )
        total = np.bincount(rc, weights=self.length[ra], minlength=len(cand))
        few = along < opt.path_cover * total

        # the first reason of each refusal, in order
        state = np.select(
            [too_far, other_level, walk, few],
            ["too_far", "other_level", "walk", "few_lanes"],
            "accepted",
        )
        status[cand] = state
        for reason in reasons:
            refused[reason] = int((status == reason).sum())
        # in the order of the candidates: the first lane set on a side is kept
        ok = np.flatnonzero(state == "accepted")
        ok = ok[np.argsort(cand[ok], kind="stable")]
        road_split = np.split(ra, np.cumsum(n_road)[:-1])
        bike_split = np.split(ba, np.cumsum(n_bike)[:-1])
        accepted = [(bike_split[k], road_split[k]) for k in ok]

        # lanes of the accepted paths, path after path, in the order of the roads
        kinds = self._lane_types(bc, ba)
        sens = self._lane_directions_all(ra, nearest)
        sides = sides.loc[np.isin(sides["c"].to_numpy(), ok)].copy()
        sides["order"] = cand[sides["c"].to_numpy()]
        sides = sides.sort_values(["order", "j"], kind="stable")
        lanes = list(
            zip(
                sides["arc"].tolist(),
                sides["side"].tolist(),
                kinds[sides["c"].to_numpy()].tolist(),
                sides["offset"].tolist(),
                sens[sides["k"].to_numpy()].tolist(),
                strict=True,
            )
        )
        refused["accepted"] = len(accepted)
        return accepted, refused, lanes

    def _lane_types(self, bc: np.ndarray, ba: np.ndarray) -> np.ndarray:
        """Type of the dedicated ways of each candidate: Bus for buses; for bikes
        the type of the longest length, the first one in alphabetical order on
        equal lengths"""
        n = int(bc.max()) + 1 if len(bc) else 0
        if self.kind == "bus":
            return np.full(n, "Bus", dtype=object)
        t = pd.DataFrame(
            {"c": bc, "t": pd.Series(self.nature[ba]).astype(str), "l": self.length[ba]}
        )
        t = t.groupby(["c", "t"], as_index=False)["l"].sum()
        t = t.sort_values(["c", "l", "t"], ascending=[True, False, True])
        return t.drop_duplicates("c").set_index("c")["t"].reindex(range(n)).to_numpy()

    def _lane_directions_all(self, ra: np.ndarray, nearest: np.ndarray) -> np.ndarray:
        """Direction of the lane on each road arc, relative to its geometry: None
        (both ways) for bike lanes; for bus lanes the direction of buses on the
        nearest bus arc, True along the road, False against it, None both ways"""
        out = np.full(len(ra), None, dtype=object)
        if self.kind == "bike" or not len(ra):
            return out
        road = gh.end_coordinates(gpd.GeoSeries(self.geo[ra])).to_numpy()
        bus = gh.end_coordinates(gpd.GeoSeries(self.geo[nearest])).to_numpy()
        v_road, v_bus = road[:, 2:] - road[:, :2], bus[:, 2:] - bus[:, :2]
        same = (v_road * v_bus).sum(axis=1) > 0
        d = self.dir_tc[nearest]
        known = np.array([x is not None for x in d], dtype=bool)
        out[known] = [
            bool(x) == bool(y) for x, y in zip(d[known], same[known], strict=True)
        ]
        return out

    def _sides_all(self, bike_geom, rc, ra, opt) -> pd.DataFrame:
        """Roads that the dedicated way of each candidate runs along: points of the
        way every 2 m, closer than max_distance, at most angle degrees from the
        road, over at least cover of the road length; for each such road its side
        and offset (median distance of the points). Columns c (candidate), j
        (rank of the road in its path), k (position in the flat road arcs), arc,
        side, offset"""
        # typed: the callers use the columns as indices, even without any row
        empty = pd.DataFrame(
            {
                "c": np.empty(0, dtype=int),
                "j": np.empty(0, dtype=int),
                "k": np.empty(0, dtype=int),
                "arc": np.empty(0, dtype=int),
                "side": np.empty(0, dtype=object),
                "offset": np.empty(0, dtype=float),
            }
        )
        sides = list(self.lane_cols)  # gauche, droit
        parts, owner = shapely.get_parts(
            shapely.segmentize(bike_geom, 2), return_index=True
        )
        coords, pidx = shapely.get_coordinates(parts, return_index=True)
        seg = np.flatnonzero(pidx[1:] == pidx[:-1])
        mid = (coords[seg + 1] + coords[seg]) / 2
        delta = coords[seg + 1] - coords[seg]
        ang = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180
        pc = owner[pidx[seg]]
        points = shapely.points(mid)
        # each point with each road arc of its candidate, closer than max_distance
        rank = np.arange(len(ra)) - np.repeat(
            np.cumsum(np.bincount(rc)) - np.bincount(rc), np.bincount(rc)
        )
        pairs = pd.DataFrame({"c": pc, "p": np.arange(len(pc))}).merge(
            pd.DataFrame({"c": rc, "k": np.arange(len(ra))}), on="c"
        )
        p, k = pairs["p"].to_numpy(), pairs["k"].to_numpy()
        g = self.geo[ra][k]
        d = _in_threads(shapely.distance, points[p], g)
        near = d <= opt.max_distance
        p, k, g, d = p[near], k[near], g[near], d[near]
        if not len(p):
            return empty
        L = shapely.length(g)
        pos = _in_threads(shapely.line_locate_point, g, points[p])
        interpolate = shapely.line_interpolate_point
        p0 = _in_threads(interpolate, g, np.clip(pos - 1, 0, L))
        p1 = _in_threads(interpolate, g, np.clip(pos + 1, 0, L))
        tx = shapely.get_x(p1) - shapely.get_x(p0)
        ty = shapely.get_y(p1) - shapely.get_y(p0)
        diff = np.abs(np.degrees(np.arctan2(ty, tx)) % 180 - ang[p])
        ok = np.minimum(diff, 180 - diff) <= opt.angle
        p, k, g, d = p[ok], k[ok], g[ok], d[ok]
        pos, tx, ty = pos[ok], tx[ok], ty[ok]
        if not len(p):
            return empty
        # 2 m bins of each road with a point of the way
        bins = (pos // 2).astype(int)
        covered = (
            pd.DataFrame({"k": k, "b": bins}).drop_duplicates().groupby("k").size()
        )
        covered = covered * 2 / np.maximum(self.length[ra][covered.index], 1e-9)
        on = _in_threads(interpolate, g, pos)
        px, py = mid[p, 0], mid[p, 1]
        cross = tx * (py - shapely.get_y(on)) - ty * (px - shapely.get_x(on))
        left = np.bincount(k[cross > 0], minlength=len(ra))
        right = np.bincount(k[cross < 0], minlength=len(ra))
        offset = pd.Series(d).groupby(k).median()
        res = pd.DataFrame({"k": covered.index, "cover": covered.to_numpy()})
        res = res.loc[res["cover"] >= opt.cover]
        kk = res["k"].to_numpy()
        return pd.DataFrame(
            {
                "c": rc[kk],
                "j": rank[kk],
                "k": kk,
                "arc": ra[kk],
                "side": np.where(left[kk] >= right[kk], sides[0], sides[1]),
                "offset": offset.reindex(kk).round(1).to_numpy(),
            }
        )

    def _near_roads(self, distance: float) -> np.ndarray:
        """Positions of the roads within distance of the bike paths over their
        whole length (points every 5 m): a road path through a farther road
        fails the Hausdorff distance, so that the shortest road path is not
        drawn away by a shorter road farther from the bike path, and the
        shortest paths on these roads only are much faster; computed once for
        each distance"""
        if distance not in self._near:
            self._near[distance] = self._compute_near_roads(distance)
        return self._near[distance]

    def _compute_near_roads(self, distance: float) -> np.ndarray:
        target = np.flatnonzero(self.target)
        tree = shapely.STRtree(self.geo[self.dedicated])
        # the ends first: they leave few roads to cover with points
        near = target
        for end in (0, -1):
            points = shapely.get_point(self.geo[near], end)
            near = near[geometry.near(points, tree, distance)]
        coords, arc = shapely.get_coordinates(
            shapely.segmentize(self.geo[near], 5), return_index=True
        )
        far = ~geometry.near(shapely.points(coords), tree, distance)
        return near[np.bincount(arc[far], minlength=len(near)) == 0]

    def removed_arcs(
        self, accepted: list, connectors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Positions of the bike paths of the accepted paths, and of their
        connectors left without bike path; the other connectors, such as a
        footbridge between two roads, are kept"""
        if not accepted:
            return np.array([], int), np.array([], int)
        removed = np.unique(np.concatenate([bike for bike, _ in accepted]))
        kept = np.setdiff1d(self.paths, removed)
        kept_nodes = np.union1d(self.src[kept], self.tgt[kept])
        connectors = np.asarray(connectors, dtype=int)
        on_road = np.isin(self.src[connectors], self.road_nodes)
        path_end = np.where(on_road, self.tgt[connectors], self.src[connectors])
        gone = np.isin(path_end, np.union1d(self.src[removed], self.tgt[removed]))
        return removed, connectors[gone & ~np.isin(path_end, kept_nodes)]

    def set_lanes(self, data: gpd.GeoDataFrame, lanes: list) -> dict:
        """Lanes on the roads, unless the side has a lane of this kind: bike lanes
        both ways (bikes ride the road both ways), bus lanes in the direction of
        the bus way (buses ride the road in this direction too); with their
        offset"""
        done = set()
        new = {side: [] for side in self.lane_cols}
        kept = 0
        for arc, side, kind, offset, sens in lanes:
            if (arc, side) in done:
                continue
            done.add((arc, side))
            if self.lane_types[side][arc] is not None:
                kept += 1
                continue
            new[side].append((arc, kind, offset, sens))
        changed = 0
        for side, cols in self.lane_cols.items():
            if not new[side]:
                continue
            pos = np.array([x[0] for x in new[side]])
            labels = data.index[pos]
            data.loc[labels, cols["type"]] = [x[1] for x in new[side]]
            data.loc[labels, cols["decalage"]] = [x[2] for x in new[side]]
            sens = pd.array([x[3] for x in new[side]], dtype="boolean")
            data.loc[labels, cols["sens"]] = sens
            if self.kind == "bike":
                dir_col, opened = self.schema.dir_velo, sens.isna()
            else:
                # buses: both ways when the lane goes against the road direction
                dir_col = self.schema.dir_transit
                road = pd.array(data.loc[labels, dir_col], dtype="boolean")
                opened = (sens.isna() | (sens != road)).fillna(True)
            opened = np.asarray(opened, dtype=bool)
            changed += int(data.loc[labels[opened], dir_col].notna().sum())
            data.loc[labels[opened], dir_col] = pd.NA
        return {
            "lanes": sum(len(v) for v in new.values()),
            "lanes_kept": kept,
            "two_way": changed,
        }

    def open_roads(self, data: gpd.GeoDataFrame, accepted: list) -> dict:
        """Give the public access of the bike paths to the road arcs of their paths:
        those of a sentier are opened to walk, and those with a restricted access to
        the modes that all the bike paths are open to. The number of arcs changed"""
        sc = self.schema
        counts = {}
        for name, col in (("walk", sc.acces_pieton), ("bikes", sc.acces_velo)):
            access = self.access[col]
            public, closed = is_true(access), is_false(access)
            arcs = [np.array([], dtype=int)]
            for bike, road in accepted if self.kind == "bike" else []:
                sentier = self.sentier[bike] & self.walk[bike]
                if name == "walk" and sentier.any():
                    arcs.append(road)
                elif public[bike].all():
                    arcs.append(road[~closed[road]])
            arcs = np.unique(np.concatenate(arcs)).astype(int)
            changed = data.index[arcs[~public[arcs]]]
            data.loc[changed, col] = True
            counts[f"{name}_opened"] = len(changed)
        return counts

    def lost_nodes(
        self, accepted: list, drop: np.ndarray, connectors: np.ndarray
    ) -> pd.DataFrame:
        """Nodes of the dropped bike paths still met by a kept arc, that are not
        on a road nor joined to one by a kept connector, with the road arcs of
        their path: one row (node, arc) for each"""
        empty = pd.DataFrame({"node": np.array([], "int64"), "arc": np.array([], int)})
        if not len(drop) or not accepted:
            return empty
        keep = np.ones(len(self.src), dtype=bool)
        keep[drop] = False
        kept_nodes = np.union1d(self.src[keep], self.tgt[keep])
        kept_conn = np.setdiff1d(connectors, drop)
        joined = np.union1d(self.src[kept_conn], self.tgt[kept_conn])
        bike = [b for b, _ in accepted]
        road = [r for _, r in accepted]
        pb = np.repeat(np.arange(len(bike)), [len(b) for b in bike])
        bike = np.concatenate(bike).astype(int)
        nodes = pd.DataFrame(
            {"p": np.r_[pb, pb], "node": np.r_[self.src[bike], self.tgt[bike]]}
        ).drop_duplicates()
        n = nodes["node"].to_numpy()
        lost = (
            np.isin(n, kept_nodes) & ~np.isin(n, self.road_nodes) & ~np.isin(n, joined)
        )
        nodes = nodes.loc[lost]
        roads = pd.DataFrame(
            {
                "p": np.repeat(np.arange(len(road)), [len(r) for r in road]),
                "arc": np.concatenate(road).astype(int),
            }
        )
        res = nodes.merge(roads, on="p")[["node", "arc"]].drop_duplicates()
        return res.reset_index(drop=True)

    def reconnect(
        self,
        data: gpd.GeoDataFrame,
        lost: pd.DataFrame,
        accepted: list,
        drop: np.ndarray,
        snap: float,
    ) -> tuple:
        """Extend the kept arcs of the lost nodes to the nearest road of their
        path: to its end if closer than snap, else to a new node splitting it
        (new nodes numbered by road arc, then position along it). Returns the
        arcs, the counts, the parts of the split roads and their labels (the
        split roads are replaced by the caller)"""
        nodes_lost = lost["node"].nunique()
        counts = {"reconnected": int(nodes_lost), "split": 0, "arcs_added": 0}
        if not len(lost):
            return data, counts, data.iloc[:0], data.index[:0]
        sc = self.schema
        # the nearest road arc of each lost node (the smallest arc on a tie)
        node, arc = lost["node"].to_numpy(), lost["arc"].to_numpy()
        point = self.node_points(node)
        dist = shapely.distance(point, self.geo[arc])
        order = np.lexsort((arc, dist, node))
        first = order[np.r_[True, node[order][1:] != node[order][:-1]]]
        node, arc, point = node[first], arc[first], point[first]
        pos = shapely.line_locate_point(self.geo[arc], point)
        at_src = pos <= snap
        at_tgt = ~at_src & (self.length[arc] - pos <= snap)
        cut = ~at_src & ~at_tgt
        to_node = pd.Series(
            np.where(at_src, self.src[arc], self.tgt[arc]), index=node, dtype="int64"
        )

        # split roads: new nodes after the largest id, by arc and position
        c_arc, c_pos, c_node = arc[cut], pos[cut], node[cut]
        o = np.lexsort((c_pos, c_arc))
        c_arc, c_pos, c_node = c_arc[o], c_pos[o], c_node[o]
        next_id = int(max(self.src.max(), self.tgt.max())) + 1
        new_ids = next_id + np.arange(len(c_arc))
        to_node.loc[c_node] = new_ids
        new_point = pd.Series(
            shapely.line_interpolate_point(self.geo[c_arc], c_pos), index=new_ids
        )
        targets = np.unique(to_node.to_numpy())
        old = targets[~np.isin(targets, new_point.index)]
        points = pd.concat([pd.Series(self.node_points(old), index=old), new_point])

        # extend the kept arcs of each lost node to its connection point
        keep = np.ones(len(self.src), dtype=bool)
        keep[drop] = False
        src = data[sc.source].to_numpy(dtype="int64").copy()
        tgt = data[sc.target].to_numpy(dtype="int64").copy()
        ext_src = keep & np.isin(src, to_node.index)
        ext_tgt = keep & np.isin(tgt, to_node.index)
        new_src = np.where(ext_src, to_node.reindex(src).fillna(-1).to_numpy(), src)
        new_tgt = np.where(ext_tgt, to_node.reindex(tgt).fillna(-1).to_numpy(), tgt)
        touched = np.flatnonzero(ext_src | ext_tgt)
        geoms = data.geometry.to_numpy().copy()
        geoms[touched] = gh.extend_lines(
            gpd.GeoSeries(geoms[touched]),
            start=np.where(
                ext_src[touched], points.reindex(new_src[touched]).to_numpy(), None
            ),
            end=np.where(
                ext_tgt[touched], points.reindex(new_tgt[touched]).to_numpy(), None
            ),
        ).to_numpy()
        data = data.set_geometry(gpd.GeoSeries(geoms, index=data.index, crs=data.crs))
        data[sc.source] = pd.array(new_src.astype("int64"), dtype=data[sc.source].dtype)
        data[sc.target] = pd.array(new_tgt.astype("int64"), dtype=data[sc.target].dtype)

        rows, split = data.iloc[:0], data.index[:0]
        if len(c_arc):
            rows, split = _split_arcs(data, sc, c_arc, c_pos, new_ids, apply=False)
            counts["split"] = len(np.unique(c_arc))
            counts["arcs_added"] = len(c_arc)
        return data, counts, rows, split


def log_bike_paths(
    logger: logging.Logger, c: dict, options: BikePathOptions, left: int
) -> None:
    """Log the counts c of the step, with the number of arcs left"""
    logger.info(
        "bike_paths: %d sentiers along a road flagged as bike paths, %d roads "
        "opened to walk and %d to bikes",
        c["sentiers"],
        c["walk_opened"],
        c["bikes_opened"],
    )
    logger.info(
        "bike_paths: %d arcs dropped (%d bike paths, %.1f km, and %d connectors), "
        "on %d of %d paths between road nodes, and %d of %d paths past "
        "entries (skip %d); refused on the first pass: %d without a road path "
        "shorter than %g times on the roads near the bike paths, %d farther "
        "than %g m, %d on another level over more than %g m, %d closed to "
        "walk, %d with a lane on less than %g of the road path; %d lanes set "
        "(%d sides with a lane kept), %d one way streets opened both ways to "
        "bikes; %d of %d bike paths (%.1f km) left",
        c["arcs_dropped"],
        c["arcs_dropped"] - c["connectors_dropped"],
        c["km_dropped"],
        c["connectors_dropped"],
        c["accepted"],
        c["paths"],
        c["skip_accepted"],
        c["skip_paths"],
        options.skip,
        c["no_road"],
        options.max_ratio,
        c["too_far"],
        options.max_distance,
        c["other_level"],
        options.level_length,
        c["walk"],
        c["few_lanes"],
        options.path_cover,
        c["lanes"],
        c["lanes_kept"],
        c["two_way"],
        c["bike_paths"] - c["arcs_dropped"] + c["connectors_dropped"],
        c["bike_paths"],
        c["bike_paths_km"] - c["km_dropped"],
    )
    logger.info(
        "bike_paths: %d arcs added (%d by splitting %d roads, %d by cutting bike "
        "paths where they leave a road, of %d departures), %d nodes of paths "
        "reconnected to a road; %d short bike paths left dropped (shorter than "
        "%g m: %d dead ends, %d links between roads with a bike route at most "
        "%g m longer), %d arcs left",
        c["arcs_added"] + c["departure_cuts"],
        c["arcs_added"],
        c["split"],
        c["departure_cuts"],
        c["departures"],
        c["reconnected"],
        c["short_links"] + c["short_dead_ends"],
        options.short_length,
        c["short_dead_ends"],
        c["short_links"],
        options.short_detour,
        left,
    )
    logger.info(
        "bike_paths: %d of %d paths between the points of the roads facing the "
        "bike paths left, %d roads cut; %d sentiers left not bike paths",
        c["facing_accepted"],
        c["facing_paths"],
        c["road_cuts"],
        c.get("sentiers_left", 0),
    )
    if c["dropped_cleabs"]:
        logger.debug(
            "bike_paths: dropped cleabs %s",
            ", ".join(str(x) for x in c["dropped_cleabs"]),
        )
    if c["short_cleabs"]:
        logger.debug(
            "bike_paths: short bike paths dropped, cleabs %s",
            ", ".join(str(x) for x in c["short_cleabs"]),
        )


def log_bus_ways(
    logger: logging.Logger, c: dict, options: BikePathOptions, left: int
) -> None:
    """Log the counts c of the step, with the number of arcs left"""
    logger.info(
        "bus_ways: %d arcs dropped (%d bus ways, %.1f km, and %d connectors), "
        "on %d of %d paths between road nodes, and %d of %d paths past "
        "entries; refused on the first pass: %d without a road path, %d "
        "farther than %g m, %d on another level, %d with a lane on less than "
        "%g of the road path; %d bus lanes set (%d sides with a lane kept), %d "
        "roads opened both ways to buses",
        c["arcs_dropped"],
        c["arcs_dropped"] - c["connectors_dropped"],
        c["km_dropped"],
        c["connectors_dropped"],
        c["accepted"],
        c["paths"],
        c["skip_accepted"],
        c["skip_paths"],
        c["no_road"],
        c["too_far"],
        options.max_distance,
        c["other_level"],
        c["few_lanes"],
        options.path_cover,
        c["lanes"],
        c["lanes_kept"],
        c["two_way"],
    )
    logger.info(
        "bus_ways: %d arcs added (%d by splitting %d roads, %d by cutting bus "
        "ways where they leave a road, of %d departures), %d nodes of paths "
        "reconnected to a road, %d arcs left",
        c["arcs_added"] + c["departure_cuts"],
        c["arcs_added"],
        c["split"],
        c["departure_cuts"],
        c["departures"],
        c["reconnected"],
        left,
    )
    if c["dropped_cleabs"]:
        logger.debug(
            "bus_ways: dropped cleabs %s",
            ", ".join(str(x) for x in c["dropped_cleabs"]),
        )
