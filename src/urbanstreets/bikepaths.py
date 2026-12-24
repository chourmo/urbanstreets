"""Dedicated bike paths that run along a road become bike lanes of the road.

The bike network and the road network have different topologies: a bike path
meets side paths, branches and crossings where the road has none, and the
reverse. Paths are compared instead of arcs: between two nodes of the roads, the
shortest path on the bike paths and the shortest path on the roads open to cars
are similar when the road path is not much longer, stays close to the bike path
and is on the same level. The bike paths of a similar path are dropped, and the
roads that they run along get a bike lane on their side.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import shapely
from shapely.ops import substring

from urbanstreets.schema import BDTopoRouteSchema


@dataclass
class BikePathOptions:
    """Thresholds of the transfer of bike paths to the roads.

    Parameters
    ----------
    factor : float, default 1.25
        Maximum length of the road path, as a multiple of the length of the
        bike path between the same nodes.
    max_distance : float, default 30.0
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
    """

    factor: float = 1.25
    max_distance: float = 30.0
    snap: float = 10.0
    angle: float = 30.0
    cover: float = 0.5
    path_cover: float = 0.5
    level_length: float = 20.0
    skip: int = 1
    short_length: float = 20.0
    short_detour: float = 30.0


def transfer_bike_paths(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    options: BikePathOptions | None = None,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Transfer the dedicated bike paths that run along a road to the road.

    Entries are the nodes of the bike paths on a road open to cars, or joined to
    one by a bike path shorter than ``snap`` (a connector), or a free bike path
    end closer than ``snap`` to it. Between two consecutive entries of the bike
    paths (no other entry on the path between them), the shortest path on the
    bike paths and the shortest path on the roads open to cars and bikes closer
    than ``max_distance`` to a bike path are compared, both undirected: the road
    path is kept if it is at most ``factor`` times longer, within
    ``max_distance`` of the bike path (Hausdorff distance), on the same level
    (the roads on another level than the nearest bike path are shorter than
    ``level_length`` in all), open to walk if the bike path is, and if the bike
    path runs along at least ``path_cover`` of its length (``angle``,
    ``cover``). Then, for k up to ``skip``, the paths that run past k entries
    and have a bike path not transferred yet are compared the same way: a bike
    path refused alone is often transferred with its neighbour.

    The bike paths of the kept paths are dropped, with the connectors left
    without bike path. Each road of a kept path that the bike path runs along
    (``angle``, ``cover``) gets a bike lane on the side of the bike path, both
    ways, of the type of the bike path (the type of the longest length), unless
    it has a lane on this side already; bikes can then ride it both ways. Other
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
    net = _Network(df, schema)
    counts = {
        "bike_paths": int(net.dedicated.sum()),
        "bike_paths_km": float(net.length[net.dedicated].sum() / 1000),
    }
    if not net.dedicated.any():
        return df, counts | _empty_counts()

    entry_of, link_len, connectors = net.entries(opt.snap)
    candidates = net.candidate_paths(entry_of, link_len, connectors, opt.skip)
    first = candidates.loc[candidates["inside"] == 0].reset_index(drop=True)
    counts["paths"] = len(first)
    accepted, refused, lanes = net.compare(first, opt)
    counts |= refused
    counts["skip_paths"] = counts["skip_accepted"] = 0
    for k in range(1, opt.skip + 1):
        done = set(np.concatenate([b for b, _ in accepted] or [[]]).tolist())
        later = candidates.loc[candidates["inside"] == k]
        new = [not done.issuperset(arcs) for arcs in later["arcs"]]
        later = later.loc[new].reset_index(drop=True)
        more, _, more_lanes = net.compare(later, opt)
        counts["skip_paths"] += len(later)
        counts["skip_accepted"] += len(more)
        accepted, lanes = accepted + more, lanes + more_lanes

    removed, connectors_removed = net.removed_arcs(accepted, connectors)
    counts["arcs_dropped"] = len(removed) + len(connectors_removed)
    counts["connectors_dropped"] = len(connectors_removed)
    counts["km_dropped"] = float(net.length[removed].sum() / 1000)
    drop = np.concatenate([removed, connectors_removed]).astype(int)
    counts["dropped_cleabs"] = df["cleabs"].to_numpy()[drop].tolist()

    data = df.copy()
    counts |= net.set_lanes(data, lanes)
    lost = net.lost_nodes(accepted, drop, connectors)
    data, reconnected = net.reconnect(data, lost, accepted, drop, opt.snap)
    counts |= reconnected
    data = data.drop(index=df.index[drop])
    data, short = _drop_short_links(data, schema, opt)
    counts |= short
    return data, counts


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

    def closed(col):
        return df[col].eq(False).fillna(False).to_numpy(dtype=bool)

    no_car, no_bike = closed(sc.acces_vl), closed(sc.acces_velo)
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
        forward_ok = ~closed(sc.dir_velo)
        backward_ok = ~df[sc.dir_velo].eq(True).fillna(False).to_numpy(dtype=bool)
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
    }


class _Network:
    """Arrays of the arcs, by position, for the comparison of the paths"""

    def __init__(self, df: gpd.GeoDataFrame, schema: BDTopoRouteSchema):
        sc = self.schema = schema
        # a numpy array: shapely functions on the geopandas array go through pandas
        self.geom = np.asarray(df.geometry.values)
        self.geo = shapely.force_2d(self.geom)
        self.length = shapely.length(self.geo)
        self.src = df[sc.source].to_numpy(dtype="int64")
        self.tgt = df[sc.target].to_numpy(dtype="int64")
        self.level = (
            df[sc.position_sol].astype("double[pyarrow]").fillna(0).to_numpy(float)
        )
        self.nature = df[sc.nature_detaillee].to_numpy(dtype=object, na_value=None)

        def closed(col):
            return df[col].eq(False).fillna(False).to_numpy(dtype=bool)

        no_car = closed(sc.acces_vl)
        self.dedicated = (
            df[sc.nature_detaillee].isin(sc.bike_paths).fillna(False).to_numpy(bool)
            & no_car
        )
        self.walk = ~closed(sc.acces_pieton)
        self.target = ~self.dedicated & ~closed(sc.acces_velo) & ~no_car
        self.lane_types = {
            side: df[cols["type"]].to_numpy(dtype=object, na_value=None)
            for side, cols in schema.amenagement_cyclable.items()
        }

        target = np.flatnonzero(self.target)
        self._near = {}
        self.road_nodes = np.unique(
            np.concatenate([self.src[target], self.tgt[target]])
        )

        # node coordinates (with Z) from the arc ends
        start = shapely.get_point(self.geom, 0)
        end = shapely.get_point(self.geom, -1)
        nodes = pd.DataFrame(
            {
                "node": np.concatenate([self.src, self.tgt]),
                "point": np.concatenate([start, end]),
            }
        ).drop_duplicates("node")
        self.node_point = pd.Series(nodes["point"].to_numpy(), index=nodes["node"])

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
        road = set(self.road_nodes.tolist())
        nodes = np.union1d(self.src[ded], self.tgt[ded])
        entry_of = {n: n for n in nodes.tolist() if n in road}
        link_len = dict.fromkeys(entry_of, 0.0)

        # connectors: a short bike path between a road node and a bike path node
        short = ded[self.length[ded] < snap]
        s_road = np.isin(self.src[short], self.road_nodes)
        t_road = np.isin(self.tgt[short], self.road_nodes)
        one = s_road ^ t_road
        connectors = short[one]
        for a, sr in zip(connectors, s_road[one], strict=True):
            p, r = (self.tgt[a], self.src[a]) if sr else (self.src[a], self.tgt[a])
            if p not in entry_of or link_len[p] > self.length[a]:
                entry_of[p], link_len[p] = r, float(self.length[a])

        # free bike path ends close to a road node
        paths = np.setdiff1d(ded, connectors)
        degree = pd.Series(np.concatenate([self.src[paths], self.tgt[paths]]))
        degree = degree.value_counts()
        free = degree.index[(degree == 1).to_numpy()]
        free = np.array([n for n in free if n not in entry_of], dtype="int64")
        if len(free) and snap > 0:
            points = shapely.force_2d(self.node_point.loc[free].to_numpy())
            road_points = shapely.force_2d(
                self.node_point.loc[self.road_nodes].to_numpy()
            )
            tree = shapely.STRtree(road_points)
            fi, ri = tree.query_nearest(points, max_distance=snap, all_matches=False)
            for f, r in zip(fi, ri, strict=True):
                p = int(free[f])
                entry_of[p] = int(self.road_nodes[r])
                link_len[p] = float(shapely.distance(points[f], road_points[r]))
        self.paths = paths
        self.path_lookup = self._lookup(paths)
        return entry_of, link_len, connectors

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

        rows = []
        path_arcs = self._path_arcs(flat, offs, self.path_lookup)
        for i in np.flatnonzero(inside <= skip):
            u, v = dp.index[i]
            ru, rv = entry_of[u], entry_of[v]
            if ru == rv:
                continue
            arcs = path_arcs[i]
            total = float(dp["cost"].iloc[i]) + link_len[u] + link_len[v]
            rows.append((arcs, min(ru, rv), max(ru, rv), total, int(inside[i])))
        res = pd.DataFrame(rows, columns=columns)
        res = res.sort_values("length", kind="stable")
        return res.drop_duplicates(["inside", "u", "v"]).reset_index(drop=True)

    # ------------------------------------------------------------------------------
    # comparison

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
        limit = pd.Series(candidates["length"].to_numpy() * opt.factor, index=idx)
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
        found = dict(
            zip(
                pd.Index(idx).get_indexer(road_paths.index),
                range(len(road_paths)),
                strict=True,
            )
        )

        for c, arcs in enumerate(candidates["arcs"]):
            if c not in found:
                refused["no_road"] += 1
                self.status[c] = "no_road"
                continue
            j = found[c]
            road = road_arcs[j]
            bike = np.asarray(arcs, dtype=int)
            bike_geom = shapely.union_all(self.geo[bike])
            dist = shapely.hausdorff_distance(
                bike_geom, shapely.union_all(self.geo[road]), densify=0.1
            )
            if dist > opt.max_distance:
                refused["too_far"] += 1
                self.status[c] = "too_far"
                continue
            mids = shapely.line_interpolate_point(self.geo[road], 0.5, normalized=True)
            nearest = shapely.distance(mids[:, None], self.geo[bike][None, :])
            nearest = bike[nearest.argmin(axis=1)]
            other = self.level[nearest] != self.level[road]
            if self.length[road][other].sum() > opt.level_length:
                refused["other_level"] += 1
                self.status[c] = "other_level"
                continue
            if self.walk[bike].any() and not self.walk[road].all():
                refused["walk"] += 1
                self.status[c] = "walk"
                continue
            sides = self._sides(bike_geom, road, opt)
            along = self.length[[arc for arc, _ in sides]].sum()
            if along < opt.path_cover * self.length[road].sum():
                refused["few_lanes"] += 1
                self.status[c] = "few_lanes"
                continue
            accepted.append((bike, road))
            kind = self._lane_type(bike)
            for arc, side in sides:
                lanes.append((arc, side, kind))
        refused["accepted"] = len(accepted)
        return accepted, refused, lanes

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
        near = tree.query(self.geo[target], predicate="dwithin", distance=distance)
        near = target[np.unique(near[0])]
        coords, arc = shapely.get_coordinates(
            shapely.segmentize(self.geo[near], 5), return_index=True
        )
        found = tree.query(
            shapely.points(coords), predicate="dwithin", distance=distance
        )
        far = np.ones(len(coords), bool)
        far[found[0]] = False
        return near[np.bincount(arc[far], minlength=len(near)) == 0]

    def _lane_type(self, bike: np.ndarray) -> str:
        """Type of the bike paths: the type of the longest length, the first one
        in alphabetical order on equal lengths"""
        lengths = {}
        for kind, length in zip(self.nature[bike], self.length[bike], strict=True):
            lengths[str(kind)] = lengths.get(str(kind), 0.0) + length
        return max(sorted(lengths), key=lengths.__getitem__)

    def _sides(self, bike_geom, road: np.ndarray, opt: BikePathOptions) -> list:
        """(road arc, side) of the roads that the bike path runs along: points of
        the bike path every 2 m, closer than max_distance, at most angle degrees
        from the road, over at least cover of the road length"""
        line = shapely.segmentize(bike_geom, 2)
        coords = [
            shapely.get_coordinates(p)
            for p in shapely.get_parts(line)
            if shapely.get_num_points(p) > 1
        ]
        mid = np.concatenate([(c[1:] + c[:-1]) / 2 for c in coords])
        ang = np.concatenate(
            [np.degrees(np.arctan2(*(c[1:] - c[:-1])[:, ::-1].T)) % 180 for c in coords]
        )
        points = shapely.points(mid)
        sides = list(self.schema.amenagement_cyclable)  # gauche, droit
        # all (point, road) pairs closer than max_distance, at once
        geos = self.geo[road]
        lengths = shapely.length(geos)
        if len(points) * len(geos) <= 1_000_000:
            dist = shapely.distance(points[:, None], geos[None, :])
            pi, rj = np.nonzero(dist <= opt.max_distance)
        else:
            # long paths: a spatial index instead of a large distance matrix
            pi, rj = shapely.STRtree(geos).query(
                points, predicate="dwithin", distance=opt.max_distance
            )
        if not len(pi):
            return []
        g, L = geos[rj], lengths[rj]
        pos = shapely.line_locate_point(g, points[pi])
        p0 = shapely.line_interpolate_point(g, np.clip(pos - 1, 0, L))
        p1 = shapely.line_interpolate_point(g, np.clip(pos + 1, 0, L))
        tx = shapely.get_x(p1) - shapely.get_x(p0)
        ty = shapely.get_y(p1) - shapely.get_y(p0)
        diff = np.abs(np.degrees(np.arctan2(ty, tx)) % 180 - ang[pi])
        ok = np.minimum(diff, 180 - diff) <= opt.angle
        if not ok.any():
            return []
        pi, rj, pos, tx, ty, g = pi[ok], rj[ok], pos[ok], tx[ok], ty[ok], g[ok]
        # 2 m bins of each road with a point of the bike path
        bins = (pos // 2).astype(int)
        keys = np.unique(rj * (bins.max() + 1) + bins)
        covered = np.bincount(keys // (bins.max() + 1), minlength=len(road)) * 2
        covered = covered / np.maximum(lengths, 1e-9)
        on = shapely.line_interpolate_point(g, pos)
        px, py = mid[pi, 0], mid[pi, 1]
        cross = tx * (py - shapely.get_y(on)) - ty * (px - shapely.get_x(on))
        left = np.bincount(rj[cross > 0], minlength=len(road))
        right = np.bincount(rj[cross < 0], minlength=len(road))
        has = np.bincount(rj, minlength=len(road)) > 0
        return [
            (arc, sides[0] if left[j] >= right[j] else sides[1])
            for j, arc in enumerate(road)
            if has[j] and covered[j] >= opt.cover
        ]

    # ------------------------------------------------------------------------------
    # changes

    def removed_arcs(
        self, accepted: list, connectors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Positions of the bike paths of the accepted paths, and of the
        connectors left without bike path"""
        if not accepted:
            return np.array([], int), np.array([], int)
        removed = np.unique(np.concatenate([bike for bike, _ in accepted]))
        kept = np.setdiff1d(self.paths, removed)
        kept_nodes = set(self.src[kept].tolist()) | set(self.tgt[kept].tolist())
        road = set(self.road_nodes.tolist())
        orphans = [
            a
            for a in connectors
            if (self.tgt[a] if self.src[a] in road else self.src[a]) not in kept_nodes
        ]
        return removed, np.array(orphans, int)

    def set_lanes(self, data: gpd.GeoDataFrame, lanes: list) -> dict:
        """Bike lanes on the roads, both ways, unless the side has a lane"""
        done = set()
        new = {side: [] for side in self.schema.amenagement_cyclable}
        kept = 0
        for arc, side, kind in lanes:
            if (arc, side) in done:
                continue
            done.add((arc, side))
            if self.lane_types[side][arc] is not None:
                kept += 1
                continue
            new[side].append((arc, kind))
        arcs = set()
        for side, cols in self.schema.amenagement_cyclable.items():
            if not new[side]:
                continue
            pos = np.array([a for a, _ in new[side]])
            labels = data.index[pos]
            data.loc[labels, cols["type"]] = [k for _, k in new[side]]
            data.loc[labels, cols["sens"]] = pd.NA
            arcs |= set(pos.tolist())
        # bikes ride the lane both ways
        dir_col = self.schema.dir_velo
        labels = data.index[sorted(arcs)]
        two_way = int(data.loc[labels, dir_col].notna().sum())
        data.loc[labels, dir_col] = pd.NA
        return {
            "lanes": sum(len(v) for v in new.values()),
            "lanes_kept": kept,
            "two_way": two_way,
        }

    def lost_nodes(self, accepted: list, drop: np.ndarray, connectors: np.ndarray):
        """Nodes of the dropped bike paths still met by a kept arc, that are not
        on a road nor joined to one by a kept connector, with the road arcs of
        their path"""
        if not len(drop):
            return {}
        keep = np.setdiff1d(np.arange(len(self.src)), drop)
        kept_nodes = set(self.src[keep].tolist()) | set(self.tgt[keep].tolist())
        road = set(self.road_nodes.tolist())
        kept_conn = np.setdiff1d(connectors, drop)
        joined = set(self.src[kept_conn].tolist()) | set(self.tgt[kept_conn].tolist())
        lost = {}
        for bike, road_arcs in accepted:
            for n in set(self.src[bike].tolist()) | set(self.tgt[bike].tolist()):
                if n in kept_nodes and n not in road and n not in joined:
                    lost.setdefault(n, set()).update(road_arcs.tolist())
        return lost

    def reconnect(
        self,
        data: gpd.GeoDataFrame,
        lost: dict,
        accepted: list,
        drop: np.ndarray,
        snap: float,
    ) -> tuple[gpd.GeoDataFrame, dict]:
        """Extend the kept arcs of the lost nodes to the nearest road of their
        path: to its end if closer than snap, else to a new node splitting it"""
        counts = {"reconnected": len(lost), "split": 0, "arcs_added": 0}
        if not lost:
            return data, counts
        sc = self.schema
        # connection point of each lost node: (road arc, position) or a node
        to_node, splits = {}, {}
        for n, road_arcs in lost.items():
            point = shapely.force_2d(self.node_point.loc[n])
            arcs = np.array(sorted(road_arcs))
            arc = int(arcs[shapely.distance(point, self.geo[arcs]).argmin()])
            rg = self.geo[arc]
            pos = float(shapely.line_locate_point(rg, point))
            if pos <= snap:
                to_node[n] = int(self.src[arc])
            elif rg.length - pos <= snap:
                to_node[n] = int(self.tgt[arc])
            else:
                splits.setdefault(arc, []).append((pos, n))

        # split roads: one row for each part, new node ids after the largest one
        next_id = int(max(self.src.max(), self.tgt.max())) + 1
        new_rows, new_point = [], {}
        start_cols = [c["debut"] for c in sc.adresse.values()]
        end_cols = [c["fin"] for c in sc.adresse.values()]
        for arc, cuts in splits.items():
            cuts = sorted(cuts)
            line = self.geom[arc]
            bounds = [0.0] + [p for p, _ in cuts] + [self.geo[arc].length]
            nodes = [int(self.src[arc])]
            for pos, n in cuts:
                to_node[n] = next_id
                new_point[next_id] = shapely.line_interpolate_point(line, pos)
                nodes.append(next_id)
                next_id += 1
            nodes.append(int(self.tgt[arc]))
            row = data.iloc[[arc]]
            parts = []
            for k in range(len(bounds) - 1):
                part = row.copy()
                part[sc.source] = nodes[k]
                part[sc.target] = nodes[k + 1]
                part = part.set_geometry(
                    [substring(line, bounds[k], bounds[k + 1])], crs=data.crs
                )
                if k > 0:
                    part[start_cols] = pd.NA
                if k < len(bounds) - 2:
                    part[end_cols] = pd.NA
                parts.append(part)
            new_rows.append(pd.concat(parts))
            counts["split"] += 1
            counts["arcs_added"] += len(bounds) - 2

        # extend the kept arcs of each lost node to its connection point
        keep = np.setdiff1d(np.arange(len(self.src)), drop)
        geoms = data.geometry.to_numpy().copy()
        src = data[sc.source].to_numpy(dtype="int64").copy()
        tgt = data[sc.target].to_numpy(dtype="int64").copy()
        for i in keep:
            for arr, first in ((src, True), (tgt, False)):
                n = int(arr[i])
                if n not in to_node:
                    continue
                node = to_node[n]
                point = new_point.get(node)
                if point is None:
                    point = self.node_point.loc[node]
                coords = shapely.get_coordinates(geoms[i], include_z=True)
                p = shapely.get_coordinates(point, include_z=True)
                if p.shape[1] < coords.shape[1]:
                    p = np.c_[p, coords[:1, 2:]]
                coords = np.vstack([p, coords] if first else [coords, p])
                geoms[i] = shapely.linestrings(coords)
                arr[i] = node
        data = data.set_geometry(gpd.GeoSeries(geoms, index=data.index, crs=data.crs))
        data[sc.source] = pd.array(src, dtype=data[sc.source].dtype)
        data[sc.target] = pd.array(tgt, dtype=data[sc.target].dtype)

        if new_rows:
            split_labels = data.index[list(splits)]
            start = int(data.index.max()) + 1
            added = pd.concat(new_rows)
            added.index = pd.RangeIndex(start, start + len(added))
            data = pd.concat([data.drop(index=split_labels), added])
        return data, counts
