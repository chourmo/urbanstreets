"""The two carriageways of a dual carriageway road share one geometry.

BD TOPO draws each carriageway of a road with a central reservation as its own
one way line. Both are moved to the middle line between them, as two one way
arcs of opposite directions on the same geometry: the network keeps the same
turns as before (a car changes direction only at a junction that links both
carriageways), and a road gets one geometry, with the offset of each
carriageway kept in the ``double_chaussee`` column.

Carriageways are one way roads open to cars with ``chaussee_separee`` and a
name (or, without name, a link to a named road), outside rings, slip roads
and motorways. They are joined into chains
through the nodes where one carriageway arc enters and one leaves, with the
same road and no sharp turn. Two chains of the same road and opposite
directions are paired where they stay within ``max_distance`` of each other,
measured every ``step`` metres. The paired runs are cut out of their chains,
at an existing node when one is close, and replaced by the middle line
(``geometryhelpers.median_line``), cut at the nodes of each side. The nodes of
the side roads move to the middle line; the two nodes of a junction joined by a
short two way arc become one, the arc between them is dropped. Ring nodes are
never moved: a carriageway that reaches a roundabout stops one node before it,
its last arcs are left to the merging of roundabout branches.
"""

import logging
from dataclasses import dataclass

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets import inspection
from urbanstreets.network import Arcs, arcs_around, replace_part, split_arcs
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.thresholds import (
    CUT_SNAP,
    LENGTH_RATIO,
    MIN_LENGTH,
    NODE_SNAP,
    PARALLEL_DISTANCE,
)
from urbanstreets.utils import is_false, ranks

DUAL_COLUMN = "double_chaussee"
DUAL_TYPE = pa.struct(
    [
        ("id", pa.int64()),
        ("debut", pa.float64()),
        ("fin", pa.float64()),
        ("cote", pa.string()),
        ("decalage", pa.float64()),
    ]
)


@dataclass
class DualCarriagewayOptions:
    """Thresholds of the merging of dual carriageways.

    Parameters
    ----------
    max_distance : float, default 40.0
        Maximum distance, in metres, between the two carriageways.
    step : float, default 10.0
        Distance, in metres, between the points where the distance between the
        carriageways is measured.
    min_length : float, default 20.0
        Minimum length, in metres, of a paired run of both carriageways.
    max_ratio : float, default 1.25
        Maximum ratio between the lengths of the two paired sections.
    turn : float, default 60.0
        Chains of carriageways are broken at a turn sharper than this angle, in
        degrees (the U-turns that join both carriageways at their ends).
    cut_snap : float, default 10.0
        The end of a paired run closer than this distance, in metres, to a node
        of its chain stops at this node, else the arc is cut there.
    link_length : float, default 40.0
        The two nodes of a junction are merged when a two way arc open to cars
        of at most this length, in metres, joins both carriageways.
    snap : float, default 3.0
        Nodes of the same side closer than this distance, in metres, along the
        middle line are merged.
    eyes : bool, default True
        Also merge the eyes: two one way branches of opposite directions from a
        node to the same node, or to two nodes joined by an arc of at most
        ``eye_link`` metres, without chaussee_separee nor a common name needed
        (a road split around an island), in a second pass.
    eye_length : float, default 300.0
        Maximum length, in metres, of a branch of an eye.
    eye_link : float, default 15.0
        Maximum length, in metres, of the arc that joins the far ends of the two
        branches of an eye.
    eye_two_way : float, default 40.0
        An eye whose middle line is at most this long, in metres, and with the same
        access on both branches, becomes one two way arc, without the
        double_chaussee column; 0 keeps two one way arcs for every eye.
    rings : bool, default True
        Also merge, in a third pass, the two one way roads of opposite
        directions between the same two roundabouts; their ring nodes do not
        move.
    """

    max_distance: float = PARALLEL_DISTANCE
    step: float = 10.0
    min_length: float = MIN_LENGTH
    max_ratio: float = LENGTH_RATIO
    turn: float = 60.0
    cut_snap: float = CUT_SNAP
    link_length: float = 40.0
    snap: float = NODE_SNAP
    eyes: bool = True
    eye_length: float = 300.0
    eye_link: float = 15.0
    eye_two_way: float = 40.0
    rings: bool = True


def empty_dual_column(n: int, index=None) -> pd.Series:
    """A double_chaussee column of n missing values"""
    values = pd.arrays.ArrowExtensionArray(pa.nulls(n, type=DUAL_TYPE))
    return pd.Series(values, index=index)


def merge_dual_carriageways(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    options: DualCarriagewayOptions | None = None,
    inspect: bool = False,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Move the two carriageways of dual carriageway roads to their middle line.

    Each paired section of the two carriageways becomes two one way arcs of
    opposite directions on the middle line between them (with Z), each one cut
    at the nodes of its own side and at the junctions that link both sides. An
    arc gets the attributes of the carriageway arc it replaces, with its sides
    swapped when it ran against the middle line, and a ``double_chaussee``
    struct: ``id`` of the section (the same for both directions), ``debut`` and
    ``fin`` positions along the middle line in metres, ``cote`` (``droite`` for
    the carriageway that runs along the middle line, ``gauche`` for the other)
    and ``decalage``, the median distance of the carriageway to the middle line.
    The side roads are extended to the middle line; the short two way arcs
    between both carriageways and the U-turns that become loops are dropped.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        Arcs of the filter, with the columns of the schema after renaming.
    schema : BDTopoRouteSchema
        Column names.
    options : DualCarriagewayOptions, optional
        Thresholds, the defaults if None.
    inspect : bool, default False
        Add to the counts the table of the pairs of sections of each pass
        (``candidates``), see urbanstreets.inspection.

    Returns
    -------
    geopandas.GeoDataFrame
        The arcs, on a new RangeIndex, with the ``double_chaussee`` column.
    dict
        Counts of the step: chains, pairs found and merged, arcs dropped and
        added, side roads extended, loops dropped, junctions merged.
    """
    options = options or DualCarriagewayOptions()
    df = df.reset_index(drop=True)
    if DUAL_COLUMN not in df:
        df[DUAL_COLUMN] = empty_dual_column(len(df))
    counts = {
        "chains": 0,
        "pairs": 0,
        "merged": 0,
        "refused_ratio": 0,
        "refused_overlap": 0,
        "refused_short": 0,
        "ends_moved": 0,
        "arcs_split": 0,
        "split_added": 0,
        "arcs_dropped": 0,
        "arcs_added": 0,
        "extended": 0,
        "loops": 0,
        "junctions": 0,
    }
    records = [] if inspect else None
    # the passes only look at the one way roads, what is between them, and the rings
    core = _one_way(df, schema)
    network, part = df, arcs_around(df, schema, core, options.max_distance)
    part |= _rings(df, schema)
    df = network.loc[part]
    df = _merge_pass(df, schema, options, "dual", counts, records)
    if options.eyes:
        eyes = {k: 0 for k in counts} | {"eye_candidates": 0, "eye_refused": 0}
        df = _merge_pass(df, schema, options, "eyes", eyes, records)
        counts.update({f"eyes_{k}": v for k, v in eyes.items()})
    if options.rings:
        rings = {k: 0 for k in counts if not k.startswith("eyes_")}
        df = _merge_pass(df, schema, options, "rings", rings, records)
        counts.update({f"rings_{k}": v for k, v in rings.items()})
    if inspect:
        counts["candidates"] = (
            pd.concat(records, ignore_index=True) if records else None
        )
    return replace_part(network, part, df).reset_index(drop=True), counts


def _rings(df: gpd.GeoDataFrame, schema: BDTopoRouteSchema) -> np.ndarray:
    """Mask of the arcs of the roundabouts"""
    ring = df[schema.nature_detaillee].eq("Rond-point")
    return ring.fillna(False).to_numpy(bool)


def _one_way(df: gpd.GeoDataFrame, schema: BDTopoRouteSchema) -> np.ndarray:
    """Mask of the arcs that can be a carriageway: one way for cars, not on a
    roundabout, a slip road or a motorway"""
    one = df[schema.dir_vl].notna().to_numpy() & ~is_false(df[schema.acces_vl])
    slip = df[schema.nature_detaillee].eq("Bretelle").fillna(False).to_numpy(bool)
    motorway = df["type_autoroutier"].fillna(False).to_numpy(bool)
    return one & ~_rings(df, schema) & ~slip & ~motorway


def _new_labels(rows: gpd.GeoDataFrame, df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The rows on new labels, after those of df"""
    start = int(df.index.max()) + 1
    return rows.set_axis(pd.RangeIndex(start, start + len(rows)))


def _merge_pass(
    df, schema, options, kind: str, counts: dict, records: list | None = None
) -> gpd.GeoDataFrame:
    """One pass: dual carriageways (chaussee_separee, same name, runs within
    max_distance), eyes (branches between the same nodes) or rings (one way roads
    between two roundabouts); the inspection table of the pass appended to
    records when given"""
    net = _CarriagewayMerge(df, schema, options)
    net.kind = kind
    net.records = records
    if not net.chains(kind):
        return df
    counts["chains"] = int(net.chain_c.max()) + 1
    if kind == "dual":
        runs = net.pair_runs()
    elif kind == "eyes":
        runs = net.eye_pairs(counts)
    else:
        runs = net.ring_pairs()
    counts["pairs"] = len(runs)
    if not len(runs):
        return df
    net.section_ends(runs, counts, fixed_rings=kind == "rings")
    if not len(net.pi):
        return df
    return net.rebuild(counts)


class _CarriagewayMerge(Arcs):
    """Merge of the dual carriageways: joins them into chains, pairs the chains and
    moves the pairs to their middle line. Cutting arcs replaces the arrays"""

    def __init__(self, df, schema: BDTopoRouteSchema, options):
        self.df = df
        self.schema = schema
        self.options = options
        # ids of the sections after those of an earlier pass
        ids = df[DUAL_COLUMN].struct.field("id")
        self.id_offset = 0 if ids.isna().all() else int(ids.max()) + 1
        self._arrays()

    def _arrays(self):
        sc, df = self.schema, self.df
        super().__init__(df, sc)
        self.fwd = df[sc.dir_vl].to_numpy(dtype=bool, na_value=True)
        self.car = ~is_false(df[sc.acces_vl])
        self.ring = _rings(df, sc)
        self.ring_nodes = np.unique(np.r_[self.src[self.ring], self.tgt[self.ring]])

    # ----------------------------------------------------------------------------
    # chains and pairs

    def chains(self, kind: str = "dual") -> bool:
        """Chains of one way arcs in travel order: arcs_c, chain_c. For dual
        carriageways, named arcs with chaussee_separee, through the nodes with
        one of them in and one out of the same name; for eyes, the arcs not
        merged yet, through the nodes of degree 2 on the roads open to cars"""
        sc, df, opt = self.schema, self.df, self.options
        name = df[sc.nom_rue]
        road = _road_links(df)
        base = _one_way(df, sc)
        if kind == "dual":
            sep = df["chaussee_separee"].fillna(False).to_numpy(bool)
            known = name.notna().to_numpy() | ~np.isnan(road)
            cand = np.flatnonzero(base & sep & known)
        else:
            cand = np.flatnonzero(base & df[DUAL_COLUMN].isna().to_numpy())
        if not len(cand):
            return False
        fwd = self.fwd[cand]
        u = np.where(fwd, self.src[cand], self.tgt[cand])
        v = np.where(fwd, self.tgt[cand], self.src[cand])
        names = name.to_numpy(dtype=object, na_value=None)[cand]
        roads = road[cand]
        nodes, inv = np.unique(np.r_[u, v], return_inverse=True)
        iu, iv = inv[: len(cand)], inv[len(cand) :]
        indeg = np.bincount(iv, minlength=len(nodes))
        outdeg = np.bincount(iu, minlength=len(nodes))
        out_arc = np.full(len(nodes), -1)
        out_arc[iu] = np.arange(len(cand))
        through = (indeg[iv] == 1) & (outdeg[iv] == 1)
        if kind == "dual":
            nxt = np.where(through, out_arc[iv], -1)
            m = nxt >= 0
            same = _same_road(names[nxt[m]], roads[nxt[m]], names[m], roads[m])
            nxt[m] = np.where(same, nxt[m], -1)
        else:
            ca = np.flatnonzero(self.car)
            car_degree = pd.Series(np.r_[self.src[ca], self.tgt[ca]]).value_counts()
            through &= car_degree.reindex(v).to_numpy() == 2
            nxt = np.where(through, out_arc[iv], -1)
        nxt[nxt == np.arange(len(cand))] = -1
        # break at sharp turns: last segment of an arc, first one of the next
        geoms = self.geo[cand]
        c0 = shapely.get_coordinates(shapely.get_point(geoms, 0))
        c1 = shapely.get_coordinates(shapely.get_point(geoms, 1))
        c2 = shapely.get_coordinates(shapely.get_point(geoms, -2))
        c3 = shapely.get_coordinates(shapely.get_point(geoms, -1))
        f = fwd[:, None]
        start = np.where(f, c1 - c0, c2 - c3)
        end = np.where(f, c3 - c2, c0 - c1)
        b_start = np.arctan2(start[:, 0], start[:, 1])
        b_end = np.arctan2(end[:, 0], end[:, 1])
        m = nxt >= 0
        turn = np.zeros(len(cand))
        turn[m] = np.abs((b_start[nxt[m]] - b_end[m] + np.pi) % (2 * np.pi) - np.pi)
        nxt[m & (np.degrees(turn) > opt.turn)] = -1
        # chains along the directions of traffic, stopped where nxt is -1 (other
        # name, sharp turn...); closed loops of carriageways are left out
        arcs = pd.DataFrame({"u": u, "v": v})
        res = pg.directed_chains(arcs, "u", "v", breaks=nxt < 0)
        chain, rank = res["id"].to_numpy(), res["pos"].to_numpy()
        # chains numbered in the order of their first arc
        head = pd.Series(np.flatnonzero(rank == 0), index=chain[rank == 0])
        chain = head.rank(method="first").astype(int).reindex(chain).to_numpy() - 1
        has_prev = np.zeros(len(cand), dtype=bool)
        has_prev[nxt[nxt >= 0]] = True
        loop = pd.Series(has_prev[rank == 0], index=chain[rank == 0])
        ok = ~loop.reindex(chain).to_numpy()
        order = np.lexsort((rank[ok], chain[ok]))
        self.arcs_c = cand[ok][order]
        _, self.chain_c = np.unique(chain[ok][order], return_inverse=True)
        named = pd.Series(names[ok][order])
        self.names = named.groupby(self.chain_c).first().to_numpy()
        linked = pd.Series(roads[ok][order])
        self.roads = linked.groupby(self.chain_c).first().to_numpy(dtype=float)
        # the name of a chain: None when its arcs have no or several names
        self.all_named = named.notna().groupby(self.chain_c).all().to_numpy()
        self.n_names = named.groupby(self.chain_c).nunique().to_numpy()
        self.lines = gh.join_lines(
            gpd.GeoSeries(self.geo[self.arcs_c]),
            self.chain_c,
            reverse=~self.fwd[self.arcs_c],
        ).to_numpy()
        return True

    def pair_runs(self) -> pd.DataFrame:
        """Runs where two chains of the same name and opposite directions stay
        within max_distance: chains i and j, positions a0, a1 on i, b0, b1 on j"""
        opt, lines = self.options, self.lines
        clen = shapely.length(lines)
        i, j = shapely.STRtree(lines).query(
            lines, predicate="dwithin", distance=opt.max_distance
        )
        k = (i < j) & _same_road(
            self.names[i], self.roads[i], self.names[j], self.roads[j]
        )
        i, j = i[k], j[k]
        starts = shapely.line_locate_point(lines[i], shapely.get_point(lines[j], 0))
        ends = shapely.line_locate_point(lines[i], shapely.get_point(lines[j], -1))
        i, j = i[starts > ends], j[starts > ends]
        # points every step along chain i, their distance to chain j
        profile = gh.distance_profile(
            gpd.GeoSeries(lines[i]), gpd.GeoSeries(lines[j]), opt.step
        )
        pair = profile["row"].to_numpy()
        s = profile["position"].to_numpy()
        dist = profile["distance"].to_numpy()
        pb = profile["position_b"].to_numpy()
        # in front of chain j, not past its ends
        keep = (pb > 0.5) & (pb < clen[j][pair] - 0.5) & (dist <= opt.max_distance)
        start = keep & ~np.r_[False, keep[:-1] & (pair[1:] == pair[:-1])]
        run = np.cumsum(start)[keep]
        r = (
            pd.DataFrame({"run": run, "pair": pair[keep], "s": s[keep], "pb": pb[keep]})
            .groupby("run")
            .agg(
                pair=("pair", "first"),
                a0=("s", "min"),
                a1=("s", "max"),
                b0=("pb", "min"),
                b1=("pb", "max"),
            )
        )
        r = r.loc[(r["a1"] - r["a0"] >= opt.min_length)]
        r = r.loc[(r["b1"] - r["b0"] >= opt.min_length)]
        r["i"], r["j"] = i[r["pair"].to_numpy()], j[r["pair"].to_numpy()]
        return r.reset_index(drop=True)

    def eye_pairs(self, counts: dict) -> pd.DataFrame:
        """Eyes: two chains of opposite directions, the start of one at the end
        of the other (V), their other ends at the same node or joined by a short
        arc, within eye_length, max_distance of each other both ways, lengths
        within max_ratio, no two different names, and no node inside"""
        opt, lines = self.options, self.lines
        clen = shapely.length(lines)
        arcs, chain = self.arcs_c, self.chain_c
        fwd = self.fwd[arcs]
        u = np.where(fwd, self.src[arcs], self.tgt[arcs])
        v = np.where(fwd, self.tgt[arcs], self.src[arcs])
        first = np.r_[True, chain[1:] != chain[:-1]]
        last = np.r_[chain[1:] != chain[:-1], True]
        start, end = u[first], v[last]
        short = clen <= opt.eye_length
        # joined far ends: the same node or a short arc open to cars
        joins = np.flatnonzero(self.car & (self.length <= opt.eye_link))
        link = pd.MultiIndex.from_arrays(
            [
                np.r_[self.src[joins], self.tgt[joins]],
                np.r_[self.tgt[joins], self.src[joins]],
            ]
        )
        cid = np.arange(len(lines))
        x = pd.DataFrame({"x": cid, "xs": start, "xe": end})
        y = pd.DataFrame({"y": cid, "ys": start, "ye": end})
        # X from V to q, Y from q' to V
        m = x.merge(y, left_on="xs", right_on="ye")
        m = m.loc[(m["x"] != m["y"]) & short[m["x"]] & short[m["y"]]]
        q, q2 = m["xe"].to_numpy(), m["ys"].to_numpy()
        joined = (q == q2) | pd.MultiIndex.from_arrays([q, q2]).isin(link)
        m = m.loc[joined & (m["xs"].to_numpy() != q)]
        i, j = m["x"].to_numpy(), m["y"].to_numpy()
        # each pair once
        key = np.sort(np.c_[i, j], axis=1)
        _, first_pair = np.unique(key, axis=0, return_index=True)
        i, j = i[first_pair], j[first_pair]
        counts["eye_candidates"] = len(i)
        if not len(i):
            return pd.DataFrame(columns=["i", "j", "a0", "a1", "b0", "b1"])
        # lengths, an elongated shape (not a loop back to V), names
        ratio = clen[i] / np.maximum(clen[j], 1e-9)
        ok = (ratio <= opt.max_ratio) & (ratio >= 1 / opt.max_ratio)
        span = shapely.distance(
            shapely.get_point(lines[i], 0), shapely.get_point(lines[i], -1)
        )
        ok &= span >= 0.5 * (clen[i] + clen[j]) / 2
        # the nodes of the arcs merged by an earlier pass do not move
        merged = self.df[DUAL_COLUMN].notna().to_numpy()
        fixed = np.unique(np.r_[self.src[merged], self.tgt[merged]])
        ends = np.c_[start[i], end[i], start[j], end[j]]
        ok &= ~np.isin(ends, fixed).any(axis=1)
        named = self.all_named[i] & self.all_named[j]
        ok &= ~(named & (self.names[i] != self.names[j]))
        # distance of each branch to the other, both ways, every step
        for a, b in ((i, j), (j, i)):
            n = np.floor(clen[a] / opt.step).astype(int) + 1
            pair = np.repeat(np.arange(len(a)), n)
            frac = ranks(n) / np.repeat(np.maximum(n - 1, 1), n)
            pts = shapely.line_interpolate_point(lines[a][pair], frac, normalized=True)
            far = shapely.distance(pts, lines[b][pair]) > opt.max_distance
            ok &= ~np.bincount(pair, weights=far, minlength=len(a)).astype(bool)
        # no node of the network inside the face between the branches
        face = _faces(lines[i], lines[j])
        nodes = np.unique(np.r_[self.src, self.tgt])
        points = self.node_points(nodes)
        tree = shapely.STRtree(points)
        f, _ = tree.query(face, predicate="contains_properly")
        ok[np.unique(f)] = False
        counts["eye_refused"] = int((~ok).sum())
        i, j = i[ok], j[ok]
        return pd.DataFrame(
            {"i": i, "j": j, "a0": 0.0, "a1": clen[i], "b0": 0.0, "b1": clen[j]}
        )

    def ring_pairs(self) -> pd.DataFrame:
        """One way chains of opposite directions between the same two rings
        (from a node of one to a node of the other), within max_distance of each
        other (Hausdorff), lengths within max_ratio, no two different names; a
        chain in several pairs is left out"""
        opt, lines = self.options, self.lines
        clen = shapely.length(lines)
        ra = np.flatnonzero(self.ring)
        empty = pd.DataFrame(columns=["i", "j", "a0", "a1", "b0", "b1"])
        if not len(ra):
            return empty
        ring_of = pg.PandasGraph(
            pd.Series(self.src[ra]), pd.Series(self.tgt[ra]), directed=False
        ).components()
        arcs, chain = self.arcs_c, self.chain_c
        fwd = self.fwd[arcs]
        u = np.where(fwd, self.src[arcs], self.tgt[arcs])
        v = np.where(fwd, self.tgt[arcs], self.src[arcs])
        first = np.r_[True, chain[1:] != chain[:-1]]
        last = np.r_[chain[1:] != chain[:-1], True]
        r1 = ring_of.reindex(u[first]).to_numpy()
        r2 = ring_of.reindex(v[last]).to_numpy()
        ok = ~np.isnan(r1) & ~np.isnan(r2) & (r1 != r2)
        c = pd.DataFrame({"chain": np.arange(len(lines)), "r1": r1, "r2": r2})[ok]
        # X from ring a to ring b, Y from ring b to ring a
        m = c.merge(
            c, left_on=["r1", "r2"], right_on=["r2", "r1"], suffixes=("_x", "_y")
        )
        m = m.loc[m["chain_x"] < m["chain_y"]]
        i, j = m["chain_x"].to_numpy(), m["chain_y"].to_numpy()
        if not len(i):
            return empty
        ratio = clen[i] / np.maximum(clen[j], 1e-9)
        ok = (ratio <= opt.max_ratio) & (ratio >= 1 / opt.max_ratio)
        named = self.all_named[i] & self.all_named[j]
        ok &= ~(named & (self.names[i] != self.names[j]))
        gap = shapely.hausdorff_distance(lines[i], lines[j])
        ok &= gap <= opt.max_distance
        i, j = i[ok], j[ok]
        # a chain in several pairs is ambiguous: none of its pairs is kept
        count = np.bincount(np.r_[i, j], minlength=len(lines))
        single = (count[i] == 1) & (count[j] == 1)
        pairs = pd.DataFrame({"i": i[single], "j": j[single]})
        i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
        return pd.DataFrame(
            {"i": i, "j": j, "a0": 0.0, "a1": clen[i], "b0": 0.0, "b1": clen[j]}
        )

    def chain_nodes(self) -> pd.DataFrame:
        """Nodes of the chains in travel order, with their position"""
        arcs, chain = self.arcs_c, self.chain_c
        fwd = self.fwd[arcs]
        u = np.where(fwd, self.src[arcs], self.tgt[arcs])
        v = np.where(fwd, self.tgt[arcs], self.src[arcs])
        first = np.r_[True, chain[1:] != chain[:-1]]
        self.cum_end = pd.Series(self.length[arcs]).groupby(chain).cumsum().to_numpy()
        return pd.DataFrame(
            {
                "chain": np.r_[chain[first], chain],
                "node": np.r_[u[first], v],
                "pos": np.r_[np.zeros(first.sum()), self.cum_end],
            }
        )

    # ----------------------------------------------------------------------------
    # ends of the paired sections

    def section_ends(
        self, runs: pd.DataFrame, counts: dict, fixed_rings: bool = False
    ) -> None:
        """Ends of the sections: an existing node within cut_snap, else a cut of
        the arc; pairs filtered by length ratio and one pair per chain section;
        the arcs cut and the chains updated"""
        opt = self.options
        n = len(runs)
        chain = np.r_[runs["i"], runs["i"], runs["j"], runs["j"]].astype(int)
        pos = np.r_[runs["a0"], runs["a1"], runs["b0"], runs["b1"]].astype(float)
        is_start = np.repeat(np.array([True, False, True, False]), n)
        cn = self.chain_nodes()
        if not fixed_rings:
            cn = cn.loc[~np.isin(cn["node"], self.ring_nodes)]
        near = _nearest(cn, chain, pos, "nearest")
        use_node = np.abs(near - pos) <= opt.cut_snap
        pos = np.where(use_node, near, pos)

        # pairs: length ratio, one pair per chain section
        la, lb = pos[n : 2 * n] - pos[:n], pos[3 * n :] - pos[2 * n : 3 * n]
        ratio = la / np.maximum(lb, 1e-9)
        ok = (la >= opt.min_length / 2) & (lb >= opt.min_length / 2)
        bad_ratio = ok & ((ratio > opt.max_ratio) | (ratio < 1 / opt.max_ratio))
        counts["refused_ratio"] = int(bad_ratio.sum())
        reason = np.where(ok, None, "short").astype(object)
        reason[bad_ratio] = "ratio"
        ok &= ~bad_ratio
        iv = pd.DataFrame(
            {
                "pair": np.r_[np.arange(n), np.arange(n)],
                "chain": chain[:n].tolist() + chain[2 * n : 3 * n].tolist(),
                "s0": np.r_[pos[:n], pos[2 * n : 3 * n]],
                "s1": np.r_[pos[n : 2 * n], pos[3 * n :]],
            }
        )
        iv = iv.loc[ok[iv["pair"].to_numpy()]].sort_values(["chain", "s0"])
        prev_end = iv.groupby("chain")["s1"].cummax().groupby(iv["chain"]).shift()
        overlap = np.unique(iv.loc[prev_end > iv["s0"] + 1, "pair"])
        counts["refused_overlap"] = len(overlap)
        ok[overlap] = False
        reason[overlap] = "overlap"

        # cuts inside arcs, for the kept pairs; too close to an arc end (a ring
        # node, never a section end): the section stops at the node before
        want = ~use_node & np.tile(ok, 4)
        k = np.flatnonzero(want)
        arcs = pd.DataFrame(
            {
                "chain": self.chain_c,
                "arc": self.arcs_c,
                "s": self.cum_end - self.length[self.arcs_c],
                "e": self.cum_end,
            }
        )
        hit = _arc_at(arcs, chain[k], pos[k])
        inside = (pos[k] > hit["s"] + 0.5) & (pos[k] < hit["e"] - 0.5)
        moved = k[~inside]
        counts["ends_moved"] = len(moved)
        for direction, sel in (
            ("forward", is_start[moved]),
            ("backward", ~is_start[moved]),
        ):
            kk = moved[sel]
            if len(kk):
                nn = _nearest(cn, chain[kk], pos[kk], direction)
                pos[kk] = np.where(np.isnan(nn), pos[kk], nn)
        k, hit = k[inside], hit.loc[inside]
        arc = hit["arc"].to_numpy().astype(int)
        along = pos[k] - hit["s"].to_numpy()
        gpos = np.where(self.fwd[arc], along, self.length[arc] - along)
        before = len(self.df)
        self._split(arc, gpos)
        counts["split_added"] = len(self.df) - before
        counts["arcs_split"] = len(np.unique(arc))

        sa0, sa1 = pos[:n], pos[n : 2 * n]
        sb0, sb1 = pos[2 * n : 3 * n], pos[3 * n :]
        short = ok & (
            (sa1 - sa0 < opt.min_length / 2) | (sb1 - sb0 < opt.min_length / 2)
        )
        counts["refused_short"] = int(short.sum())
        ok &= ~short
        reason[short] = "short"
        if getattr(self, "records", None) is not None:
            self.records.append(self.candidates(runs, (sa0, sa1, sb0, sb1), reason))
        self.pi, self.pj = runs["i"].to_numpy()[ok], runs["j"].to_numpy()[ok]
        self.sa0, self.sa1, self.sb0, self.sb1 = sa0[ok], sa1[ok], sb0[ok], sb1[ok]

    def candidates(self, runs: pd.DataFrame, ends, reason) -> gpd.GeoDataFrame:
        """Inspection table of the pairs of sections: both sections, the
        reason of the refusal, the cleabs of the arcs of the sections"""
        sa0, sa1, sb0, sb1 = ends
        n = len(runs)
        lines, starts, stops, pair = [], [], [], []
        for chains, s0, s1 in ((runs["i"], sa0, sa1), (runs["j"], sb0, sb1)):
            lines.append(self.lines[chains.to_numpy().astype(int)])
            starts.append(np.minimum(s0, s1))
            stops.append(np.maximum(s0, s1))
            pair.append(np.arange(n))
        sides = pd.DataFrame(
            {
                "pair": np.concatenate(pair),
                "chain": np.r_[runs["i"], runs["j"]].astype(int),
                "s0": np.concatenate(starts),
                "s1": np.concatenate(stops),
            }
        )
        sections = gh.line_substrings(
            gpd.GeoSeries(np.concatenate(lines), crs=self.df.crs),
            sides["s0"].to_numpy(),
            sides["s1"].to_numpy(),
            normalized=False,
        ).to_numpy()
        # both sections of a pair, in the order of the pairs
        order = np.argsort(sides["pair"].to_numpy(), kind="stable")
        geometry = shapely.multilinestrings(
            sections[order], indices=sides["pair"].to_numpy()[order]
        )
        # arcs of the chains within the sections
        end = pd.Series(self.length[self.arcs_c]).groupby(self.chain_c).cumsum()
        arcs = pd.DataFrame(
            {
                "chain": self.chain_c,
                "cleabs": self.df["cleabs"].to_numpy()[self.arcs_c],
                "s": end.to_numpy() - self.length[self.arcs_c],
                "e": end.to_numpy(),
            }
        )
        within = sides.merge(arcs, on="chain")
        within = within.loc[
            (within["e"] > within["s0"] + 1e-6) & (within["s"] < within["s1"] - 1e-6)
        ]
        cleabs = within.groupby("pair")["cleabs"].agg(list).reindex(range(n))
        length = np.maximum(sa1 - sa0, sb1 - sb0)
        return inspection.candidates(
            geometry,
            reason,
            [c if isinstance(c, list) else [] for c in cleabs.tolist()],
            length=length,
            passe=self.kind,
            crs=self.df.crs,
        )

    def _split(self, arc: np.ndarray, gpos: np.ndarray) -> None:
        """Cut arcs at positions along their geometry, new nodes; the network
        arrays and the chains (positions unchanged) updated"""
        if not len(arc):
            return
        sc, df = self.schema, self.df
        order = np.lexsort((gpos, arc))
        arc, gpos = arc[order], gpos[order]
        new = np.r_[True, (arc[1:] != arc[:-1]) | (np.diff(gpos) > 0.5)]
        arc, gpos = arc[new], gpos[new]
        node = self.next_id + np.arange(len(arc))
        parts, table = split_arcs(df, sc, self, arc, gpos, node)
        part_arc, rank = table["row"].to_numpy(), table["pos"].to_numpy()
        split, n_parts = np.unique(part_arc, return_counts=True)

        keep = np.setdiff1d(np.arange(len(df)), split)
        self.df = pd.concat([df.iloc[keep], _new_labels(parts, df)])
        new_pos = pd.Series(np.arange(len(keep)), index=keep)
        part_pos = len(keep) + np.arange(len(parts))
        # chains: a split arc replaced by its parts, in travel order
        in_chain = pd.Series(np.arange(len(self.arcs_c)), index=self.arcs_c)
        cut = np.isin(self.arcs_c, split)
        travel_rank = np.where(
            self.fwd[part_arc],
            rank,
            n_parts[np.searchsorted(split, part_arc)] - 1 - rank,
        )
        part_in_chain = in_chain.reindex(part_arc).to_numpy()
        ranks = np.r_[
            np.flatnonzero(~cut), part_in_chain + travel_rank / (n_parts.max() + 1)
        ]
        arcs = np.r_[new_pos.reindex(self.arcs_c[~cut]).to_numpy(), part_pos]
        chains = np.r_[self.chain_c[~cut], self.chain_c[part_in_chain]]
        o = np.lexsort((ranks, chains))
        self.arcs_c, self.chain_c = arcs[o].astype(int), chains[o].astype(int)
        self._arrays()

    # ----------------------------------------------------------------------------
    # rebuild

    def rebuild(self, counts: dict) -> gpd.GeoDataFrame:
        sc, opt = self.schema, self.options
        df = self.df
        pi, pj, sa0, sa1, sb0, sb1 = (
            self.pi,
            self.pj,
            self.sa0,
            self.sa1,
            self.sb0,
            self.sb1,
        )
        n = len(pi)
        cn = self.chain_nodes()
        degree = pd.Series(np.r_[self.src, self.tgt]).value_counts()

        # middle lines, oriented as the travel of side A (chains pi)
        sec_a = gh.line_substrings(
            gpd.GeoSeries(self.lines[pi]), sa0, sa1, normalized=False
        ).to_numpy()
        sec_b = shapely.reverse(
            gh.line_substrings(
                gpd.GeoSeries(self.lines[pj]), sb0, sb1, normalized=False
            ).to_numpy()
        )
        med = gh.median_line(gpd.GeoSeries(sec_a), gpd.GeoSeries(sec_b)).to_numpy()
        med_len = shapely.length(med)

        # arcs of the sections, dropped
        arcs = pd.DataFrame(
            {
                "chain": self.chain_c,
                "arc": self.arcs_c,
                "s": self.cum_end - self.length[self.arcs_c],
                "e": self.cum_end,
            }
        )
        sides = []
        for side, chains, s0, s1 in (("A", pi, sa0, sa1), ("B", pj, sb0, sb1)):
            sides.append(
                pd.DataFrame(
                    {
                        "pair": np.arange(n),
                        "chain": chains,
                        "s0": s0,
                        "s1": s1,
                        "side": side,
                    }
                )
            )
        sides = pd.concat(sides, ignore_index=True)
        sec = sides.merge(arcs, on="chain")
        sec = sec.loc[(sec["s"] >= sec["s0"] - 1e-6) & (sec["e"] <= sec["s1"] + 1e-6)]
        drop = np.unique(sec["arc"].to_numpy())

        # nodes of the sections to move to the middle line: the ends, and the
        # nodes where other arcs meet a carriageway
        nd = sides.merge(cn, on="chain")
        nd = nd.loc[(nd["pos"] >= nd["s0"] - 1e-6) & (nd["pos"] <= nd["s1"] + 1e-6)]
        end = (np.abs(nd["pos"] - nd["s0"]) < 1e-6) | (
            np.abs(nd["pos"] - nd["s1"]) < 1e-6
        )
        busy = degree.reindex(nd["node"]).to_numpy() > 2
        nd = nd.assign(end=end.to_numpy())
        nd = nd.loc[end.to_numpy() | busy].drop_duplicates(["pair", "node", "side"])
        point = self.node_points(nd["node"].to_numpy())
        nd = nd[["pair", "node", "side", "end"]].reset_index(drop=True)
        nd["mpos"] = shapely.line_locate_point(med[nd["pair"].to_numpy()], point)

        # merges: two way links of a junction, close nodes of the same side
        ids = np.unique(nd["node"].to_numpy())
        side_a = (
            nd.loc[nd["side"] == "A"].drop_duplicates("node").set_index("node")["pair"]
        )
        side_b = (
            nd.loc[nd["side"] == "B"].drop_duplicates("node").set_index("node")["pair"]
        )
        # links one way or both ways: a one way link crosses the reservation
        links = np.flatnonzero(
            self.car
            & ~self.ring
            & (self.length <= opt.link_length)
            & np.isin(self.src, ids)
            & np.isin(self.tgt, ids)
        )
        links = np.setdiff1d(links, drop)
        s_, t_ = self.src[links], self.tgt[links]
        across = (side_a.reindex(s_).to_numpy() == side_b.reindex(t_).to_numpy()) | (
            side_b.reindex(s_).to_numpy() == side_a.reindex(t_).to_numpy()
        )
        links = links[across]
        counts["junctions"] = len(links)
        by = nd.sort_values(["pair", "side", "mpos"])
        bp, bs, bm = by["pair"].to_numpy(), by["side"].to_numpy(), by["mpos"].to_numpy()
        close = np.flatnonzero(
            (bp[1:] == bp[:-1]) & (bs[1:] == bs[:-1]) & (np.diff(bm) <= opt.snap)
        )
        bn = by["node"].to_numpy()
        edges = np.r_[
            np.c_[self.src[links], self.tgt[links]],
            np.c_[bn[close], bn[close + 1]],
            self._ends_before_rings(nd, drop),
        ]
        # ring nodes never move nor merge
        edges = edges[~np.isin(edges, self.ring_nodes).any(axis=1)]
        target = pd.Series(ids, index=ids)
        if len(edges):
            groups = pg.node_groups(edges[:, 0], edges[:, 1])
            target.loc[groups.index] = groups.to_numpy()
        nd["target"] = target.reindex(nd["node"]).to_numpy()
        self._ray_positions(nd, med, drop, links)
        cut = _cut_table(nd)
        cut["point"] = shapely.line_interpolate_point(
            med[cut["pair"].to_numpy()], cut["mpos"].to_numpy()
        )
        point_of = cut.drop_duplicates("target").set_index("target")["point"]
        fixed = point_of.index[np.isin(point_of.index, self.ring_nodes)]
        if len(fixed):
            point_of.loc[fixed] = self.node_points(fixed.to_numpy())

        # offsets of the carriageways: median distance of 11 points to the line
        frac = np.tile(np.linspace(0, 1, 11), n)
        rep = np.repeat(np.arange(n), 11)
        offset = {}
        for side, sec_ in (("A", sec_a), ("B", sec_b)):
            pts = shapely.line_interpolate_point(sec_[rep], frac, normalized=True)
            dist = shapely.distance(pts, med[rep])
            offset[side] = pd.Series(dist).groupby(rep).median().to_numpy()

        new = [
            self._side_arcs(
                side, chains, s0, s1, cut, med, med_len, point_of, offset[side]
            )
            for side, chains, s0, s1 in (("A", pi, sa0, sa1), ("B", pj, sb0, sb1))
        ]
        if self.kind == "eyes":
            new = [self._two_way_eyes(*new, med_len)]
        new = pd.concat(new)

        # side roads: renamed to the target of their node, extended to its point;
        # those that become loops (junction links, U-turns) dropped, never rings
        mapped = nd.drop_duplicates("node").set_index("node")["target"]
        mapped = mapped[~np.isin(mapped.index, self.ring_nodes)]
        others = np.setdiff1d(np.arange(len(df)), drop)
        at_src = np.zeros(len(df), dtype=bool)
        at_tgt = np.zeros(len(df), dtype=bool)
        at_src[others] = np.isin(self.src[others], mapped.index)
        at_tgt[others] = np.isin(self.tgt[others], mapped.index)
        src, tgt = self.src.copy(), self.tgt.copy()
        src[at_src] = mapped.reindex(self.src[at_src]).to_numpy()
        tgt[at_tgt] = mapped.reindex(self.tgt[at_tgt]).to_numpy()
        touched = np.flatnonzero(at_src | at_tgt)
        geoms = self.geo.copy()
        loops = touched[(src[touched] == tgt[touched]) & ~self.ring[touched]]
        moved = np.setdiff1d(touched, loops)
        if len(moved):
            # the end point moves to the node point: the last segment turns, no
            # segment is added (no kink, no repeated point when it stays)
            geoms[moved] = gh.replace_ends(
                gpd.GeoSeries(self.geo[moved]),
                np.where(at_src[moved], point_of.reindex(src[moved]).to_numpy(), None),
                np.where(at_tgt[moved], point_of.reindex(tgt[moved]).to_numpy(), None),
            ).to_numpy()

        out = df.copy()
        out[sc.source] = pd.array(src, dtype=df[sc.source].dtype)
        out[sc.target] = pd.array(tgt, dtype=df[sc.target].dtype)
        out = out.set_geometry(gpd.GeoSeries(geoms, index=df.index, crs=df.crs))
        removed = np.union1d(drop, loops)
        out = pd.concat([out.drop(index=df.index[removed]), _new_labels(new, df)])
        counts.update(
            merged=n,
            arcs_dropped=len(removed),
            arcs_added=len(new),
            extended=len(touched) - len(loops),
            loops=len(loops),
        )
        return out

    def _two_way_eyes(
        self, a: gpd.GeoDataFrame, b: gpd.GeoDataFrame, med_len: np.ndarray
    ) -> gpd.GeoDataFrame:
        """One two way arc for the short eyes with the same access on both sides: the
        arc of side A, with the lanes of both sides, the sum of the lanes and widths
        and the lowest speed; the arcs of the other eyes unchanged"""
        sc, opt = self.schema, self.options
        both = [
            d.assign(_pair=d[DUAL_COLUMN].struct.field("id").to_numpy("int64"))
            for d in (a, b)
        ]
        ids = np.flatnonzero(med_len <= opt.eye_two_way) + self.id_offset
        one = [d.loc[~d["_pair"].duplicated(keep=False)] for d in both]
        ids = np.intersect1d(np.intersect1d(ids, one[0]["_pair"]), one[1]["_pair"])
        ka, kb = (d.set_index("_pair", drop=False).loc[ids] for d in one)
        # one access for both ways would close a side, or open the other
        access = [sc.acces_vl, sc.acces_transit, sc.acces_velo, sc.acces_pieton]
        access = [c for c in access if c in ka]
        same = ka[access].eq(kb[access]) | (ka[access].isna() & kb[access].isna())
        same = same.fillna(False).all(axis=1)
        ids, ka, kb = ids[same.to_numpy(bool)], ka[same], kb[same]
        if not len(ids):
            return pd.concat([a, b])
        merged = ka.set_axis(one[0].index[one[0]["_pair"].isin(ids)])
        kb = kb.set_axis(merged.index)
        ka = ka.set_axis(merged.index)
        # the lanes of each side, from the arc that has one
        lanes = [c for x in sc.side_lanes().values() for c in x.values()]
        for col in [c for c in lanes if c in merged]:
            empty = merged[col].isna()
            merged.loc[empty, col] = kb.loc[empty, col]
        for col in ("nombre_de_voies", "largeur_de_chaussee"):
            if col in merged:
                merged[col] = ka[col] + kb[col]
        if sc.vitesse_vl in merged:
            merged[sc.vitesse_vl] = ka[sc.vitesse_vl].where(
                ~(kb[sc.vitesse_vl] < ka[sc.vitesse_vl]).fillna(False),
                kb[sc.vitesse_vl],
            )
        for col in (sc.dir_vl, sc.dir_transit, sc.dir_velo, sc.dir_pieton):
            if col in merged:
                merged[col] = pd.Series(pd.NA, merged.index, dtype=ka[col].dtype)
        merged[DUAL_COLUMN] = empty_dual_column(len(merged), merged.index)
        rest = pd.concat([d.loc[~d["_pair"].isin(ids)] for d in both])
        return pd.concat([rest, merged]).drop(columns="_pair")

    def _ends_before_rings(self, nd: pd.DataFrame, drop: np.ndarray) -> np.ndarray:
        """Pairs of nodes to merge: the ends of both sides of a pair at the same
        end of the middle line (within cut_snap along it), each joined to a ring
        node by an arc. One node, from which the two one way arcs to the ring
        are merged into a two way arc by the merging of roundabout branches."""
        n = len(self.src)
        keep = np.ones(n, dtype=bool)
        keep[drop] = False
        keep &= ~self.ring
        u = np.r_[self.src[keep], self.tgt[keep]]
        v = np.r_[self.tgt[keep], self.src[keep]]
        before_ring = np.unique(u[np.isin(v, self.ring_nodes)])
        e = nd.loc[
            nd["end"] & nd["node"].isin(before_ring) & ~nd["node"].isin(self.ring_nodes)
        ]
        m = e.loc[e["side"] == "A"].merge(
            e.loc[e["side"] == "B"], on="pair", suffixes=("_a", "_b")
        )
        m = m.loc[
            (m["node_a"] != m["node_b"])
            & ((m["mpos_a"] - m["mpos_b"]).abs() <= self.options.cut_snap)
        ]
        return m[["node_a", "node_b"]].to_numpy(dtype="int64").reshape(-1, 2)

    def _ray_positions(
        self, nd: pd.DataFrame, med: np.ndarray, drop: np.ndarray, links: np.ndarray
    ) -> None:
        """A node met by a single side road, merged with no other node, moves
        where the side road, continued straight, crosses the middle line, not to
        its projection: the side road keeps its direction. Positions on the middle
        line (mpos) changed in place; the projection is kept when the crossing is
        missing or too far (an angle under about 20 degrees)."""
        n = len(self.src)
        rows = nd.loc[
            ~nd["node"].duplicated(keep=False)
            & (nd["target"] == nd["node"])
            & ~np.isin(nd["node"], self.ring_nodes)
            & ~nd["end"]
        ]
        if not len(rows):
            return
        others = np.ones(n, dtype=bool)
        others[drop] = False
        others[links] = False
        ends = pd.DataFrame(
            {
                "node": np.r_[self.src, self.tgt],
                "arc": np.r_[np.arange(n), np.arange(n)],
                "start": np.r_[np.ones(n, bool), np.zeros(n, bool)],
            }
        )
        ends = ends.loc[others[ends["arc"].to_numpy()]]
        ends = ends.loc[ends["node"].isin(rows["node"])]
        single = ends.drop_duplicates("node", keep=False).set_index("node")
        rows = rows.loc[rows["node"].isin(single.index)]
        if not len(rows):
            return
        arc = single.loc[rows["node"], "arc"].to_numpy()
        start = single.loc[rows["node"], "start"].to_numpy()
        lines = shapely.remove_repeated_points(self.geo[arc])
        coords, idx = shapely.get_coordinates(lines, return_index=True)
        first = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
        last = np.r_[first[1:], len(idx)] - 1
        p = np.where(start[:, None], coords[first], coords[last])
        q = np.where(start[:, None], coords[first + 1], coords[last - 1])
        d = p - q
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        reach = 2 * self.options.max_distance
        ray = shapely.linestrings(
            np.stack([p, p + d * reach], axis=1).reshape(-1, 2),
            indices=np.repeat(np.arange(len(p)), 2),
        )
        m = med[rows["pair"].to_numpy()]
        node_pt = shapely.points(p)
        height = shapely.distance(node_pt, m)
        parts, owner = shapely.get_parts(
            shapely.intersection(ray, m), return_index=True
        )
        xy, k = shapely.get_coordinates(parts, return_index=True)
        owner = owner[k]
        dist = np.hypot(*(xy - p[owner]).T)
        best = pd.Series(dist).groupby(owner).idxmin()
        found = np.full(len(p), -1)
        found[best.index.to_numpy()] = best.to_numpy()
        ok = found >= 0
        ok[ok] = dist[found[ok]] <= 3 * height[ok] + 0.5
        ok &= height > 0.05
        if not ok.any():
            return
        cross = shapely.points(xy[found[ok]])
        nd.loc[rows.index[ok], "mpos"] = shapely.line_locate_point(m[ok], cross)

    def _side_arcs(self, side, chains, s0, s1, cut, med, med_len, point_of, offset):
        """One way arcs of one side on the middle line, cut at the targets of the
        side: side A along the middle line, side B against it"""
        sc, df = self.schema, self.df
        c = cut.loc[cut["side"].str.contains(side)].reset_index(drop=True)
        cp, cpos, ct = (
            c["pair"].to_numpy(),
            c["mpos"].to_numpy(),
            c["target"].to_numpy(),
        )
        k = np.flatnonzero(np.r_[cp[1:] == cp[:-1], False] & (np.r_[ct[1:], -1] != ct))
        geom = gh.line_substrings(
            gpd.GeoSeries(med[cp[k]]), cpos[k], cpos[k + 1], normalized=False
        )
        geom = gh.replace_ends(
            geom,
            point_of.reindex(ct[k]).to_numpy(),
            point_of.reindex(ct[k + 1]).to_numpy(),
        ).to_numpy()
        # the carriageway arc at the middle of the part gives the attributes
        frac = (cpos[k] + cpos[k + 1]) / 2 / np.maximum(med_len[cp[k]], 1e-9)
        if side == "B":
            frac = 1 - frac
        pos = s0[cp[k]] + frac * (s1 - s0)[cp[k]]
        arcs = pd.DataFrame(
            {
                "chain": self.chain_c,
                "arc": self.arcs_c,
                "s": self.cum_end - self.length[self.arcs_c],
                "e": self.cum_end,
            }
        )
        base = _arc_at(arcs, chains[cp[k]], pos)["arc"].to_numpy().astype(int)
        rows = df.iloc[base].copy()
        # the base arc runs against the middle line: sides swapped, directions
        # of the other modes inverted
        along = self.fwd[base] if side == "A" else ~self.fwd[base]
        flip = ~along
        if flip.any():
            idx = rows.index[flip]
            mapping = {a: b for a, b in sc.reverse_gauche_droite.items() if a in rows}
            swapped = rows.loc[idx, list(mapping)].copy()
            for a, b in mapping.items():
                rows.loc[idx, b] = swapped[a].to_numpy()
            sens_cols = [x["sens"] for x in sc.side_lanes().values()]
            for col in [c for c in sens_cols if c in rows]:
                rows.loc[idx, col] = ~rows.loc[idx, col].astype("boolean")
        flips = pd.array(flip, dtype="boolean")
        for col in (sc.dir_transit, sc.dir_velo, sc.dir_pieton):
            rows[col] = (rows[col].astype("boolean").array ^ flips).astype(
                df[col].dtype
            )
        rows[sc.dir_vl] = pd.array(
            np.full(len(k), side == "A"), dtype=df[sc.dir_vl].dtype
        )
        rows[sc.source] = pd.array(ct[k], dtype=df[sc.source].dtype)
        rows[sc.target] = pd.array(ct[k + 1], dtype=df[sc.target].dtype)
        rows[DUAL_COLUMN] = pd.arrays.ArrowExtensionArray(
            pa.StructArray.from_arrays(
                [
                    pa.array(cp[k].astype("int64") + self.id_offset),
                    pa.array(np.round(cpos[k], 1)),
                    pa.array(np.round(cpos[k + 1], 1)),
                    pa.array(np.full(len(k), "droite" if side == "A" else "gauche")),
                    pa.array(np.round(offset[cp[k]], 1)),
                ],
                fields=list(DUAL_TYPE),
            )
        )
        return rows.set_geometry(gpd.GeoSeries(geom, index=rows.index, crs=df.crs))


def _road_links(df: pd.DataFrame) -> np.ndarray:
    """First named road (liens_vers_route_nommee) of each arc, NaN without one"""
    res = np.full(len(df), np.nan)
    col = "liens_vers_route_nommee"
    if col not in df:
        return res
    links = pa.array(df[col].array, from_pandas=True)
    values = pc.list_flatten(links).to_numpy(zero_copy_only=False)
    parent = pc.list_parent_indices(links).to_numpy(zero_copy_only=False)
    parent, first = np.unique(parent, return_index=True)
    res[parent] = values[first]
    return res


def _same_road(name_a, road_a, name_b, road_b) -> np.ndarray:
    """True for the arcs of the same road: the same street name, or the same
    named road when one of them has no street name"""
    has_a, has_b = pd.notna(name_a), pd.notna(name_b)
    named = has_a & has_b
    equal = np.zeros(len(named), dtype=bool)
    equal[named] = name_a[named] == name_b[named]
    return equal | (~named & (road_a == road_b))


def _faces(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Polygons closed by two lines: a from V to q, then b from q' to V"""
    ca, ia = shapely.get_coordinates(a, return_index=True)
    cb, ib = shapely.get_coordinates(b, return_index=True)
    coords = np.vstack([ca, cb])
    ring = np.r_[ia, ib]
    order = np.argsort(ring, kind="stable")  # a's points, then b's, for each ring
    coords, ring = coords[order], ring[order]
    # close each ring with its first point
    first = np.r_[True, ring[1:] != ring[:-1]]
    closing = coords[first]
    coords = np.vstack([coords, closing])
    ring = np.r_[ring, np.unique(ring)]
    order = np.argsort(ring, kind="stable")
    rings = shapely.linearrings(coords[order], indices=ring[order])
    return shapely.make_valid(shapely.polygons(rings))


def _cut_table(nd: pd.DataFrame) -> pd.DataFrame:
    """One row per target of each pair: its mean position on the middle line and
    the sides of its nodes (A, B or AB)"""
    g = nd.groupby(["pair", "target"])
    cut = g["mpos"].mean().reset_index()
    has_a = (nd["side"] == "A").groupby([nd["pair"], nd["target"]]).any()
    has_b = (nd["side"] == "B").groupby([nd["pair"], nd["target"]]).any()
    side = np.where(
        has_a.to_numpy() & has_b.to_numpy(), "AB", np.where(has_a, "A", "B")
    )
    cut["side"] = side
    return cut.sort_values(["pair", "mpos"], ignore_index=True)


def _nearest(cn: pd.DataFrame, chain, pos, direction: str) -> np.ndarray:
    """Position of the nearest node of the chain (or the next / previous one)"""
    q = pd.DataFrame({"chain": chain, "pos": pos, "k": np.arange(len(pos))})
    nodes = cn.rename(columns={"pos": "npos"}).sort_values("npos")
    m = pd.merge_asof(
        q.sort_values("pos"),
        nodes[["chain", "npos"]],
        left_on="pos",
        right_on="npos",
        by="chain",
        direction=direction,
    ).sort_values("k")
    return m["npos"].to_numpy(dtype=float)


def _arc_at(arcs: pd.DataFrame, chain, pos) -> pd.DataFrame:
    """The arc of the chain where each position lies (its start before it)"""
    q = pd.DataFrame({"chain": chain, "pos": pos, "k": np.arange(len(pos))})
    m = pd.merge_asof(
        q.sort_values("pos"),
        arcs.sort_values("s"),
        left_on="pos",
        right_on="s",
        by="chain",
        direction="backward",
    ).sort_values("k")
    return m.reset_index(drop=True)


def log_dual_carriageways(
    logger: logging.Logger, c: dict, options: DualCarriagewayOptions, left: int
) -> None:
    """Log the counts c of the step, with the number of arcs left"""
    logger.info(
        "dual_carriageways: %d sections of dual carriageways moved to their "
        "middle line, of %d runs of %d chains of carriageways within %g m; "
        "refused: %d with lengths more than %g times different, %d on a "
        "chain section already paired, %d too short; %d ends moved to the "
        "node before a ring, %d arcs split at the ends",
        c["merged"],
        c["pairs"],
        c["chains"],
        options.max_distance,
        c["refused_ratio"],
        options.max_ratio,
        c["refused_overlap"],
        c["refused_short"],
        c["ends_moved"],
        c["arcs_split"],
    )
    logger.info(
        "dual_carriageways: %d arcs dropped, %d added (%d one way arcs on "
        "the middle lines, %d parts of split arcs), %d side roads extended, %d "
        "junctions merged, %d loops dropped, %d arcs left",
        c["arcs_dropped"],
        c["arcs_added"] + c["split_added"],
        c["arcs_added"],
        c["split_added"],
        c["extended"],
        c["junctions"],
        c["loops"],
        left,
    )
    if options.eyes:
        logger.info(
            "dual_carriageways: %d eyes (one way branches between the same "
            "nodes, at most %g m) moved to their middle line, of %d found; "
            "refused: %d farther than %g m apart, with lengths more than %g "
            "times different, two names or a node inside, %d on a branch "
            "already paired, %d too short; %d arcs dropped, %d added, %d side "
            "roads extended, %d junctions merged, %d loops dropped",
            c["eyes_merged"],
            options.eye_length,
            c["eyes_eye_candidates"],
            c["eyes_eye_refused"],
            options.max_distance,
            options.max_ratio,
            c["eyes_refused_overlap"],
            c["eyes_refused_short"],
            c["eyes_arcs_dropped"],
            c["eyes_arcs_added"] + c["eyes_split_added"],
            c["eyes_extended"],
            c["eyes_junctions"],
            c["eyes_loops"],
        )
    if options.rings:
        logger.info(
            "dual_carriageways: %d pairs of one way roads of opposite directions "
            "between two roundabouts moved to their middle line, of %d found; "
            "%d arcs dropped, %d added, %d side roads extended",
            c["rings_merged"],
            c["rings_pairs"],
            c["rings_arcs_dropped"],
            c["rings_arcs_added"] + c["rings_split_added"],
            c["rings_extended"],
        )
