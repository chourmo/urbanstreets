"""The two one way branches between a road and a roundabout become a two way arc.

A road often meets a roundabout by two one way branches that leave it at a node
V: an entry, that joins the ring at a node a, and an exit, that leaves the ring
at a node b, with the ring between b and a as the third side of a triangle. The
roundabout is kept: the two branches become one two way arc from V, along the
middle line of the branches, to the point P where it crosses the ring between b
and a. The ring is split at P, unless a node of the ring is close to it.

Branches are followed from the ring, step by step for all of them at once,
while the node reached has two arcs open to cars. A pair is merged when V is
joined to the ring by exactly one entry and one exit and nothing else, V has an
approach road open both ways (a triangle) or several other roads (a junction),
no other road meets the ring between b and a, the longest branch and the
distance between the branches are small enough or the branches leave V side by
side, both branches have the same access and the same levels, such as a bridge
under both. Approach roads one way only are left for the merging of dual
carriageways.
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

from urbanstreets import inspection
from urbanstreets.network import Arcs, arcs_meeting, replace_part, split_arcs
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.thresholds import NODE_SNAP, PARALLEL_DISTANCE
from urbanstreets.utils import is_false, is_true


@dataclass
class RoundaboutOptions:
    """Thresholds of the merging of roundabout branches.

    Parameters
    ----------
    max_length : float, default 100.0
        Length, in metres, of the longest branch of a pair above which the
        branches must be close all along (long_distance).
    long_distance : float, default 12.0
        Maximum mean distance, in metres, between the branches of a pair longer
        than max_length: separate roads that only meet at V are refused. 0 to
        refuse every pair longer than max_length, but the wide ones.
    max_distance : float, default 40.0
        Maximum Hausdorff distance, in metres, between the two branches.
    wide_angle : float, default 40.0
        Largest angle at V, in degrees, between the branches of a pair above the
        limits of long_distance or max_distance that is merged all the same: a
        wide splitter island. The branches of a loop, around a car park or a
        housing estate, leave V in other directions. 0 to refuse them all.
    wide_mean : float, default 20.0
        Maximum mean distance, in metres, between the branches of such a pair.
    wide_distance : float, default 60.0
        Maximum Hausdorff distance, in metres, between them.
    snap : float, default 3.0
        A new node closer than this distance, in metres, to an existing node
        of the same line is replaced by this node: the point of the ring where
        the new arc ends, and the points of the new arc where the paths met in
        the middle of a branch are joined.
    max_arcs : int, default 20
        Maximum number of arcs of a branch.
    """

    max_length: float = 100.0
    max_distance: float = PARALLEL_DISTANCE
    long_distance: float = 12.0
    wide_angle: float = 40.0
    wide_mean: float = 20.0
    wide_distance: float = 60.0
    snap: float = NODE_SNAP
    max_arcs: int = 20


# reasons of a refused pair, in the order they are checked
REFUSALS = ["approach", "ring", "length", "level", "access", "gap"]


def merge_roundabout_branches(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    options: RoundaboutOptions | None = None,
    inspect: bool = False,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Merge the pairs of one way branches between a road and a roundabout into
    a two way arc.

    The new arc goes from the node V where the branches leave the road, along
    the middle line of the branches (with Z), to the point P where this line
    crosses the ring between the branches. It
    gets the attributes of the arc of the entry at V (its cleabs too), the
    lowest speed of the branches, the sum of their lanes and widths, the
    directions of both branches for each mode, and a bike lane on each side: the
    right side of the entry, in the direction of traffic, gives its right side,
    the right side of the exit its left side (the inner side of a branch is
    used when its right side has none). The addresses of the branches are
    dropped. Paths that met a branch between its ends are extended to the new
    arc, split at their point.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        Arcs of the filter, with the columns of the schema after renaming.
    schema : BDTopoRouteSchema
        Column names.
    options : RoundaboutOptions, optional
        Thresholds, the defaults if None.
    inspect : bool, default False
        Add to the counts the table of the pairs (``candidates``), see
        urbanstreets.inspection.

    Returns
    -------
    geopandas.GeoDataFrame
        The arcs, without the merged branches, with the new arcs and the split
        ring arcs at the end, on new index labels.
    dict
        Counts of the step: pairs found by kind, refused by reason, merged,
        arcs dropped and added, paths reconnected, and the cleabs of the
        dropped branches (``dropped_cleabs``).
    """
    options = options or RoundaboutOptions()
    roads = _ring_roads(df, schema, options)
    if not roads.any():
        return df, _empty_counts()
    network, part = df, arcs_meeting(df, schema, roads)
    df = network.loc[part]
    net = _BranchMerge(df, schema)
    pairs = net.branch_pairs(options.max_arcs)
    counts = _empty_counts() | {
        "rings": net.n_rings,
        "pairs": len(pairs),
        "triangles": int((pairs["kind"] == "triangle").sum()),
        "junctions": int((pairs["kind"] == "junction").sum()),
    }
    if not len(pairs):
        return network, counts
    pairs = net.check(pairs, options)
    if inspect:
        counts["candidates"] = net.candidates(pairs)
    for reason in REFUSALS:
        counts[f"refused_{reason}"] = int((pairs["refused"] == reason).sum())
    pairs = pairs.loc[pairs["refused"].isna()]
    counts["merged"] = len(pairs)
    if not len(pairs):
        return network, counts
    df, built = net.rebuild(pairs, options)
    counts.update(built)
    return replace_part(network, part, df), counts


def _empty_counts() -> dict:
    counts = dict.fromkeys(
        [
            "rings",
            "pairs",
            "triangles",
            "junctions",
            "merged",
            "arcs_dropped",
            "arcs_added",
            "ring_split",
            "ring_nodes",
            "paths_reconnected",
            "path_loops",
            *(f"refused_{reason}" for reason in REFUSALS),
        ],
        0,
    )
    return counts | {"dropped_cleabs": [], "loop_cleabs": []}


def _ring_roads(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, options: RoundaboutOptions
) -> np.ndarray:
    """Mask of the arcs of the rings and of the roads from them to the next junction,
    of at most max_arcs arcs: all that the merging looks at, with the arcs that meet
    them"""
    src = df[schema.source].to_numpy(dtype="int64")
    tgt = df[schema.target].to_numpy(dtype="int64")
    car = ~is_false(df[schema.acces_vl])
    ring = df[schema.nature_detaillee].eq("Rond-point").fillna(False).to_numpy(bool)
    size = max(src.max(initial=0), tgt.max(initial=0)) + 1
    # the road goes on where only two arcs meet
    ends = np.r_[src[car], tgt[car]]
    past = np.bincount(ends, minlength=size) == 2
    roads = car & ring
    reached = np.zeros(size, dtype=bool)
    reached[src[roads]] = reached[tgt[roads]] = True
    left = np.flatnonzero(car & ~roads)
    for _ in range(options.max_arcs):
        new = reached[src[left]] | reached[tgt[left]]
        if not new.any():
            break
        roads[left[new]] = True
        ends = np.r_[src[left[new]], tgt[left[new]]]
        reached[:] = False
        reached[ends[past[ends]]] = True
        left = left[~new]
    return roads


class _BranchMerge(Arcs):
    """Merge of the branches of the roundabouts: finds their pairs, checks them and
    replaces each one by an arc, with the graph of the roads open to cars"""

    def __init__(self, df: gpd.GeoDataFrame, schema: BDTopoRouteSchema):
        self.df = df
        self.schema = sc = schema
        super().__init__(df, schema)
        self.car = ~is_false(df[sc.acces_vl])
        ring = df[sc.nature_detaillee].eq("Rond-point").fillna(False).to_numpy(bool)
        self.ring = self.car & ring
        dv = df[sc.dir_vl]
        self.one_fwd = is_true(dv)
        self.one_bwd = is_false(dv)

        # car graph: degree of the nodes and their arcs, sorted by node
        ca = np.flatnonzero(self.car)
        ends_node = np.concatenate([self.src[ca], self.tgt[ca]])
        ends_arc = np.concatenate([ca, ca])
        order = np.argsort(ends_node, kind="stable")
        self.ends_arc = ends_arc[order]
        self.nodes, self.first, self.deg = np.unique(
            ends_node[order], return_index=True, return_counts=True
        )
        # all arcs: degree of the nodes
        all_nodes, all_deg = np.unique(
            np.concatenate([self.src, self.tgt]), return_counts=True
        )
        self.all_deg = pd.Series(all_deg, index=all_nodes)

        # rings: connected components of the ring arcs
        self.ra = np.flatnonzero(self.ring)
        if len(self.ra):
            comp = pg.PandasGraph(
                pd.Series(self.src[self.ra]),
                pd.Series(self.tgt[self.ra]),
                directed=False,
            ).components()
        else:
            comp = pd.Series(dtype="int64")
        self.ring_of = comp
        self.n_rings = int(comp.nunique())
        self.is_ring = np.zeros(len(self.nodes), bool)
        self.is_ring[self.pos(comp.index.to_numpy())] = True

    def pos(self, nodes: np.ndarray) -> np.ndarray:
        """Positions of nodes of the car graph in self.nodes"""
        return np.searchsorted(self.nodes, nodes)

    def on_ring(self, nodes: np.ndarray) -> np.ndarray:
        p = np.minimum(self.pos(nodes), len(self.nodes) - 1)
        return (self.nodes[p] == nodes) & self.is_ring[p]

    # ----------------------------------------------------------------------------
    # detection

    def branch_pairs(self, max_arcs: int) -> pd.DataFrame:
        """Pairs of one way branches, an entry and an exit, from a node V to the
        same ring: one row per pair, with the arcs of each branch in steps"""
        src, tgt, car, ring = self.src, self.tgt, self.car, self.ring
        s_r, t_r = self.on_ring(src) & car, self.on_ring(tgt) & car
        start = np.flatnonzero(car & ~ring & (s_r ^ t_r))
        n = len(start)
        a_node = np.where(s_r[start], src[start], tgt[start])
        cur_arc = start.copy()
        cur_node = np.where(s_r[start], tgt[start], src[start])
        # the geometry of the arc goes from the ring toward V
        along = s_r[start]
        out_ok = np.where(along, self.one_fwd[start], self.one_bwd[start])
        in_ok = np.where(along, self.one_bwd[start], self.one_fwd[start])
        two_ok = ~self.one_fwd[start] & ~self.one_bwd[start]
        blen = self.length[start].copy()
        steps = [(np.arange(n), np.zeros(n, int), start, along)]
        active = np.ones(n, bool)
        for k in range(1, max_arcs):
            p = self.pos(cur_node)
            go = active & (self.deg[p] == 2) & ~self.is_ring[p]
            if not go.any():
                break
            i = np.flatnonzero(go)
            a1 = self.ends_arc[self.first[p[i]]]
            a2 = self.ends_arc[self.first[p[i]] + 1]
            nxt = np.where(a1 == cur_arc[i], a2, a1)
            al = src[nxt] == cur_node[i]
            out_ok[i] &= np.where(al, self.one_fwd[nxt], self.one_bwd[nxt])
            in_ok[i] &= np.where(al, self.one_bwd[nxt], self.one_fwd[nxt])
            two_ok[i] &= ~self.one_fwd[nxt] & ~self.one_bwd[nxt]
            blen[i] += self.length[nxt]
            steps.append((i, np.full(len(i), k), nxt, al))
            cur_arc[i] = nxt
            cur_node[i] = np.where(al, tgt[nxt], src[nxt])
        # a branch that is still on a node of degree 2, or back on a ring, is not
        # a branch from a road
        p = self.pos(cur_node)
        ends = (self.deg[p] != 2) & ~self.is_ring[p]

        self.steps = pd.DataFrame(
            {
                "branch": np.concatenate([s[0] for s in steps]),
                "step": np.concatenate([s[1] for s in steps]),
                "arc": np.concatenate([s[2] for s in steps]),
                "along": np.concatenate([s[3] for s in steps]),
            }
        ).sort_values(["branch", "step"], ignore_index=True)
        br = pd.DataFrame(
            {
                "V": cur_node,
                "a": a_node,
                "ring": self.ring_of.reindex(a_node).to_numpy(),
                "role": np.select(
                    [in_ok, out_ok, two_ok], ["entry", "exit", "two"], "mixed"
                ),
                "len": blen,
                "last": cur_arc,
            }
        )
        br = br.loc[ends]

        # exactly one entry and one exit between V and the ring, nothing else
        role = br["role"].to_numpy()
        entry, exit_ = pd.Series(role == "entry"), pd.Series(role == "exit")
        cnt = pd.DataFrame({"entry": entry, "exit": exit_, "other": ~entry & ~exit_})
        cnt = cnt.groupby([br["V"].to_numpy(), br["ring"].to_numpy()]).sum()
        ok = (cnt["entry"] == 1) & (cnt["exit"] == 1) & (cnt["other"] == 0)
        ok = cnt.index[ok]
        sel = br.loc[pd.MultiIndex.from_frame(br[["V", "ring"]]).isin(ok)]
        sel = sel.rename_axis("branch").reset_index()
        e = sel.loc[sel["role"] == "entry"].set_index(["V", "ring"])
        x = sel.loc[sel["role"] == "exit"].set_index(["V", "ring"])
        pairs = e.add_suffix("_e").join(x.add_suffix("_x")).reset_index()
        pairs = pairs.drop(columns=["role_e", "role_x"])

        # kind: by the other arcs open to cars at V
        V = pairs["V"].to_numpy()
        pv = self.pos(V)
        dv = self.deg[pv]
        kind = np.where(dv > 3, "junction", "approach_none").astype(object)
        d3 = np.flatnonzero(dv == 3)
        if len(d3):
            arcs3 = np.stack(
                [self.ends_arc[self.first[pv[d3]] + k] for k in range(3)], axis=1
            )
            used = pairs[["last_e", "last_x"]].to_numpy()[d3]
            other = (arcs3 != used[:, :1]) & (arcs3 != used[:, 1:])
            third = arcs3[np.arange(len(d3)), other.argmax(axis=1)]
            two_way = ~self.one_fwd[third] & ~self.one_bwd[third]
            kind[d3] = np.where(
                other.any(axis=1) & two_way, "triangle", "approach_one_way"
            )
        pairs["kind"] = kind
        return pairs

    def ring_sections(self, pairs: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Arcs of the ring from b, where the exit leaves it, to a, where the
        entry joins it, following traffic: True for the pairs where it is found
        with no other road open to cars between b and a, and the arcs in order"""
        ra = self.ra
        fwd, bwd = ra[self.one_fwd[ra]], ra[self.one_bwd[ra]]
        frm = np.concatenate([self.src[fwd], self.tgt[bwd]])
        nxt = pd.DataFrame(
            {
                "node": np.concatenate([self.tgt[fwd], self.src[bwd]]),
                "arc": np.concatenate([fwd, bwd]),
            },
            index=frm,
        )
        nxt = nxt.loc[~nxt.index.duplicated(keep=False)]
        node = pairs["a_x"].to_numpy().copy()
        target = pairs["a_e"].to_numpy()
        ok = np.ones(len(node), bool)
        done = node == target
        rows = []
        for k in range(200):
            i = np.flatnonzero(~done)
            if not len(i):
                break
            step = nxt.reindex(node[i])
            lost = step["node"].isna().to_numpy()
            ok[i[lost]] = False
            done[i[lost]] = True
            i = i[~lost]
            new = step["node"].to_numpy()[~lost].astype("int64")
            rows.append((i, np.full(len(i), k), step["arc"].to_numpy()[~lost]))
            node[i] = new
            arrived = new == target[i]
            done[i[arrived]] = True
            mid = i[~arrived]
            # another road at a node between b and a
            busy = self.deg[self.pos(node[mid])] > 2
            ok[mid[busy]] = False
            done[mid[busy]] = True
        ok &= node == target
        if rows:
            sections = pd.DataFrame(
                {
                    "pair": np.concatenate([r[0] for r in rows]),
                    "step": np.concatenate([r[1] for r in rows]),
                    "arc": np.concatenate([r[2] for r in rows]).astype("int64"),
                }
            )
        else:
            sections = pd.DataFrame({"pair": [], "step": [], "arc": []}, dtype="int64")
        sections = sections.loc[ok[sections["pair"].to_numpy()]]
        return ok, sections.sort_values(["pair", "step"], ignore_index=True)

    def check(self, pairs: pd.DataFrame, options: RoundaboutOptions) -> pd.DataFrame:
        """The pairs with the reason of their refusal (missing when merged), the
        branch lines from V and the ring sections"""
        sc = self.schema
        pairs = pairs.copy()
        refused = pd.Series(pd.NA, index=pairs.index, dtype="object")

        def refuse(mask, reason):
            refused.loc[np.asarray(mask) & refused.isna().to_numpy()] = reason

        refuse(~pairs["kind"].isin(["triangle", "junction"]), "approach")
        ok, self.sections = self.ring_sections(pairs)
        refuse(~ok, "ring")
        # branch lines from V, and the distance between them
        entry = self.branch_lines(pairs["branch_e"].to_numpy())
        exit_ = self.branch_lines(pairs["branch_x"].to_numpy())
        long = np.maximum(pairs["len_e"], pairs["len_x"]) > options.max_length
        mean = _mean_distance(entry, exit_)
        gap = shapely.hausdorff_distance(entry, exit_)
        # wide splitter islands: the branches leave V side by side
        wide = (_angle(entry, exit_) <= options.wide_angle) & (
            mean <= options.wide_mean
        )
        wide &= gap <= options.wide_distance
        refuse(long & (mean > options.long_distance) & ~wide, "length")

        # same levels and access along both branches
        arcs = self.pair_arcs(pairs)
        level = self.df[sc.position_sol].to_numpy(dtype="float64", na_value=0)
        # a level of one of the branches only
        side = (arcs["side"] == "e").groupby(
            [arcs["pair"].to_numpy(), level[arcs["arc"]]]
        )
        bad = (side.min() == side.max()).groupby(level=0).any()
        refuse(bad.reindex(pairs.index, fill_value=False).to_numpy(), "level")
        access = [sc.acces_vl, sc.acces_transit, sc.acces_velo, sc.acces_pieton]
        rows = self.df[access].iloc[arcs["arc"].to_numpy()]
        codes = rows.apply(lambda column: pd.factorize(column)[0])
        codes = codes.groupby(arcs["pair"].to_numpy())
        differ = (codes.min() != codes.max()).any(axis=1)
        refuse(differ.reindex(pairs.index, fill_value=False).to_numpy(), "access")

        refuse((gap > options.max_distance) & ~wide, "gap")

        # the middle line of the branches, from V, and where it meets the ring
        median = gh.median_line(
            gpd.GeoSeries(entry, crs=self.df.crs), gpd.GeoSeries(exit_, crs=self.df.crs)
        ).to_numpy()
        med_end, sec_pos = self.crossings(pairs, median)
        pairs["refused"] = refused
        pairs["gap"] = gap
        pairs["entry_line"] = entry
        pairs["exit_line"] = exit_
        pairs["median"] = median
        pairs["med_end"] = med_end
        pairs["sec_pos"] = sec_pos
        return pairs

    def section_lines(self, sections: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lines of the ring sections from b to a, and the pair of each line"""
        has, chain = np.unique(sections["pair"].to_numpy(), return_inverse=True)
        arcs = sections["arc"].to_numpy()
        # sections follow traffic: arcs one way against their geometry are reversed
        lines = gh.join_lines(
            gpd.GeoSeries(self.geo[arcs]), chain, reverse=self.one_bwd[arcs]
        )
        return lines.to_numpy(), has

    def crossings(
        self, pairs: pd.DataFrame, median: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Point of the ring section of each pair where its middle line stops:
        the first crossing from V (the end of the middle line, the middle of a
        and b, is often inside the roundabout), else the projection of the end
        of the middle line; its distance along the middle line and along the
        section (NaN when a and b are the same node, the whole middle line)"""
        med_end = shapely.length(median)
        sec_pos = np.full(len(pairs), np.nan)
        position = pd.Series(np.arange(len(pairs)), index=pairs.index)
        sec = self.sections.loc[self.sections["pair"].isin(pairs.index)]
        if len(sec):
            line, has = self.section_lines(sec)
            has = position.reindex(has).to_numpy()
            med = median[has]
            parts, owner = shapely.get_parts(
                shapely.intersection(med, line), return_index=True
            )
            xy, k = shapely.get_coordinates(parts, return_index=True)
            points, owner = shapely.points(xy), owner[k]
            along = shapely.line_locate_point(med[owner], points)
            order = np.lexsort((along, owner))
            # first crossing of each middle line (none may cross)
            starts = np.r_[True, owner[order][1:] != owner[order][:-1]]
            first = order[starts[: len(order)]]
            end = shapely.get_point(med, -1)
            end[owner[first]] = points[first]
            med_end[has[owner[first]]] = along[first]
            sec_pos[has] = shapely.line_locate_point(line, end)
        return med_end, sec_pos

    def candidates(self, pairs: pd.DataFrame) -> gpd.GeoDataFrame:
        """Inspection table of the checked pairs: both branch lines, the
        reason of the refusal, the cleabs of the arcs of the branches"""
        arcs = self.pair_arcs(pairs)
        cleabs = (
            pd.Series(self.df["cleabs"].to_numpy()[arcs["arc"].to_numpy()])
            .groupby(arcs["pair"].to_numpy())
            .agg(list)
            .reindex(pairs.index)
        )
        geometry = shapely.multilinestrings(
            np.c_[
                pairs["entry_line"].to_numpy(), pairs["exit_line"].to_numpy()
            ].ravel(),
            indices=np.repeat(np.arange(len(pairs)), 2),
        )
        return inspection.candidates(
            geometry,
            pairs["refused"].to_numpy(),
            cleabs.tolist(),
            length=np.maximum(pairs["len_e"], pairs["len_x"]).to_numpy(),
            crs=self.df.crs,
        )

    def pair_arcs(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """The arcs of both branches of each pair: pair label, side (e or x),
        step from the ring, arc, and along (its geometry goes toward V)"""
        parts = []
        for col, side in (("branch_e", "e"), ("branch_x", "x")):
            m = pd.DataFrame({"pair": pairs.index, "branch": pairs[col].to_numpy()})
            m = m.merge(self.steps, on="branch")
            m["side"] = side
            parts.append(m)
        return pd.concat(parts, ignore_index=True)

    def branch_lines(self, branches: np.ndarray) -> np.ndarray:
        """Lines of branches, from V to the ring"""
        m = pd.DataFrame({"chain": np.arange(len(branches)), "branch": branches})
        m = m.merge(self.steps, on="branch").sort_values(
            ["chain", "step"], ascending=[True, False]
        )
        # an arc along the walk goes from the ring toward V: reversed
        return gh.join_lines(
            gpd.GeoSeries(self.geo[m["arc"].to_numpy()]),
            m["chain"].to_numpy(),
            reverse=m["along"].to_numpy(),
        ).to_numpy()

    # ----------------------------------------------------------------------------
    # rebuild

    def rebuild(
        self, pairs: pd.DataFrame, options: RoundaboutOptions
    ) -> tuple[gpd.GeoDataFrame, dict]:
        """Replace the branches of the pairs by the new arcs"""
        sc, df = self.schema, self.df
        labels = pairs.index.to_numpy()
        pairs = pairs.reset_index(drop=True)
        self.next_node = self.next_id
        self.new_points = {}

        # point P where the middle line crosses the ring: a node, or a cut of an
        # arc; the middle line stops there
        p_node, cuts = self.ring_points(pairs, labels, options.snap)
        ring_rows, cuts = self.split_ring(cuts, options.snap)
        p_node[cuts["pair"].to_numpy()] = cuts["node"].to_numpy()
        median = gh.line_substrings(
            gpd.GeoSeries(pairs["median"].to_numpy(), crs=df.crs),
            np.zeros(len(pairs)),
            pairs["med_end"].to_numpy(),
            normalized=False,
        ).to_numpy()
        lines = gh.replace_ends(
            gpd.GeoSeries(median), end=self.points(p_node)
        ).to_numpy()

        # paths met by a branch between its ends join the new arc
        arcs = self.pair_arcs(pairs)
        inner = self.inner_nodes(pairs, arcs, lines, p_node, options.snap)
        new_rows = self.new_rows(pairs, arcs, lines, p_node, inner)

        # extend the paths to their point of the new arc
        drop = np.unique(arcs["arc"].to_numpy())
        geoms = self.geo.copy()
        src, tgt = self.src.copy(), self.tgt.copy()
        moved = set()
        if len(inner):
            first = shapely.get_point(lines, 0)
            last = shapely.get_point(lines, -1)
            point_of = dict(self.new_points)
            point_of.update(zip(pairs["V"].tolist(), first, strict=True))
            point_of.update(zip(p_node.tolist(), last, strict=True))
            to_node = dict(
                zip(inner["node"].tolist(), inner["to_node"].tolist(), strict=True)
            )
            to_node = pd.Series(to_node)
            point_of = pd.Series(point_of)
            others = np.ones(len(src), dtype=bool)
            others[drop] = False
            at_src = others & np.isin(src, to_node.index)
            at_tgt = others & np.isin(tgt, to_node.index)
            touched = np.flatnonzero(at_src | at_tgt)
            new_src = np.where(at_src, to_node.reindex(src).to_numpy(), src)
            new_tgt = np.where(at_tgt, to_node.reindex(tgt).to_numpy(), tgt)
            new_src, new_tgt = new_src.astype("int64"), new_tgt.astype("int64")
            geoms[touched] = gh.extend_lines(
                gpd.GeoSeries(geoms[touched]),
                start=np.where(
                    at_src[touched], point_of.reindex(new_src[touched]).to_numpy(), None
                ),
                end=np.where(
                    at_tgt[touched], point_of.reindex(new_tgt[touched]).to_numpy(), None
                ),
            ).to_numpy()
            src, tgt = new_src, new_tgt
            moved = set(touched.tolist())

        # a path between the two branches now joins a node to itself
        moved = np.array(sorted(moved), dtype="int64")
        loops = moved[src[moved] == tgt[moved]]

        out = df.copy()
        out[sc.source] = pd.array(src, dtype=df[sc.source].dtype)
        out[sc.target] = pd.array(tgt, dtype=df[sc.target].dtype)
        out = out.set_geometry(gpd.GeoSeries(geoms, index=df.index, crs=df.crs))
        split = np.unique(cuts["arc"].to_numpy())
        added = pd.concat([ring_rows, new_rows])
        start = int(df.index.max()) + 1
        added.index = pd.RangeIndex(start, start + len(added))
        removed = np.union1d(np.union1d(drop, split), loops)
        out = pd.concat([out.drop(index=df.index[removed]), added])

        kept = df["cleabs"].iloc[pairs["last_e"].to_numpy()]
        dropped = df["cleabs"].iloc[drop]
        counts = {
            "arcs_dropped": len(drop) + len(split) + len(loops),
            "arcs_added": len(added),
            "ring_split": len(split),
            "ring_nodes": int(len(pairs) - len(cuts)),
            "paths_reconnected": len(moved) - len(loops),
            "path_loops": len(loops),
            "dropped_cleabs": dropped[~dropped.isin(kept)].tolist(),
            "loop_cleabs": df["cleabs"].iloc[loops].tolist(),
        }
        return out, counts

    def points(self, nodes: np.ndarray) -> np.ndarray:
        """Points of nodes: new ones, or the end of an arc"""
        out = np.empty(len(nodes), dtype=object)
        known = pd.Series(self.new_points, dtype=object)
        new = np.isin(nodes, known.index)
        out[new] = known.reindex(nodes[new]).to_numpy()
        out[~new] = self.node_points(nodes[~new])
        return out

    def ring_points(
        self, pairs: pd.DataFrame, labels: np.ndarray, snap: float
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Point P of each pair, where its middle line crosses the ring between b
        and a: its node (-1 where a ring arc is cut), and the cuts (pair, ring arc
        and position along its geometry)"""
        p_node = pairs["a_e"].to_numpy(dtype="int64").copy()
        sec = self.sections
        pos_of = pd.Series(np.arange(len(pairs)), index=labels)
        sec = sec.loc[sec["pair"].isin(labels)].copy()
        sec["p"] = pos_of.reindex(sec["pair"]).to_numpy()
        sec = sec.sort_values(["p", "step"], ignore_index=True)
        empty = pd.DataFrame(
            {"pair": np.array([], "int64"), "arc": np.array([], "int64"), "pos": []}
        )
        if not len(sec):
            return p_node, empty
        has, chain = np.unique(sec["p"].to_numpy(), return_inverse=True)
        arcs = sec["arc"].to_numpy()
        pos = pairs["sec_pos"].to_numpy()[has]
        length = self.length[arcs]
        cum_end = pd.Series(length).groupby(chain).cumsum().to_numpy()
        cum_start = cum_end - length
        p = pos[chain]
        # the arc of each section where P lies
        last = np.r_[chain[1:] != chain[:-1], True]
        inside = (p >= cum_start) & ((p < cum_end) | last)
        rows = np.flatnonzero(inside)
        rows = rows[np.r_[True, chain[rows][1:] != chain[rows][:-1]]]
        to_start = p[rows] - cum_start[rows]
        to_end = np.maximum(cum_end[rows] - p[rows], 0)
        a = arcs[rows]
        start_node = np.where(self.one_fwd[a], self.src[a], self.tgt[a])
        end_node = np.where(self.one_fwd[a], self.tgt[a], self.src[a])
        near_start = (to_start <= snap) & (to_start <= to_end)
        near_end = ~near_start & (to_end <= snap)
        cut = ~near_start & ~near_end
        pair = has[chain[rows]]
        p_node[pair[near_start]] = start_node[near_start]
        p_node[pair[near_end]] = end_node[near_end]
        p_node[pair[cut]] = -1
        geom_pos = np.where(self.one_fwd[a], to_start, length[rows] - to_start)
        cuts = pd.DataFrame({"pair": pair[cut], "arc": a[cut], "pos": geom_pos[cut]})
        return p_node, cuts

    def split_ring(
        self, cuts: pd.DataFrame, snap: float
    ) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
        """Rows of the parts of the ring arcs cut at the points P, and the cuts
        with their new node (cuts of an arc closer than snap share a node)"""
        sc = self.schema
        cuts = cuts.sort_values(["arc", "pos"], ignore_index=True)
        if not len(cuts):
            cuts["node"] = np.array([], dtype="int64")
            return self.df.iloc[[]], cuts
        arc, pos = cuts["arc"].to_numpy(), cuts["pos"].to_numpy()
        new = np.r_[True, (arc[1:] != arc[:-1]) | (np.diff(pos) > snap)]
        cuts["node"] = self.next_node + np.cumsum(new) - 1
        self.next_node = int(cuts["node"].iloc[-1]) + 1

        # parts of each arc: from its start or a cut to the next cut or its end
        c = cuts.loc[new]
        rows, parts = split_arcs(
            self.df,
            sc,
            self,
            *(c[name].to_numpy() for name in ("arc", "pos", "node")),
        )
        inside = ~parts["last"].to_numpy()
        self.new_points.update(
            zip(
                parts["target"][inside].tolist(),
                shapely.get_point(np.asarray(rows.geometry.array)[inside], -1),
                strict=True,
            )
        )
        return rows, cuts

    def address_cols(self, end: str) -> list[str]:
        return [c for c in self.df.columns if c.startswith(f"borne_{end}_")]

    def inner_nodes(
        self,
        pairs: pd.DataFrame,
        arcs: pd.DataFrame,
        lines: np.ndarray,
        p_node: np.ndarray,
        snap: float,
    ) -> pd.DataFrame:
        """Nodes between the arcs of a branch where other arcs meet it: pair,
        position along the new arc, and the node that replaces it (itself when
        it cuts the new arc, V or P near its ends, or a cut closer than snap)"""
        last = arcs.groupby(["pair", "side"])["step"].transform("max")
        rows = arcs.loc[arcs["step"] < last]
        arc, along = rows["arc"].to_numpy(), rows["along"].to_numpy()
        # the end of the arc toward V
        node = np.where(along, self.tgt[arc], self.src[arc])
        busy = self.all_deg.reindex(node).to_numpy() > 2
        arc, node, along = arc[busy], node[busy], along[busy]
        pair = rows["pair"].to_numpy()[busy]
        point = shapely.get_point(self.geo[arc], np.where(along, -1, 0))
        pos = shapely.line_locate_point(lines[pair], point)
        length = shapely.length(lines[pair])
        to_node = np.where(pos <= snap, pairs["V"].to_numpy()[pair], node)
        to_node = np.where(pos >= length - snap, p_node[pair], to_node)
        res = pd.DataFrame({"node": node, "pair": pair, "pos": pos, "to_node": to_node})
        res = res.drop_duplicates("node").sort_values(
            ["pair", "pos"], ignore_index=True
        )
        # cuts closer than snap share the first node
        cut = (res["to_node"] == res["node"]).to_numpy()
        p, q = res["pair"].to_numpy(), res["pos"].to_numpy()
        same = np.r_[False, (p[1:] == p[:-1]) & (np.diff(q) <= snap) & cut[:-1]] & cut
        group = np.cumsum(~same)
        res["to_node"] = res.groupby(group)["to_node"].transform("first")
        res["cut"] = cut & ~same
        return res

    def new_rows(
        self,
        pairs: pd.DataFrame,
        arcs: pd.DataFrame,
        lines: np.ndarray,
        p_node: np.ndarray,
        inner: pd.DataFrame,
    ) -> gpd.GeoDataFrame:
        """Rows of the new arcs, split where paths join them"""
        sc, df = self.schema, self.df
        cuts = inner.loc[inner["cut"]]
        edges = pd.DataFrame(
            {
                "source": pairs["V"].to_numpy(dtype="int64"),
                "target": p_node,
                "length": shapely.length(lines),
            }
        )
        cuts = cuts.rename(columns={"pair": "row", "pos": "position"})
        parts = pg.split_edges(edges, "source", "target", "length", cuts)
        part_pair, inside = parts["row"].to_numpy(), ~parts["last"].to_numpy()
        geom = gh.line_substrings(
            gpd.GeoSeries(lines[part_pair], crs=df.crs),
            parts["start"].to_numpy(),
            parts["end"].to_numpy(),
            normalized=False,
        ).to_numpy()
        self.new_points.update(
            zip(
                parts["target"][inside].tolist(),
                shapely.get_point(geom[inside], -1),
                strict=True,
            )
        )

        attrs = self.new_attributes(pairs, arcs)
        rows = df.iloc[pairs["last_e"].to_numpy()[part_pair]].copy()
        for col, values in attrs.items():
            rows[col] = pd.array(values, dtype=df[col].dtype)[part_pair]
        rows[sc.source] = pd.array(
            parts["source"].to_numpy(), dtype=df[sc.source].dtype
        )
        rows[sc.target] = pd.array(
            parts["target"].to_numpy(), dtype=df[sc.target].dtype
        )
        rows[self.address_cols("debut") + self.address_cols("fin")] = pd.NA
        # a two way arc is not one carriageway of a dual carriageway road
        if "double_chaussee" in rows:
            rows["double_chaussee"] = pd.arrays.ArrowExtensionArray(
                pa.nulls(len(rows), type=rows["double_chaussee"].dtype.pyarrow_dtype)
            )
        return rows.set_geometry(gpd.GeoSeries(geom, index=rows.index, crs=df.crs))

    def new_attributes(self, pairs: pd.DataFrame, arcs: pd.DataFrame) -> dict:
        """Values of the new arc of each pair that differ from the entry arc at V:
        directions, speed, lanes, width and bike lanes"""
        sc, df = self.schema, self.df
        m = len(pairs)
        a, along = arcs["arc"].to_numpy(), arcs["along"].to_numpy()
        pair, entry = arcs["pair"].to_numpy(), (arcs["side"] == "e").to_numpy()
        out = {}

        # directions: the new arc goes from V; along the walk is from the ring to V
        for col in [sc.dir_vl, sc.dir_transit, sc.dir_velo, sc.dir_pieton]:
            d = df[col].iloc[a]
            na, val = d.isna().to_numpy(), d.fillna(False).to_numpy(bool)
            to_ring = pd.Series(na | (val != along))
            to_v = pd.Series(na | (val == along))
            ring_e = (
                to_ring[entry]
                .groupby(pair[entry])
                .all()
                .reindex(range(m), fill_value=False)
            )
            ring_x = (
                to_ring[~entry]
                .groupby(pair[~entry])
                .all()
                .reindex(range(m), fill_value=False)
            )
            v_e = (
                to_v[entry]
                .groupby(pair[entry])
                .all()
                .reindex(range(m), fill_value=False)
            )
            v_x = (
                to_v[~entry]
                .groupby(pair[~entry])
                .all()
                .reindex(range(m), fill_value=False)
            )
            fwd = (ring_e | ring_x).to_numpy()
            bwd = (v_e | v_x).to_numpy()
            out[col] = pd.array(
                np.where(fwd & ~bwd, True, np.where(bwd & ~fwd, False, None)),
                dtype=df[col].dtype,
            )

        # level of the longest part of the branches
        level = df[sc.position_sol].iloc[a].reset_index(drop=True)
        part = pd.DataFrame({"pair": pair, "level": level, "length": self.length[a]})
        part = part.groupby(["pair", "level"], dropna=False)["length"].sum()
        part = part.reset_index().sort_values("length", kind="stable")
        part = part.drop_duplicates("pair", keep="last").set_index("pair")["level"]
        out[sc.position_sol] = part.reindex(range(m)).to_numpy()

        # lowest speed of the branches
        speed = df[sc.vitesse_vl].iloc[a].reset_index(drop=True)
        out[sc.vitesse_vl] = speed.groupby(pair).min().reindex(range(m)).to_numpy()

        # lanes and width of both arcs at V
        e = pairs["last_e"].to_numpy()
        x = pairs["last_x"].to_numpy()
        for col in ["nombre_de_voies", "largeur_de_chaussee"]:
            if col in df:
                out[col] = (
                    df[col].iloc[e].reset_index(drop=True)
                    + df[col].iloc[x].reset_index(drop=True)
                ).array

        # bike lanes: the right side of each branch in the direction of traffic
        last = arcs.groupby(["pair", "side"])["step"].transform("max") == arcs["step"]
        at_v = arcs.loc[last].set_index(["pair", "side"])["along"]
        w_e = at_v.xs("e", level="side").reindex(range(m)).to_numpy(bool)
        w_x = at_v.xs("x", level="side").reindex(range(m)).to_numpy(bool)
        left, right = "amenagement_cyclable_gauche", "amenagement_cyclable_droit"
        cols = sc.amenagement_cyclable
        if left in cols and right in cols:
            # entry: traffic from V to the ring, against the walk
            t, s = self.lane(e, ~w_e)
            out[cols[right]["type"]], out[cols[right]["sens"]] = t, s
            # exit: traffic from the ring to V, against the new arc
            t, s = self.lane(x, w_x)
            out[cols[left]["type"]] = t
            out[cols[left]["sens"]] = pd.array(s, dtype="boolean") ^ True
        return out

    def lane(self, arcs: np.ndarray, along_traffic: np.ndarray):
        """Bike lane of the right side of arcs in the direction of traffic (the
        left side when the right one has none): type, and True if it goes with
        traffic, False against it, Na both ways"""
        sc, df = self.schema, self.df
        cols = sc.amenagement_cyclable
        sides = {}
        for name in ("amenagement_cyclable_gauche", "amenagement_cyclable_droit"):
            sides[name] = (
                df[cols[name]["type"]].iloc[arcs].to_numpy(dtype=object, na_value=None),
                pd.array(df[cols[name]["sens"]].iloc[arcs], dtype="boolean"),
            )
        g_type, g_sens = sides["amenagement_cyclable_gauche"]
        d_type, d_sens = sides["amenagement_cyclable_droit"]
        # the right side in the direction of traffic is the right side of the
        # geometry when the arc runs along traffic
        on_right = np.asarray(along_traffic, dtype=bool)
        right_type = np.where(on_right, d_type, g_type)
        left_type = np.where(on_right, g_type, d_type)
        right_sens = pd.array(np.where(on_right, d_sens, g_sens), dtype="boolean")
        left_sens = pd.array(np.where(on_right, g_sens, d_sens), dtype="boolean")
        use_right = pd.notna(right_type)
        kind = np.where(use_right, right_type, left_type)
        kind = np.where(pd.isna(kind), None, kind).astype(object)
        s = pd.array(np.where(use_right, right_sens, left_sens), dtype="boolean")
        # sens is along the geometry of the arc: relative to traffic now
        sens = s == pd.array(np.asarray(along_traffic, dtype=bool), dtype="boolean")
        return kind, sens


def _mean_distance(a: np.ndarray, b: np.ndarray, n: int = 20) -> np.ndarray:
    """Mean distance from n points along each line to the other line, both ways"""
    frac = np.linspace(0, 1, n)
    res = np.zeros(len(a))
    for from_, to in ((a, b), (b, a)):
        points = shapely.line_interpolate_point(
            from_[:, None], frac[None, :], normalized=True
        )
        res += shapely.distance(points, to[:, None]).mean(axis=1)
    return res / 2


def _angle(a: np.ndarray, b: np.ndarray, reach: float = 15.0) -> np.ndarray:
    """Angle in degrees between the starts of the lines a and b, in the direction
    of the point reach metres away, or of the middle of a short line"""
    ways = []
    for lines in (a, b):
        far = np.minimum(reach, shapely.length(lines) / 2)
        way = gh.line_vectors(gpd.GeoSeries(lines), end=far)
        ways.append(gh.bearing(way["dx"], way["dy"]))
    return gh.angle_diff(*ways).to_numpy()


def log_roundabouts(
    logger: logging.Logger, c: dict, options: RoundaboutOptions, left: int, step: str
) -> None:
    """Log the counts c of the step, with the number of arcs left,
    under the name step"""
    logger.info(
        "%s: %d pairs of one way branches merged into a two way arc, "
        "of %d found on %d rings (%d triangles, %d junctions); refused: %d "
        "with a one way approach, %d with another road on the ring between "
        "the branches, %d with a branch longer than %g m, %d on another "
        "level, %d with different access, %d farther than %g m apart",
        step,
        c["merged"],
        c["pairs"],
        c["rings"],
        c["triangles"],
        c["junctions"],
        c["refused_approach"],
        c["refused_ring"],
        c["refused_length"],
        options.max_length,
        c["refused_level"],
        c["refused_access"],
        c["refused_gap"],
        options.max_distance,
    )
    logger.info(
        "%s: %d arcs dropped, %d added (%d ring arcs split, %d new "
        "arcs on a ring node), %d paths reconnected to a new arc, %d paths "
        "between two branches dropped, %d arcs left",
        step,
        c["arcs_dropped"],
        c["arcs_added"],
        c["ring_split"],
        c["ring_nodes"],
        c["paths_reconnected"],
        c["path_loops"],
        left,
    )
    if c["dropped_cleabs"]:
        logger.debug(
            "%s: dropped branches, cleabs %s",
            step,
            ", ".join(str(x) for x in c["dropped_cleabs"]),
        )
    if c["loop_cleabs"]:
        logger.debug(
            "%s: paths between two branches dropped, cleabs %s",
            step,
            ", ".join(str(x) for x in c["loop_cleabs"]),
        )
