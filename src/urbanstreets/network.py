"""Arcs of the network as arrays, by position, and arcs cut into parts."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import shapely

from urbanstreets import geometry
from urbanstreets.schema import BDTopoRouteSchema


class Arcs:
    """Geometry, length and ends of the arcs, by position"""

    def __init__(self, df: gpd.GeoDataFrame, schema: BDTopoRouteSchema):
        # a numpy array: shapely functions on the geopandas array go through pandas
        self.geo = np.asarray(df.geometry.array)
        # GEOS measures lengths, distances and positions in 2D: no copy in 2D
        self.length = shapely.length(self.geo)
        self.src = df[schema.source].to_numpy(dtype="int64")
        self.tgt = df[schema.target].to_numpy(dtype="int64")
        self._ends = None

    def __len__(self) -> int:
        return len(self.geo)

    def __repr__(self) -> str:
        return f"<{type(self).__name__}: {len(self)} arcs>"

    @property
    def next_id(self) -> int:
        """The first free node id"""
        return int(max(self.src.max(), self.tgt.max())) + 1

    def node_points(self, nodes) -> np.ndarray:
        """Points of nodes, with Z when their arcs have it: the start of the first
        arc leaving each one, else the end of the first arc reaching it"""
        nodes = np.asarray(nodes)
        if self._ends is None:
            both = np.concatenate([self.src, self.tgt])
            self._ends = np.unique(both, return_index=True)
        ids, first = self._ends
        at = np.minimum(np.searchsorted(ids, nodes), len(ids) - 1)
        if (ids[at] != nodes).any():
            raise KeyError("nodes out of the network")
        arc, reached = first[at] % len(self), first[at] >= len(self)
        return shapely.get_point(self.geo[arc], np.where(reached, -1, 0))


def split_arcs(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    arcs: Arcs,
    arc: np.ndarray,
    position: np.ndarray,
    node: np.ndarray,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Rows of the parts of the arcs of df cut at positions, with the labels of
    their arcs, and their table from pandasgraph.split_edges. arcs are the arrays of
    df."""
    edges = pd.DataFrame(
        {"source": arcs.src, "target": arcs.tgt, "length": arcs.length}
    )
    cuts = pd.DataFrame({"row": arc, "position": position, "node": node})
    parts = pg.split_edges(edges, "source", "target", "length", cuts, dropna=True)
    edge = parts["row"].to_numpy()
    geometry = gh.line_substrings(
        gpd.GeoSeries(arcs.geo[edge], crs=df.crs),
        parts["start"].to_numpy(),
        parts["end"].to_numpy(),
        normalized=False,
    ).to_numpy()
    rows = df.iloc[edge].copy()
    for name in ("source", "target"):
        column = getattr(schema, name)
        rows[column] = pd.array(parts[name].to_numpy(), dtype=df[column].dtype)
    rows = rows.set_geometry(gpd.GeoSeries(geometry, index=rows.index, crs=df.crs))
    # addresses are known at the ends of the original arc only
    for end, kept in (("debut", "first"), ("fin", "last")):
        columns = [c for c in df.columns if c.startswith(f"borne_{end}_")]
        rows.loc[~parts[kept].to_numpy(), columns] = pd.NA
    return rows, parts


def arcs_around(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, core: np.ndarray, distance: float
) -> np.ndarray:
    """Mask of the part of the network that a step needs to change the arcs of core
    (a mask): the arcs within distance of them, and those that meet their nodes, see
    arcs_meeting"""
    around = arcs_meeting(df, schema, core)
    arcs = Arcs(df, schema)
    left = np.flatnonzero(~around)
    tree = shapely.STRtree(arcs.geo[core])
    around[left] = geometry.near(arcs.geo[left], tree, distance)
    return around


def arcs_meeting(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, core: np.ndarray
) -> np.ndarray:
    """Mask of the arcs of core (a mask) and of those that meet their nodes. With the
    last row, and the largest node and label: a step on this part numbers its new nodes
    and rows after them, as on the whole network, see replace_part"""
    src = df[schema.source].to_numpy(dtype="int64")
    tgt = df[schema.target].to_numpy(dtype="int64")
    if df.empty:
        return core.copy()
    nodes = np.unique(np.r_[src[core], tgt[core]])
    meeting = np.isin(src, nodes) | np.isin(tgt, nodes)
    meeting[[src.argmax(), tgt.argmax(), df.index.argmax(), -1]] = True
    return meeting


def outside_links(
    df: gpd.GeoDataFrame, schema: BDTopoRouteSchema, part: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of nodes of a part of the network (a mask) joined by the arcs outside it:
    with them, the part has the same connected components as the whole network"""
    src = df[schema.source].to_numpy(dtype="int64")
    tgt = df[schema.target].to_numpy(dtype="int64")
    if part.all():
        return src[:0], tgt[:0]
    outside = pg.PandasGraph(
        pd.Series(src[~part]), pd.Series(tgt[~part]), directed=False
    ).components()
    border = outside[outside.index.isin(np.r_[src[part], tgt[part]])]
    # each node with the first one of its component
    first = border.index.to_series().groupby(border.to_numpy()).transform("first")
    return border.index.to_numpy(dtype="int64"), first.to_numpy(dtype="int64")


def replace_part(
    df: gpd.GeoDataFrame, part: np.ndarray, changed: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """The network df with a part (a mask) replaced by its rows after a step, in the
    order of the step on the whole network: the rows kept at their place, then the
    rows added at the end"""
    rows = df.index.get_indexer(changed.index)
    # the rows kept come first, in the order of df
    kept = np.logical_and.accumulate(np.r_[True, rows[1:] > rows[:-1]] & (rows >= 0))
    left = np.flatnonzero(~part)
    place = np.r_[left, np.where(kept, rows, len(df))]
    row = np.r_[left, len(df) + np.arange(len(changed))]
    # the whole df: faster than to take its rows twice
    return pd.concat([df, changed]).iloc[row[np.argsort(place, kind="stable")]]
