"""Arcs of the network as arrays, by position, and arcs cut into parts."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import ranks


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


def split_edges(
    source: np.ndarray,
    target: np.ndarray,
    length: np.ndarray,
    edge: np.ndarray,
    position: np.ndarray,
    node: np.ndarray,
    whole: bool = False,
) -> pd.DataFrame:
    """The parts of the edges cut at positions along them.

    source, target and length describe all the edges; edge (number of the edge),
    position (between 0 and its length) and node (id of the node made there)
    describe the cuts, sorted by edge then position. With whole, the edges without
    any cut are kept too, as one part.

    Returns one row by part, by edge then along it: ``edge``, ``rank`` (from 0),
    ``first`` and ``last`` (the part keeps the source, or the target, of the
    edge), ``start`` and ``end`` (positions along the edge), ``source`` and
    ``target``.
    """
    cuts = np.bincount(edge, minlength=len(length))
    split = np.arange(len(length)) if whole else np.flatnonzero(cuts)
    cuts = cuts[split]
    count = cuts + 1
    part = np.repeat(split, count)
    rank = ranks(count)
    first, last = rank == 0, rank == np.repeat(cuts, count)
    start, end = np.zeros(len(part)), length[part].astype("float64")
    start[~first], end[~last] = position, position
    source, target = source[part], target[part]
    source[~first], target[~last] = node, node
    return pd.DataFrame(
        {
            "edge": part,
            "rank": rank,
            "first": first,
            "last": last,
            "start": start,
            "end": end,
            "source": source,
            "target": target,
        }
    )


def split_arcs(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    arcs: Arcs,
    arc: np.ndarray,
    position: np.ndarray,
    node: np.ndarray,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Rows of the parts of the arcs of df cut at positions, with the labels of
    their arcs, and their table (see split_edges). arcs are the arrays of df."""
    parts = split_edges(arcs.src, arcs.tgt, arcs.length, arc, position, node)
    edge = parts["edge"].to_numpy()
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
