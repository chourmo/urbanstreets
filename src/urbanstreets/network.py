"""Arcs of the network as arrays, by position, and arcs cut into parts."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import shapely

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
