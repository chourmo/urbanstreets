"""Strokes: the streets that continue each other, see Streets.strokes."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import shapely


def _end_vectors(geometry: gpd.GeoSeries) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors of the first and last segments of each line, pointing away
    from its source and from its target, in 2D; repeated vertices are skipped"""
    xy = geometry.reset_index(drop=True).get_coordinates()
    coords, line = xy[["x", "y"]].to_numpy(), xy.index.to_numpy()

    # drop a vertex equal to the previous one of the same line
    same = (line[1:] == line[:-1]) & (coords[1:] == coords[:-1]).all(axis=1)
    keep = np.concatenate([[True], ~same])
    coords, line = coords[keep], line[keep]

    first = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
    last = np.r_[first[1:], len(line)] - 1
    if len(first) != len(geometry) or (first == last).any():
        raise ValueError("a line is empty or has a single distinct vertex")

    def unit(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    return (
        unit(coords[first + 1] - coords[first]),
        unit(coords[last - 1] - coords[last]),
    )


def _through_rings(
    df: gpd.GeoDataFrame,
    ring: np.ndarray,
    nodes_from: np.ndarray,
    nodes_to: np.ndarray,
    from_vec: np.ndarray,
    to_vec: np.ndarray,
) -> np.ndarray:
    """Make one node of each roundabout for the strokes: the ends of the
    other arcs on its nodes get this node and the direction from the centre
    of the roundabout to a point of the arc (nodes and vectors changed in
    place). Returns the roundabout of each arc of the rings, -1 else."""
    ra = np.flatnonzero(ring)
    comp = pg.PandasGraph(
        pd.Series(nodes_from[ra]), pd.Series(nodes_to[ra]), directed=False
    ).components()
    ring_of = np.full(len(df), -1)
    ring_of[ra] = comp.reindex(nodes_from[ra]).to_numpy()
    geo = np.asarray(df.geometry.array)
    ends = shapely.get_coordinates(
        np.concatenate([shapely.get_point(geo[ra], 0), shapely.get_point(geo[ra], -1)])
    )
    centre = (
        pd.DataFrame(ends).groupby(np.concatenate([ring_of[ra], ring_of[ra]])).mean()
    )
    length = shapely.length(geo)
    for nodes, vec, at_start in (
        (nodes_from, from_vec, True),
        (nodes_to, to_vec, False),
    ):
        hit = np.flatnonzero(~ring & np.isin(nodes, comp.index))
        if not len(hit):
            continue
        k = comp.reindex(nodes[hit]).to_numpy()
        dist = np.minimum(length[hit], 30.0)
        if not at_start:
            dist = length[hit] - dist
        point = shapely.get_coordinates(shapely.line_interpolate_point(geo[hit], dist))
        v = point - centre.loc[k].to_numpy()
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        vec[hit] = np.where(norm > 0, v / np.maximum(norm, 1e-12), vec[hit])
        # one node per roundabout, apart from the node ids of the network
        nodes[hit] = -1 - k
    return ring_of


def strokes(
    streets,
    angle_threshold: float,
    mask: pd.Series | None,
    roundabouts: bool,
    roundabout_threshold: float,
) -> pd.Series:
    """Stroke of each street, as in COINS"""
    df = streets.data if mask is None else streets.data.loc[mask]
    n = len(df)
    from_vec, to_vec = _end_vectors(df.geometry)
    # car traffic at each end: 1 out of the node, -1 into it, 0 both ways
    dv = df[streets.dir_vl].astype("boolean")
    along = np.where(dv.isna(), 0, np.where(dv.fillna(False), 1, -1))

    nodes_from = df[streets.source].to_numpy(dtype="int64").copy()
    nodes_to = df[streets.target].to_numpy(dtype="int64").copy()
    ring = np.zeros(n, dtype=bool)
    ring_of = np.full(n, -1)
    if roundabouts and "nature_detaillee" in df:
        ring = (
            df["nature_detaillee"].eq("Rond-point").fillna(False).to_numpy(dtype=bool)
        )
    if ring.any():
        ring_of = _through_rings(df, ring, nodes_from, nodes_to, from_vec, to_vec)

    # one row per arc end: arc position, node and unit vector leaving the node
    ends = pd.DataFrame(
        {
            "arc": np.tile(np.arange(n), 2),
            "node": np.concatenate([nodes_from, nodes_to]),
            "x": np.concatenate([from_vec[:, 0], to_vec[:, 0]]),
            "y": np.concatenate([from_vec[:, 1], to_vec[:, 1]]),
            "flow": np.concatenate([along, -along]),
        }
    )
    ends["end"] = np.arange(len(ends))
    ends = ends.loc[~ring[ends["arc"].to_numpy()]]

    # pairs of ends of two different arcs at the same node
    pairs = ends.merge(ends, on="node", suffixes=("", "_other"))
    pairs = pairs.loc[pairs["arc"] != pairs["arc_other"]]
    cos = pairs["x"] * pairs["x_other"] + pairs["y"] * pairs["y_other"]
    pairs["angle"] = np.degrees(np.arccos(cos.clip(-1, 1)))
    # ranked by the cosine, rounded: the same geometry cut at other points
    # gives the same direction up to the precision of the coordinates
    pairs["rank"] = cos.round(9)
    # -1 when cars go in by one arc and out by the other, 1 against them
    pairs["against"] = pairs["flow"] * pairs["flow_other"]

    # best pair of each end: largest angle, then along the cars, then the
    # smallest other end
    best = pairs.sort_values(
        ["end", "rank", "against", "end_other"],
        ascending=[True, True, True, True],
    ).drop_duplicates("end")

    # links: mutual best pairs above the threshold, each pair once
    best_of = pd.Series(best["end_other"].to_numpy(), index=best["end"].to_numpy())
    mutual = best_of.reindex(best["end_other"]).to_numpy() == best["end"].to_numpy()
    # the nodes made by _through_rings are negative
    at_ring = ring.any() & (best["node"] < 0)
    threshold = np.where(at_ring, roundabout_threshold, angle_threshold)
    links = best.loc[
        mutual
        & (best["angle"] > threshold).to_numpy()
        & (best["end"] < best["end_other"]).to_numpy()
    ]

    # strokes: components of the graph of the links, with every arc as a node
    arcs = np.arange(n)
    link_a, link_b = links["arc"].to_numpy(), links["arc_other"].to_numpy()
    if ring.any():
        # the arcs of a roundabout make one stroke
        ring_arcs = np.flatnonzero(ring)
        first = pd.Series(ring_arcs).groupby(ring_of[ring_arcs]).transform("first")
        link_a = np.concatenate([link_a, ring_arcs])
        link_b = np.concatenate([link_b, first.to_numpy()])
    graph = pg.PandasGraph(
        np.concatenate([arcs, link_a]),
        np.concatenate([arcs, link_b]),
    )
    components = graph.components().reindex(arcs).to_numpy()
    return pd.Series(pd.factorize(components)[0], index=df.index, name="stroke")
