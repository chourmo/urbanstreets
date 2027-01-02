"""Railways of the BD TOPO as arcs of the network, cut at their stations."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import shapely

from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.thresholds import CUT_SNAP

# a station is on the tracks of its mode at most at this distance of its polygon
STATION_DISTANCE = 30.0

TEXT = pd.ArrowDtype(pa.string())


def is_railway(data: pd.DataFrame, schema: BDTopoRouteSchema) -> np.ndarray:
    """True for the railways, with the natures of the BD TOPO or of the network"""
    if "nature" not in data:
        return np.zeros(len(data), dtype=bool)
    natures = [*schema.rail_natures, schema.ferroviaire]
    return data["nature"].isin(natures).to_numpy(dtype=bool, na_value=False)


def _station_cuts(
    lines: gpd.GeoSeries,
    kinds: np.ndarray,
    stations: gpd.GeoDataFrame,
    distance: float,
) -> pd.DataFrame:
    """Position of the stations along the lines of their kind: one row by station
    and line, with ``row``, ``position``, ``at`` (0 or 1 at an end of the line, 0.5
    inside it) and ``gare``"""
    geoms = lines.to_numpy()
    zones = stations.geometry.to_numpy()
    zone, row = shapely.STRtree(geoms).query(
        zones, predicate="dwithin", distance=distance
    )
    same = kinds[row] == stations["kind"].to_numpy(object)[zone]
    zone, row = zone[same], row[same]
    length = shapely.length(geoms[row])
    position = shapely.line_locate_point(geoms[row], shapely.centroid(zones[zone]))
    at = np.where(position < CUT_SNAP, 0.0, 0.5)
    at[(length - position < CUT_SNAP) & (length - position < position)] = 1.0
    # an end next to a cut of the same station is not the station
    nodes = np.stack([x.to_numpy("int64") for x in pg.topology(lines)])
    inside = at == 0.5
    near = pd.MultiIndex.from_arrays(
        [np.tile(zone[inside], 2), nodes[:, row[inside]].ravel()]
    )
    end = pd.MultiIndex.from_arrays([zone, nodes[(at == 1).astype(int), row]])
    keep = inside | ~end.isin(near)
    names = stations["gare"].to_numpy(object)[zone]
    res = pd.DataFrame({"row": row, "position": position, "at": at, "gare": names})
    return res[keep].sort_values(["row", "position"], ignore_index=True)


def cut_at_stations(
    data: gpd.GeoDataFrame,
    kinds: np.ndarray,
    stations: gpd.GeoDataFrame,
    distance: float = STATION_DISTANCE,
) -> gpd.GeoDataFrame:
    """Cut the railways where they meet the stations of their kind.

    BD TOPO has no node there: without a cut, a station is in the middle of an arc.

    Parameters
    ----------
    data : geopandas.GeoDataFrame
        The railways.
    kinds : numpy.ndarray
        Kind of each railway, compared to the one of the stations.
    stations : geopandas.GeoDataFrame
        Stations, with their ``kind`` and name (``gare``).
    distance : float, default 30
        Farthest station from the railways, in metres.

    Returns
    -------
    geopandas.GeoDataFrame
        The railways, with the name of the station at their first and last points,
        ``gare_debut`` and ``gare_fin``, NA without station.
    """
    data = data.reset_index(drop=True)
    cuts = _station_cuts(data.geometry, kinds, stations, distance)
    inside = cuts[cuts["at"] == 0.5].drop_duplicates(["row", "position"])
    parts = gh.split_lines(data.geometry, inside["row"], inside["position"])
    line = parts["line"].to_numpy("int64")

    whole = np.setdiff1d(np.arange(len(data)), line)
    rows = np.r_[whole, line]
    geometry = np.r_[data.geometry.to_numpy()[whole], parts.geometry.to_numpy()]
    res = data.iloc[rows].set_geometry(gpd.GeoSeries(geometry, rows, crs=data.crs))

    # a part starts at the cut of its start, and ends at the cut of its end
    length = data.length.to_numpy()
    start = np.r_[np.zeros(len(whole)), parts["start"].to_numpy(float)]
    end = np.r_[length[whole], parts["end"].to_numpy(float)]
    cuts["position"] = np.select(
        [cuts["at"] == 0, cuts["at"] == 1], [0.0, length[cuts["row"]]], cuts["position"]
    )
    names = cuts.drop_duplicates(["row", "position"])
    names = names.set_index(["row", "position"])["gare"]
    for column, position in (("gare_debut", start), ("gare_fin", end)):
        found = names.reindex(pd.MultiIndex.from_arrays([rows, position]))
        res[column] = pd.array(found.to_numpy(object), dtype=TEXT)
    return res.sort_index(kind="stable").reset_index(drop=True)


def network_railways(
    rail: gpd.GeoDataFrame, streets: gpd.GeoDataFrame, schema: BDTopoRouteSchema
) -> gpd.GeoDataFrame:
    """The railways of the parser with the columns of the filtered streets: open to
    transit both ways, but for the service tracks, and closed to the other modes"""
    rail = rail.copy()
    rail[schema.nature_detaillee] = rail["nature"].map(schema.rail_natures)
    transit = rail["nature"].ne(schema.rail_service)
    rail["nature"] = schema.ferroviaire
    for access in (schema.acces_vl, schema.acces_velo, schema.acces_pieton):
        rail[access] = False
    rail[schema.acces_transit] = transit
    # the steps of the streets add nodes, numbered after the last one of the streets
    ends = [schema.source, schema.target]
    if len(streets):
        rail[ends] += streets[ends].max().max() + 1 - rail[ends].min().min()
    for column, kind in streets.dtypes.items():
        if column not in rail:
            rail[column] = pd.array([pd.NA] * len(rail), dtype=kind)
        elif column != streets.geometry.name:
            rail[column] = rail[column].astype(kind)
    return rail[streets.columns]
