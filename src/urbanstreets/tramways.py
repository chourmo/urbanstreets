"""Trams that run along a street, described on the street.

The tram stays an arc of its own, see urbanstreets.railways: the street only gets its
number of tracks and its distance, to share the width of the street.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.split import _find, _flat_rules
from urbanstreets.thresholds import CUT_SNAP, MIN_LENGTH
from urbanstreets.utils import linear_rules, longest_rows, to_arrow

# points of a tram compared to the streets every STEP meters
STEP = 5.0
# width of a track with its share of the platform, in meters
TRAM_WIDTH = 3.0

FIELDS = {"voies": "int16[pyarrow]", "decalage": "float64[pyarrow]"}
TRAM_TYPE = pa.struct([("voies", pa.int16()), ("decalage", pa.float64())])


@dataclass(frozen=True)
class TramwayOptions:
    """Thresholds of the trams described on the streets.

    Parameters
    ----------
    max_distance : float, default 20
        Farthest street from a tram, in metres: the nearest one gets it.
    max_angle : float, default 20
        Largest angle between a tram and its street, in degrees.
    min_length : float, default 20
        Shortest part of a tram along a street, in metres. Gaps up to this length do
        not cut a part.
    middle : float, default 1.5
        A tram closer than this to the axis of the street is in its middle, in metres:
        it does not change side.
    """

    max_distance: float = 20.0
    max_angle: float = 20.0
    min_length: float = MIN_LENGTH
    middle: float = 1.5


def _directions(lines: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Unit vector of each line around its position"""
    length = shapely.length(lines)
    ends = [
        shapely.get_coordinates(shapely.line_interpolate_point(lines, x))
        for x in (np.maximum(position - 3, 0), np.minimum(position + 3, length))
    ]
    vector = ends[1] - ends[0]
    return vector / np.maximum(np.hypot(*vector.T), 1e-9)[:, None]


def _levels(
    data: gpd.GeoDataFrame, schema: BDTopoRouteSchema, row: np.ndarray, at: np.ndarray
) -> np.ndarray:
    """Level above the ground of points: rows of their arcs in data, and positions along
    them from 0 to 1. A tram may leave a tunnel in the middle of its arc"""
    column = schema.position_sol
    level = data[column].astype("float64").fillna(0).to_numpy(float)[row]
    if schema.lineaire not in data:
        return level
    arcs, arc = np.unique(row, return_inverse=True)
    linear = to_arrow(data[schema.lineaire].iloc[arcs])
    if not pa.types.is_struct(linear.type) or linear.type.get_field_index(column) < 0:
        return level
    rules = pc.struct_field(linear, column)
    rule_row, start, end, flat = _flat_rules(rules, schema.rule_between)
    found = _find(rule_row, start, end, arc, at)
    values = flat.field(schema.rule_value).take(pa.array(found, mask=found < 0))
    values = values.cast(pa.float64()).fill_null(0).to_numpy(zero_copy_only=False)
    # without a rule at a point of an arc with rules, the level is unknown: the ground
    return np.where(np.isin(arc, rule_row), values, level)


def _facing(
    data: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    tram_rows: np.ndarray,
    road_rows: np.ndarray,
    footway: np.ndarray,
    options: TramwayOptions,
) -> pd.DataFrame:
    """Points of the trams along their nearest parallel road: ``tram``, ``rank`` of the
    point, ``road``, ``position`` on the road and ``offset``, positive on its left. The
    two arcs of a dual carriageway share their geometry: a point is on both. The
    footways are only for the points without any other road"""
    lines = shapely.force_2d(data.geometry.to_numpy())
    trams, roads = lines[tram_rows], lines[road_rows]
    length = shapely.length(trams)
    count = np.maximum(np.round(length / STEP).astype(int), 1)
    tram = np.repeat(np.arange(len(trams)), count)
    rank = np.arange(len(tram)) - np.repeat(np.cumsum(count) - count, count)
    along = (rank + 0.5) * (length / count)[tram]
    points = shapely.line_interpolate_point(trams[tram], along)
    direction = _directions(trams[tram], along)

    at, road = shapely.STRtree(roads).query(
        points, predicate="dwithin", distance=options.max_distance
    )
    position = shapely.line_locate_point(roads[road], points[at])
    part = position / shapely.length(roads[road])
    level = _levels(data, schema, tram_rows[tram], along / length[tram])
    same = level[at] == _levels(data, schema, road_rows[road], part)
    at, road, position = at[same], road[same], position[same]
    way = _directions(roads[road], position)
    cross = way[:, 0] * direction[at, 1] - way[:, 1] * direction[at, 0]
    foot = shapely.line_interpolate_point(roads[road], position)
    gap = shapely.get_coordinates(points[at]) - shapely.get_coordinates(foot)
    offset = way[:, 0] * gap[:, 1] - way[:, 1] * gap[:, 0]
    # a point beyond the end of the road is not along it
    beside = np.abs(np.hypot(*gap.T) - np.abs(offset)) < 1
    res = pd.DataFrame(
        {"point": at, "road": road, "position": position, "offset": offset}
    ).assign(foot=footway[road])
    res = res[beside & (np.abs(cross) < np.sin(np.radians(options.max_angle)))]
    res = res[res["foot"] == res.groupby("point")["foot"].transform("min")]
    distance = res["offset"].abs()
    nearest = distance.groupby(res["point"]).transform("min")
    res = res[distance <= nearest + 1e-6]
    return res.assign(tram=tram[res["point"]], rank=rank[res["point"]])


def _runs(
    found: pd.DataFrame, length: np.ndarray, options: TramwayOptions
) -> pd.DataFrame:
    """Parts of the roads along a tram: ``road``, ``tram``, ``start`` and ``end`` in
    meters, and ``offset``"""
    found = found.sort_values(["road", "tram", "rank"], ignore_index=True)
    keys = found[["road", "tram"]].diff().ne(0).any(axis=1)
    # short gaps, as a junction or a small bridge, do not cut a run
    run = (keys | found["rank"].diff().gt(1 + options.min_length / STEP)).cumsum()
    place = found["position"].groupby(run)
    size = place.transform("max") - place.transform("min") + STEP
    road_length = length[found["road"]]
    keep = (size >= options.min_length) | (size >= 0.8 * road_length)
    found, run = found[keep], run[keep]

    # a part for each side, the tram may cross the road
    side = np.where(found["offset"].abs() < options.middle, 0, np.sign(found["offset"]))
    part = (run.diff().ne(0) | pd.Series(side, found.index).diff().ne(0)).cumsum()
    res = found.groupby(part).agg(
        road=("road", "first"),
        tram=("tram", "first"),
        start=("position", "min"),
        end=("position", "max"),
        offset=("offset", "median"),
    )
    total = length[res["road"]]
    res["start"] = (res["start"] - STEP / 2).where(res["start"] > CUT_SNAP, 0.0)
    res["end"] = (res["end"] + STEP / 2).where(res["end"] < total - CUT_SNAP, total)
    return res.reset_index(drop=True)


def _without_overlap(parts: pd.DataFrame) -> pd.DataFrame:
    """Parts of a side of a road (``id``) cut where they overlap, as two single tracks
    do: their tracks are added, and their offsets averaged"""
    edges = pd.concat(
        [parts[["id", x]].set_axis(["id", "at"], axis=1) for x in ("start", "end")]
    )
    edges = edges.drop_duplicates().sort_values(["id", "at"])
    edges["next"] = edges.groupby("id")["at"].shift(-1)
    pieces = edges.dropna().merge(parts, on="id")
    middle = (pieces["at"] + pieces["next"]) / 2
    pieces = pieces[(pieces["start"] < middle) & (middle < pieces["end"])]
    pieces = pieces.assign(moment=pieces["offset"] * pieces["voies"])
    res = pieces.groupby(["id", "at", "next"], as_index=False).agg(
        voies=("voies", "sum"), moment=("moment", "sum")
    )
    res["decalage"] = (res["moment"] / res["voies"]).round(1)
    res = res.rename(columns={"at": "start", "next": "end"})
    return res[["id", "start", "end", "voies", "decalage"]]


def tram_lanes(
    data: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema,
    options: TramwayOptions | None = None,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """Trams along the streets, for each side.

    Parameters
    ----------
    data : geopandas.GeoDataFrame
        The network, with the railways.
    schema : BDTopoRouteSchema
        Names and values of the columns.
    options : TramwayOptions, optional
        Thresholds.

    Returns
    -------
    tuple of dict
        By column (``tramway_gauche``, ``tramway_droit``): the {voies, decalage} of the
        longest part of each arc, and the rules of the arcs where they change.
    """
    options = options or TramwayOptions()
    nature, kind = data["nature"], data[schema.nature_detaillee]
    tram = nature.eq(schema.ferroviaire) & kind.eq("Tramway")
    trams = np.flatnonzero(tram.fillna(False).to_numpy(bool))
    # BD TOPO draws the pedestrian streets as footways, with the name of the street
    stairs = kind.eq("Escalier").fillna(False)
    footway = nature.eq("Sentier").fillna(False) & data["nom_voie"].notna() & ~stairs
    footway = footway.to_numpy(bool)
    street = nature.eq("Route").fillna(False).to_numpy(bool)
    roads = np.flatnonzero(street | footway)
    found = _facing(data, schema, trams, roads, footway[roads], options)
    length = shapely.length(data.geometry.to_numpy()[roads])
    parts = _runs(found, length, options)
    tracks = data["nombre_de_voies"].iloc[trams].astype("float64").fillna(1)
    parts["voies"] = tracks.to_numpy(float).clip(1)[parts["tram"]].astype(int)
    parts["id"] = parts["road"]

    lanes, rules = {}, {}
    for name, left in ((schema.tramway[0], True), (schema.tramway[1], False)):
        side = parts[(parts["offset"] >= 0) == left]
        side = _without_overlap(side.assign(offset=side["offset"].abs()))
        row = side["id"].to_numpy(int)
        side["start"] = (side["start"] / length[row]).round(4)
        side["end"] = (side["end"] / length[row]).round(4)
        side["size"] = side["end"] - side["start"]
        side["id"] = data.index.to_numpy()[roads[row]]
        side = side[side["size"] > 0].astype(FIELDS).reset_index(drop=True)
        main = longest_rows(side, "id", list(FIELDS), "size")
        values = pa.StructArray.from_arrays(
            [to_arrow(side[x].iloc[main.to_numpy()]) for x in FIELDS], list(FIELDS)
        )
        lanes[name] = pd.Series(
            pd.arrays.ArrowExtensionArray(values.cast(TRAM_TYPE)), index=main.index
        ).reindex(data.index)
        rules[name] = linear_rules(
            side,
            "id",
            list(FIELDS),
            "start",
            "end",
            value_key=schema.rule_value,
            between_key=schema.rule_between,
        )
    return lanes, rules


def no_lanes(index: pd.Index) -> pd.Series:
    """Column of streets without tram"""
    return pd.Series([pd.NA] * len(index), index, dtype=pd.ArrowDtype(TRAM_TYPE))
