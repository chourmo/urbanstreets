"""Widths of the sidewalks, what the carriageway and the lanes leave of the
right-of-way, see Streets.add_sidewalks."""

import copy
import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from urbanstreets.facades import set_linear
from urbanstreets.rightofway import _struct, side_minimum
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.segments import widths_at
from urbanstreets.split import split_linear
from urbanstreets.utils import carriageway_width, linear_rules, longest_value
from urbanstreets.widths import (
    DECIMALS,
    ESTIMATED,
    PLACE_ID,
    STATE_COLUMNS,
    UNIT,
    WIDTH_COLUMNS,
    _add_step,
    stored_widths,
)

logger = logging.getLogger(__name__)

COLUMNS = {1: "trottoir_gauche", -1: "trottoir_droit"}
# widths that the BD TOPO gives by default to 1 and 2 lanes, in metres: not measured
DEFAULTS = {1: 3.0, 2: 4.0}
# narrower sidewalks are none, and a side this close to its minimum is not known
NARROWEST, AT_MINIMUM = 0.3, 0.3
# the axis is not always in the middle of the carriageway, which moves by SHIFT at most
# to leave this width on both sides
USUAL, SHIFT = 1.5, 2.0
# bike lanes shared with the pedestrians
SHARED = ("Mixte", "Voie verte")


@dataclass
class StreetParts:
    """The parts of the streets with a right-of-way where nothing changes.

    ``arc`` is their row in the streets, ``start`` and ``end`` their positions along it
    and ``size`` their length. ``half`` is half the carriageway, ``median`` the distance
    from the axis to its middle, 0 but for one way of a dual carriageway. By side, 1 for
    the left and -1 for the right: ``width`` of the right-of-way, NaN without any,
    ``minimum``, ``edge`` of the carriageway and the ``lanes`` beside it"""

    data: pd.DataFrame
    arc: np.ndarray
    start: np.ndarray
    end: np.ndarray
    size: np.ndarray
    half: np.ndarray
    median: np.ndarray
    width: dict[int, np.ndarray]
    minimum: dict[int, np.ndarray]
    edge: np.ndarray
    lanes: dict[int, pd.DataFrame]

    def beside(self, side: int) -> np.ndarray:
        """Width of all the lanes beside the carriageway on a side"""
        lanes = self.lanes[side]
        return np.bincount(lanes["part"], lanes["width"], len(self.data))

    def free(self, side: int) -> np.ndarray:
        """What the carriageway and the lanes leave of a side"""
        return self.width[side] - self.edge - self.beside(side)


def _lanes_beside(data, half: np.ndarray, width: np.ndarray, lane: str, options):
    """Bike, bus and tram lanes of a side, beside the carriageway and in the
    right-of-way: ``part``, ``code`` in the profiles, ``width``, ``way`` and ``at``, the
    distance to the axis, 0 for a lane painted along the carriageway"""
    bike = _struct(data, f"amenagement_cyclable_{lane}", ["type", "sens", "decalage"])
    bus = _struct(data, f"voie_bus_{lane}", ["sens", "decalage"])
    tram = _struct(data, f"tramway_{lane}", ["voies", "decalage"]).astype("float64")
    place, bus_at = (x["decalage"].astype("float64") for x in (bike, bus))
    size = bike["type"].map(options.bike_widths).astype("float64")
    # without offset, a shared path is the sidewalk itself, a bus lane is one of the
    # carriageway, as a tram among the cars
    shared = bike["type"].isin(SHARED)
    tracks = (tram["voies"] * options.tram_width).where(tram["decalage"] >= half)
    # a path of the BD TOPO is beyond the lanes with an offset
    beyond = place.fillna(np.inf).mask(bike["type"].eq("Bande") & place.isna(), 0)
    lanes = (
        (np.where(shared, "m", "b"), size.mask(shared & place.isna()), bike, beyond),
        ("B", bus_at.notna() * options.bus_width, bus, bus_at),
        ("l", tracks, None, tram["decalage"]),
    )
    tables = []
    for code, wide, source, at in lanes:
        way = None if source is None else source["sens"]
        table = pd.DataFrame({"code": code, "width": wide, "way": way, "at": at})
        kept = (at.le(width) | np.isinf(at)) & wide.gt(0) & ~np.isnan(width)
        tables.append(table[kept].rename_axis("part").reset_index())
    return pd.concat(tables, ignore_index=True)


def street_parts(streets, options) -> StreetParts:
    """Cut the streets where a width or a lane changes, options are
    RightOfWayOptions"""
    stored = stored_widths(streets).parts
    rows = np.unique(stored["arc"].to_numpy(int))
    schema = BDTopoRouteSchema()
    names = {x: y for x, y in schema.adresse.items() if x in streets.data}
    data = split_linear(streets.data.iloc[rows], replace(schema, adresse=names))
    arc = pd.Index(streets.data.index).get_indexer(data["arc"])
    size = data.length.to_numpy()
    sizes = pd.Series(size).groupby(arc)
    end = (sizes.cumsum() / sizes.transform("sum")).to_numpy()
    start = end - size / sizes.transform("sum").to_numpy()
    middle = (start + end) / 2

    parts = copy.copy(streets)
    parts.data = data
    minimum = side_minimum(parts, **options.widths)
    if {"nombre_de_voies", "largeur_de_chaussee"} <= set(data):
        lanes, width = data["nombre_de_voies"], data["largeur_de_chaussee"]
        usual = lanes.astype("float64").map(DEFAULTS) == width.astype("float64")
        data["largeur_de_chaussee"] = width.mask(usual)
    half = carriageway_width(data, options.lane_width) / 2
    dual = _struct(data, "double_chaussee", ["decalage"])["decalage"]
    one_side = minimum[1][1] != minimum[-1][1]
    median = np.where(one_side, dual.astype("float64").fillna(0), 0)
    edge = half + median

    table = stored.rename(columns={"arc": "row"})
    widths, beside = {}, {}
    for side, lane in ((1, "gauche"), (-1, "droit")):
        width, _ = widths_at(table, arc, np.full(len(arc), side), middle)
        # nothing in the junctions
        width[data[WIDTH_COLUMNS[side]].isna().to_numpy(bool)] = np.nan
        widths[side] = width
        beside[side] = _lanes_beside(data, edge, width, lane, options)
    return StreetParts(
        data=data,
        arc=arc,
        start=start.clip(0).round(DECIMALS),
        end=end.round(DECIMALS),
        size=size,
        half=half,
        median=median,
        width=widths,
        minimum={side: x for side, (x, _) in minimum.items()},
        edge=edge,
        lanes=beside,
    )


def closed_to_cars(streets, data) -> np.ndarray:
    """Parts of the streets closed to cars: a shared space"""
    return data[streets.modal_access("vl")].eq(False).fillna(False).to_numpy(bool)


def in_squares(data) -> np.ndarray:
    """Parts of the streets in a square"""
    if PLACE_ID not in data:
        return np.zeros(len(data), dtype=bool)
    return data[PLACE_ID].notna().to_numpy(bool)


def without_sidewalk(data) -> np.ndarray:
    """Parts of the motorways and of the slip roads"""
    roads = np.zeros(len(data), dtype=bool)
    for name, value in (("type_autoroutier", True), ("nature_detaillee", "Bretelle")):
        if name in data:
            roads |= data[name].eq(value).fillna(False).to_numpy(bool)
    return roads


def _median(values: np.ndarray, size: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Median of each group weighted by size, for each row"""
    table = pd.DataFrame({"value": values, "size": size, "group": group})
    table = table.sort_values(["group", "value"])
    sums = table.groupby("group")["size"]
    half = table[sums.cumsum() >= sums.transform("sum") / 2].drop_duplicates("group")
    return half.set_index("group")["value"].reindex(group).to_numpy()


def add_sidewalks(streets, options) -> None:
    """Add the widths of the sidewalks, options are RightOfWayOptions"""
    parts = street_parts(streets, options)
    data, arc, size = parts.data, parts.arc, parts.size
    labels = streets.data.index
    # no sidewalk beside the streets closed to cars, which are one, nor in the squares
    nothing = closed_to_cars(streets, data) | in_squares(data)
    free, known = {}, {}
    for side, width in parts.width.items():
        free[side] = parts.free(side)
        known[side] = ~np.isnan(width) & ~nothing
        estimated = data[STATE_COLUMNS[side]].eq(ESTIMATED).fillna(True).to_numpy(bool)
        known[side] &= ~estimated | (width > parts.minimum[side] + AT_MINIMUM)

    # how far to the left the carriageway is from the axis, the same on a whole street
    left, right = free[1], free[-1]
    both = known[1] & known[-1]
    gap = np.minimum(np.abs(left - right) / 2, USUAL - np.minimum(left, right))
    shift = np.where(both, np.sign(left - right) * np.clip(gap, 0, SHIFT), 0)
    shift = np.where(both, _median(shift, size * both, arc), 0)

    found = {"id": labels[arc], "start": parts.start, "end": parts.end, "size": size}
    found = pd.DataFrame(found)
    roads = without_sidewalk(data)
    rules = {}
    for side, name in COLUMNS.items():
        width = np.where(roads, 0, free[side] - side * shift)
        width = np.where(width < NARROWEST, 0, width)
        width = np.where(known[side], (width * UNIT).round(), np.nan)
        found[name] = pd.array(width, dtype="Float64").astype("uint16[pyarrow]")
        values = longest_value(found, "id", name, "size")
        streets.data[name] = values.reindex(labels).astype("uint16[pyarrow]")
        rules[name] = linear_rules(found, "id", [name], "start", "end")
    set_linear(streets, rules)
    _add_step(streets, "add_sidewalks", None, {})
    logger.info(
        "sidewalks: known on %d sides of %d",
        streets.data[list(COLUMNS.values())].notna().sum().sum(),
        streets.data[list(WIDTH_COLUMNS.values())].notna().sum().sum(),
    )
