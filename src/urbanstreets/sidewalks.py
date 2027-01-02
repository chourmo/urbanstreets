"""Widths of the sidewalks, what the carriageway and the lanes leave of the
right-of-way, see Streets.add_sidewalks."""

import copy
import logging
from dataclasses import replace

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


def _lanes_beside(data, half: np.ndarray, width: np.ndarray, lane: str, options):
    """Width of the bike, bus and tram lanes of a side, beside the carriageway and in
    the right-of-way"""
    bike = _struct(data, f"amenagement_cyclable_{lane}", ["type", "decalage"])
    bus = _struct(data, f"voie_bus_{lane}", ["decalage"])["decalage"].astype("float64")
    tram = _struct(data, f"tramway_{lane}", ["voies", "decalage"]).astype("float64")
    place = bike["decalage"].astype("float64")
    size = bike["type"].map(options.bike_widths).astype("float64")
    # without offset, a shared path is the sidewalk itself, a bus lane is one of the
    # carriageway, as a tram among the cars
    shared = bike["type"].isin(["Mixte", "Voie verte"]) & place.isna()
    tracks = (tram["voies"] * options.tram_width).where(tram["decalage"] >= half)
    lanes = (
        (size.mask(shared), place.fillna(0)),
        (bus.notna() * options.bus_width, bus),
        (tracks, tram["decalage"]),
    )
    return sum(x.where(y <= width, 0).fillna(0).to_numpy(float) for x, y in lanes)


def _median(values: np.ndarray, size: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Median of each group weighted by size, for each row"""
    table = pd.DataFrame({"value": values, "size": size, "group": group})
    table = table.sort_values(["group", "value"])
    sums = table.groupby("group")["size"]
    half = table[sums.cumsum() >= sums.transform("sum") / 2].drop_duplicates("group")
    return half.set_index("group")["value"].reindex(group).to_numpy()


def add_sidewalks(streets, options) -> None:
    """Add the widths of the sidewalks, options are RightOfWayOptions"""
    stored = stored_widths(streets).parts
    rows = np.unique(stored["arc"].to_numpy(int))
    labels = streets.data.index
    # the parts of the streets where nothing changes
    schema = BDTopoRouteSchema()
    names = {x: y for x, y in schema.adresse.items() if x in streets.data}
    data = split_linear(streets.data.iloc[rows], replace(schema, adresse=names))
    arc = pd.Index(labels).get_indexer(data["arc"])
    size = data.length.to_numpy()
    sizes = pd.Series(size).groupby(arc)
    end = sizes.cumsum() / sizes.transform("sum")
    start = end - size / sizes.transform("sum")
    middle = ((start + end) / 2).to_numpy()
    start, end = start.clip(0).round(DECIMALS), end.round(DECIMALS)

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
    edge = half + np.where(one_side, dual.astype("float64").fillna(0), 0)

    # no sidewalk beside the streets closed to cars, which are one, nor in the squares
    nothing = data[streets.modal_access("vl")].eq(False).fillna(False).to_numpy(bool)
    if PLACE_ID in data:
        nothing |= data[PLACE_ID].notna().to_numpy(bool)
    free, known = {}, {}
    table = stored.rename(columns={"arc": "row"})
    for side, lane in ((1, "gauche"), (-1, "droit")):
        width, _ = widths_at(table, arc, np.full(len(arc), side), middle)
        free[side] = width - edge - _lanes_beside(data, edge, width, lane, options)
        known[side] = data[WIDTH_COLUMNS[side]].notna().to_numpy(bool) & ~nothing
        estimated = data[STATE_COLUMNS[side]].eq(ESTIMATED).fillna(True).to_numpy(bool)
        known[side] &= ~estimated | (width > minimum[side][0] + AT_MINIMUM)

    # how far to the left the carriageway is from the axis, the same on a whole street
    left, right = free[1], free[-1]
    both = known[1] & known[-1]
    gap = np.minimum(np.abs(left - right) / 2, USUAL - np.minimum(left, right))
    shift = np.where(both, np.sign(left - right) * np.clip(gap, 0, SHIFT), 0)
    shift = np.where(both, _median(shift, size * both, arc), 0)

    found = pd.DataFrame({"id": labels[arc], "start": start, "end": end, "size": size})
    roads = np.zeros(len(data), dtype=bool)
    for name, value in (("type_autoroutier", True), ("nature_detaillee", "Bretelle")):
        if name in data:
            roads |= data[name].eq(value).fillna(False).to_numpy(bool)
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
