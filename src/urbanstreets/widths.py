"""Right-of-way kept in the columns of the streets: widths on both sides of the axis,
and squares, see the methods of Streets with the same names."""

import copy
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely

from urbanstreets.changes import around, shapes_of, streets_to_read, with_joined
from urbanstreets.facades import add_facades, right_of_way_streets, set_linear
from urbanstreets.ground import Ground
from urbanstreets.junctions import JunctionOptions
from urbanstreets.provenance import add_step
from urbanstreets.rightofway import (
    StoredWidths,
    draw_right_of_way,
    draw_stored,
    intervals,
    side_minimum,
    stored_drawing,
)
from urbanstreets.utils import SIDES, linear_rules, longest_value

logger = logging.getLogger(__name__)

WIDTH_COLUMNS = {side: f"emprise_{name}" for side, name in SIDES.items()}
STATE_COLUMNS = {side: f"etat_emprise_{name}" for side, name in SIDES.items()}
# where the widths come from
ESTIMATED, CORRECTED, CHECKED = STATES = ("estimée", "corrigée", "validée")
TEXT = pd.ArrowDtype(pa.string())
PLACE_ID, PLACE_SHAPE = "place_id", "emprise_place"
# widths by metre, and decimals of the positions along the streets
UNIT, DECIMALS = 10, 4
# distance around the streets read again where the others are looked at, in metres
CONTEXT = 50.0


def has_widths(streets) -> bool:
    """Whether the streets have the columns of add_right_of_way"""
    return all(x in streets.data for x in (*WIDTH_COLUMNS.values(), PLACE_SHAPE))


def stored_widths(streets) -> StoredWidths:
    """The columns of add_right_of_way, as tables"""
    if not has_widths(streets):
        raise ValueError("call add_right_of_way before")
    parts = []
    for side, name in WIDTH_COLUMNS.items():
        part = intervals(streets.data, name)
        part = part[part["value"].notna()]
        value = part["value"].astype("float64") / UNIT
        parts.append(part.assign(side=side, value=value))
    parts = pd.concat(parts, ignore_index=True)
    squares = streets.data[PLACE_SHAPE].to_numpy()
    return StoredWidths(parts, squares[~shapely.is_missing(squares)])


def _overlay(base: pd.DataFrame, new: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Parts of the sides with the columns of new where it has a part, and those of
    base elsewhere. Outside of base, the parts of new are left out"""
    keys = ["arc", "side"]
    base, new = (x.astype(dict.fromkeys(keys, "int64")) for x in (base, new))
    ends = [
        x[[*keys, y]].set_axis([*keys, "start"], axis=1)
        for x in (base, new)
        for y in ("start", "end")
    ]
    cuts = pd.concat(ends).drop_duplicates().sort_values([*keys, "start"])
    cuts["stop"] = cuts.groupby(keys)["start"].shift(-1)
    res = cuts[cuts["stop"] - cuts["start"] > 1e-9].sort_values("start")
    for table, suffix in ((base, "_base"), (new, "_new")):
        part = table.sort_values("start").rename(columns={"end": "until"})
        part = part[[*keys, "start", "until", *(x for x in columns if x in table)]]
        found = pd.merge_asof(res[[*keys, "start"]], part, on="start", by=keys)
        inside = found["until"].to_numpy() > res["start"].to_numpy() + 1e-9
        for name in columns:
            if name in table:
                res[name + suffix] = found[name].where(inside).to_numpy()
        res["in" + suffix] = inside
    res = res[res["in_base"]].sort_values([*keys, "start"], ignore_index=True)
    for name in columns:
        value = res.get(f"{name}_base", pd.Series(None, index=res.index, dtype=object))
        if f"{name}_new" in res:
            value = value.where(~res["in_new"], res[f"{name}_new"])
        res[name] = value
    return res.rename(columns={"stop": "end"})[[*keys, "start", "end", *columns]]


def stored_states(streets) -> pd.DataFrame:
    """The parts of stored_widths with their ``state``: estimated, corrected or
    checked"""
    parts = stored_widths(streets).parts
    parts = parts[["arc", "side", "start", "end", "value"]].assign(state=ESTIMATED)
    states = []
    for side, name in STATE_COLUMNS.items():
        if name in streets.data:
            part = intervals(streets.data, name).rename(columns={"value": "state"})
            part = part[part["state"].notna() & (part["state"] != ESTIMATED)]
            states.append(part.assign(side=side))
    states = [x for x in states if len(x)]
    if not states:
        return parts
    return _overlay(parts, pd.concat(states, ignore_index=True), ["value", "state"])


def _estimated_only(streets, name: str) -> None:
    """Refuse the widths corrected by hand, that an estimate would lose"""
    if stored_states(streets)["state"].ne(ESTIMATED).any():
        raise ValueError(
            f"{name} has corrected widths: keep the file of the estimate, before "
            "apply_corrections, and use it here"
        )


def _set_widths(streets, parts: pd.DataFrame) -> None:
    """Write the widths and their states, estimated by default, from the parts of the
    sides sorted along the streets"""
    index = streets.data.index
    if "state" not in parts:
        parts = parts.assign(state=ESTIMATED)
    rules = {}
    for side, name in WIDTH_COLUMNS.items():
        part = parts[parts["side"] == side].sort_values(["arc", "start"])
        part = part.assign(
            id=index.to_numpy()[part["arc"].to_numpy(int)],
            start=part["start"].round(DECIMALS),
            end=part["end"].round(DECIMALS),
            value=(part["value"] * UNIT).round().astype("uint16[pyarrow]"),
        )
        part = part[part["end"] > part["start"]]
        part = part.assign(size=part["end"] - part["start"])
        state = STATE_COLUMNS[side]
        part = part.rename(columns={"value": name, "state": state})
        part[state] = part[state].astype(TEXT)
        for column, kind in ((name, "uint16[pyarrow]"), (state, TEXT)):
            values = longest_value(part, "id", column, "size")
            streets.data[column] = values.reindex(index).astype(kind)
        rules[name] = linear_rules(part, "id", [name], "start", "end")
        # only where it changes, the ends of the junctions are in the widths
        mixed = part.groupby("id")[state].transform("nunique") > 1
        if mixed.any():
            rules[state] = linear_rules(part[mixed], "id", [state], "start", "end")
        else:
            rules[state] = None
    set_linear(streets, rules)


def _set_squares(streets, squares: np.ndarray, measured: np.ndarray) -> None:
    """Write the squares: their id on the arcs on the ground with most of their length
    inside, and their polygon on one of them, or on the closest arc of none"""
    data = streets.data
    lines = shapely.force_2d(data.geometry.to_numpy())
    ids = data["cleabs"] if "cleabs" in data else data.index.to_series()
    ids = ids.convert_dtypes(dtype_backend="pyarrow")
    ground = np.flatnonzero(streets._level().eq(0).to_numpy(bool))
    tree = shapely.STRtree(squares)
    i, j = tree.query(lines[ground], predicate="intersects")
    i = ground[i]
    inside = shapely.length(shapely.intersection(lines[i], squares[j]))
    found = pd.DataFrame({"arc": i, "square": j})[inside > shapely.length(lines[i]) / 2]
    found = found.drop_duplicates("arc")

    # the smallest id of a measured street; the negative ones change with each network
    key = ids.reset_index(drop=True)
    order = pd.DataFrame({"arc": found["arc"], "other": ~measured[found["arc"]]})
    order["id"] = key.iloc[found["arc"]].to_numpy()
    if pd.api.types.is_numeric_dtype(key):
        order["last"] = order["id"] < 0
        order = order.sort_values(["other", "last", "id"])
    else:
        order = order.sort_values(["other", "id"])
    carrier = found.loc[order.index].drop_duplicates("square").set_index("square")
    carrier = carrier["arc"].reindex(range(len(squares)))
    names = carrier.dropna().astype(int)
    place = found["square"].map(key.iloc[names].set_axis(names.index))
    place.index = data.index[found["arc"]]
    data[PLACE_ID] = place.reindex(data.index).astype(ids.dtype)

    # the squares without a street
    free = np.setdiff1d(ground, found["arc"])
    for square in np.flatnonzero(carrier.isna()):
        nearest = free[np.argmin(shapely.distance(lines[free], squares[square]))]
        carrier[square] = nearest
        free = free[free != nearest]
    shapes = np.full(len(data), None, dtype=object)
    shapes[carrier.to_numpy(int)] = squares
    data[PLACE_SHAPE] = gpd.GeoSeries(shapes, index=data.index, crs=data.crs)


def _bridges(streets, measured: np.ndarray, **widths) -> pd.DataFrame:
    """Parts of the sides of the bridges, at their minimum"""
    high = measured & streets._level().gt(0).to_numpy(bool)
    parts = []
    for side, (mini, own) in side_minimum(streets, **widths).items():
        arc = np.flatnonzero(high & own)
        part = {"arc": arc, "side": side, "start": 0.0, "end": 1.0, "value": mini[arc]}
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def _add_step(streets, name: str, ground: Ground | None) -> None:
    images = 0 if ground is None else len(ground.images)
    values = {"images": images}
    if ground is not None and ground.land is not None:
        values["private"] = len(ground.land.caster)
    streets.attrs = add_step(streets.attrs, name, values)


def add_right_of_way(
    streets,
    obstacles: gpd.GeoDataFrame,
    places: gpd.GeoDataFrame | None,
    ground: Ground | None,
    gap: float,
    opening: float,
    junctions: JunctionOptions | None,
    **widths,
) -> None:
    """Add the widths of the right-of-way and the squares"""
    measured = streets
    if "recul_debut" not in streets.data:
        # the facades are not kept
        measured = copy.copy(streets)
        measured.data = streets.data.copy()
        options = {"step": 5.0, "length": 30.0, "window": 5, "resolution": 1.0}
        options |= {"margin": 5.0, "setback_margin": 5.0, "service_roads": False}
        add_facades(measured, obstacles, places, **options)
    polygons, drawing = draw_right_of_way(
        measured,
        places,
        True,
        obstacles,
        gap,
        opening,
        junctions,
        ground,
        steps=True,
        **widths,
    )
    kept = measured.data["recul_debut"].notna().to_numpy(bool)
    parts = [drawing.widths, _bridges(streets, kept, **widths)]
    _set_widths(streets, pd.concat(parts, ignore_index=True))
    squares = polygons.geometry[polygons["emprise"].eq("place")].to_numpy()
    _set_squares(streets, squares, kept)
    _add_step(streets, "add_right_of_way", ground)
    logger.info(
        "right of way: widths of %d streets, %d squares",
        streets.data[list(WIDTH_COLUMNS.values())].notna().any(axis=1).sum(),
        len(squares),
    )


def _refined_parts(
    streets,
    stored: StoredWidths,
    ground: Ground,
    junctions: JunctionOptions | None,
    previous: tuple,
    changed: gpd.GeoSeries | gpd.GeoDataFrame | None,
    **widths,
) -> pd.DataFrame:
    """Parts of the sides read in the images, and those of previous for the streets
    that did not change"""
    before, refined = previous
    for other in previous:
        _estimated_only(other, "previous")
    if len(before.data) != len(refined.data) or not before.data.index.equals(
        refined.data.index
    ):
        raise ValueError("previous must be the same streets before and after")
    for other in previous:
        if other.data.crs != streets.data.crs:
            raise ValueError("previous and streets must have the same CRS")
    shapes = shapes_of(changed, streets.data.crs)
    read, match = streets_to_read(
        *(streets, stored, before, stored_widths(before), shapes, ground.reach),
        **widths,
    )
    read = with_joined(streets, stored, read)
    # what is around them bounds them, the other streets are left out
    part, near = copy.copy(streets), around(streets, read, CONTEXT)
    part.data = streets.data[near]
    row = np.cumsum(near) - 1
    mine = stored.parts[near[stored.parts["arc"].to_numpy(int)]]
    mine = mine.assign(arc=row[mine["arc"].to_numpy(int)])
    mine = StoredWidths(mine.reset_index(drop=True), stored.squares)
    new = stored.parts.iloc[:0]
    if read.any():
        drawing = stored_drawing(
            *(part, mine, junctions, ground, read[near]),
            measured=right_of_way_streets(streets)[near],
            drawn_all=False,
            **widths,
        )
        new = drawing.widths
        new = new.assign(arc=np.flatnonzero(near)[new["arc"].to_numpy(int)])
        new = new[read[new["arc"].to_numpy(int)]]
    old = stored_widths(refined).parts
    rows = np.full(len(before.data), -1)
    same = np.flatnonzero(~read)
    rows[match[same]] = same
    old = old.assign(arc=rows[old["arc"].to_numpy(int)])
    logger.info("right of way: images read for %d streets of %d", read.sum(), len(read))
    return pd.concat([new, old[old["arc"] >= 0]], ignore_index=True)


def refine_right_of_way(
    streets,
    ground: Ground,
    junctions: JunctionOptions | None,
    previous: tuple | None = None,
    changed: gpd.GeoSeries | gpd.GeoDataFrame | None = None,
    **widths,
) -> None:
    """Replace the widths by those read in the images"""
    stored = stored_widths(streets)
    _estimated_only(streets, "the network")
    if previous is None:
        drawing = stored_drawing(
            streets, stored, junctions, ground, drawn_all=False, **widths
        )
        parts = drawing.widths
    else:
        parts = _refined_parts(
            streets, stored, ground, junctions, previous, changed, **widths
        )
    # the bridges, and the roundabouts without image
    arcs = stored.parts["arc"]
    parts = pd.concat([parts, stored.parts[~arcs.isin(parts["arc"])]])
    _set_widths(streets, parts)
    _add_step(streets, "refine_right_of_way", ground)


def stored_right_of_way(
    streets, junctions: JunctionOptions | None, **widths
) -> gpd.GeoDataFrame:
    """Polygons of the stored right-of-way"""
    return draw_stored(streets, stored_widths(streets), junctions, **widths)


def stored_ground_area(streets, ground: Ground, **options) -> None:
    """Read the images of ground from the stored right-of-way, without changing it"""
    stored = stored_widths(streets)
    stored_drawing(streets, stored, ground=ground, drawn_all=False, **options)
