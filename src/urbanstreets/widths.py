"""Right-of-way kept in the columns of the streets: widths on both sides of the axis,
and squares, see the methods of Streets with the same names."""

import copy
import logging

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely

from urbanstreets.blocks import open_blocks, settled_streets
from urbanstreets.changes import around, shapes_of, streets_to_read, with_joined
from urbanstreets.facades import right_of_way_streets, set_linear
from urbanstreets.geometry import CRUMB, without
from urbanstreets.ground import Ground
from urbanstreets.junctions import JunctionOptions
from urbanstreets.provenance import add_step
from urbanstreets.rightofway import (
    StoredWidths,
    draw_right_of_way,
    draw_stored,
    intervals,
    side_widths,
    stored_drawing,
)
from urbanstreets.segments import cut_parts, slopes
from urbanstreets.utils import SIDES, linear_rules, longest_value

logger = logging.getLogger(__name__)

WIDTH_COLUMNS = {side: f"emprise_{name}" for side, name in SIDES.items()}
STATE_COLUMNS = {side: f"etat_emprise_{name}" for side, name in SIDES.items()}
# where the widths come from
ESTIMATED, CORRECTED, CHECKED = STATES = ("estimée", "corrigée", "validée")
# read on the cadastral blocks: the images do not change them
CADASTRE = "cadastre"
TEXT = pd.ArrowDtype(pa.string())
PLACE_ID, PLACE_SHAPE = "place_id", "emprise_place"
# widths by metre, and decimals of the positions along the streets
UNIT, DECIMALS = 10, 4
# widths at both ends of a slanted part, in the tables
ENDS = ["first", "last"]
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
        part = part.assign(side=side, value=part["value"].astype("float64") / UNIT)
        part["slope"] = 0.0
        if ENDS[0] in part:
            # more accurate than the width in the middle
            first, last = (part.pop(x).astype("float64") / UNIT for x in ENDS)
            slope = (last - first) / (part["end"] - part["start"])
            part["slope"] = slope.fillna(0.0)
            part["value"] = ((first + last) / 2).fillna(part["value"])
        parts.append(part)
    parts = pd.concat(parts, ignore_index=True)
    squares = streets.data[PLACE_SHAPE].to_numpy()
    return StoredWidths(parts, squares[~shapely.is_missing(squares)])


def _overlay(base: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Parts of the sides with the width and the state of new where it has a part, and
    those of base elsewhere. Outside of base, the parts of new are left out"""
    keys, columns = ["arc", "side"], ["value", "slope", "state"]
    base, new = (x.astype(dict.fromkeys(keys, "int64")) for x in (base, new))
    # the width that a slope gives at 0 is the same for all the pieces of a part
    base, new = (
        cut_parts(x, 0, 0).assign(start=x["start"], end=x["end"]) if "value" in x else x
        for x in (base, new)
    )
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
    middle = (res["start"] + res["stop"]) / 2
    res["slope"] = res["slope"].astype(float)
    res["value"] = res["value"].astype(float) + res["slope"] * middle
    return res.rename(columns={"stop": "end"})[[*keys, "start", "end", *columns]]


def stored_states(streets) -> pd.DataFrame:
    """The parts of stored_widths with their ``state``: estimated, from the
    cadastre, corrected or checked"""
    parts = stored_widths(streets).parts
    parts = parts[["arc", "side", "start", "end", "value", "slope"]]
    parts = parts.assign(state=ESTIMATED)
    states = []
    for side, name in STATE_COLUMNS.items():
        if name in streets.data:
            part = intervals(streets.data, name).rename(columns={"value": "state"})
            part = part[part["state"].notna() & (part["state"] != ESTIMATED)]
            states.append(part.assign(side=side))
    states = [x for x in states if len(x)]
    if not states:
        return parts
    return _overlay(parts, pd.concat(states, ignore_index=True))


def _outside(parts: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    """Parts of the sides without the spans (``arc``, ``side``, ``start``, ``end``),
    which do not overlap"""
    if not len(spans):
        return parts
    keys = ["arc", "side"]
    parts, spans = (x.astype(dict.fromkeys(keys, "int64")) for x in (parts, spans))
    spans = spans.sort_values([*keys, "start"])
    # what is free before each span, and after the last one of each side
    before = spans.assign(
        low=spans.groupby(keys)["end"].shift(fill_value=0.0), high=spans["start"]
    )
    last = spans.drop_duplicates(keys, keep="last").assign(high=1.0)
    free = pd.concat([before, last.assign(low=last["end"])])[[*keys, "low", "high"]]
    found = parts.merge(free, on=keys, how="left")
    low = np.fmax(found["start"], found["low"])
    found = cut_parts(found, low, np.fmin(found["end"], found["high"]))
    found = found[found["end"] - found["start"] > 1e-9]
    return found.drop(columns=["low", "high"])


def _with_settled(parts: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    """Parts of the sides with those of states that come from the cadastre"""
    settled = states[states["state"].eq(CADASTRE)]
    if not len(settled):
        return parts
    return pd.concat([_outside(parts, settled), settled], ignore_index=True)


def _estimated_only(streets, name: str) -> None:
    """Refuse the widths corrected by hand, that an estimate would lose"""
    if not stored_states(streets)["state"].isin([ESTIMATED, CADASTRE]).all():
        raise ValueError(
            f"{name} has corrected widths: keep the file of the estimate, before "
            "apply_corrections, and use it here"
        )


def _set_widths(streets, parts: pd.DataFrame) -> None:
    """Write the widths and their states, estimated by default, from the parts of the
    sides sorted along the streets"""
    index = streets.data.index
    state = parts["state"] if "state" in parts else pd.Series(None, parts.index)
    parts = parts.assign(state=state.astype(object).fillna(ESTIMATED))
    half = slopes(parts) * (parts["end"] - parts["start"]) / 2
    for name, value in zip(
        ENDS, (parts["value"] - half, parts["value"] + half), strict=True
    ):
        parts[name] = (value * UNIT).round().astype("uint16[pyarrow]")
    parts.loc[parts[ENDS[0]] == parts[ENDS[1]], ENDS] = pd.NA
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
        rules[name] = linear_rules(part, "id", [name], "start", "end", bounds=ENDS)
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
    return side_widths(streets, high, **widths).rename(columns={"mini": "value"})


def _settle(
    streets,
    parts: pd.DataFrame,
    squares: np.ndarray,
    blocks,
    solid,
    obstacles,
    **widths,
) -> tuple[pd.DataFrame, np.ndarray]:
    """The widths and the squares, with those that the blocks give. solid is the
    result of open_blocks"""
    shapes = gpd.GeoSeries([], crs=streets.data.crs)
    if "type_obstacle" in obstacles:
        water = obstacles["type_obstacle"].eq("surface_hydrographique")
        shapes = obstacles.geometry[water.fillna(False).to_numpy(bool)]
    settled = settled_streets(streets, blocks.geometry, shapes, **widths)
    # the junctions keep the cuts and the widths of the facades
    inside = [settled.inside.assign(side=x) for x in SIDES]
    inside = pd.concat(inside, ignore_index=True)
    # in a square, the minimum
    mini = parts.iloc[:0]
    if len(inside):
        measured = np.zeros(len(streets.data), dtype=bool)
        measured[inside["arc"].to_numpy(int)] = True
        mini = side_widths(streets, measured, **widths)[["arc", "side", "mini"]]
        mini = inside.merge(mini, on=["arc", "side"])
        mini = mini.rename(columns={"mini": "value"})
    found = pd.concat([settled.parts, mini], ignore_index=True)
    parts = [_outside(parts, found), found.assign(state=CADASTRE)]
    # the other squares stop at the blocks
    walls = np.r_[settled.area, solid.to_numpy()]
    squares = gpd.GeoSeries(without(squares, walls))
    squares = gh.clean_polygons(squares, CRUMB, CRUMB).dropna()
    squares = squares[~squares.is_empty].to_numpy()
    return pd.concat(parts, ignore_index=True), np.r_[settled.squares, squares]


def _add_step(streets, name: str, ground: Ground | None, options: dict) -> None:
    """Write a step in the provenance, with its options and the thresholds of ground"""
    values = {"images": 0 if ground is None else len(ground.images)} | options
    if ground is not None:
        values["ground"] = ground.thresholds
        if ground.land is not None:
            values["private"] = len(ground.land.caster)
    streets.attrs = add_step(streets.attrs, name, values)


def add_right_of_way(
    streets,
    obstacles: gpd.GeoDataFrame,
    places: gpd.GeoDataFrame | None,
    ground: Ground | None,
    options,
    blocks: gpd.GeoDataFrame | gpd.GeoSeries | None = None,
) -> None:
    """Add the widths of the right-of-way and the squares, options are
    RightOfWayOptions"""
    widths = options.widths
    data = streets.data
    measured = right_of_way_streets(streets)
    bounds = obstacles
    if blocks is not None:
        if blocks.crs != data.crs:
            raise ValueError("blocks and streets must have the same CRS")
        axes = data.geometry[measured].force_2d()
        solid = open_blocks(blocks.geometry, axes)
        bounds = [obstacles[["geometry"]], gpd.GeoDataFrame(geometry=solid)]
        bounds = pd.concat(bounds, ignore_index=True)
    polygons, drawing = draw_right_of_way(
        streets,
        places,
        True,
        bounds,
        options.gap,
        options.opening,
        options.junctions,
        ground,
        straight=True,
        **widths,
    )
    parts = [drawing.widths, _bridges(streets, measured, **widths)]
    parts = pd.concat(parts, ignore_index=True)
    squares = polygons.geometry[polygons["emprise"].eq("place")].to_numpy()
    if blocks is not None:
        parts, squares = _settle(
            *(streets, parts, squares, blocks, solid, obstacles), **widths
        )
    _set_widths(streets, parts)
    _set_squares(streets, squares, measured)
    values = options.to_dict()
    del values["ground"]
    _add_step(streets, "add_right_of_way", ground, values)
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
    options,
    previous: tuple | None = None,
    changed: gpd.GeoSeries | gpd.GeoDataFrame | None = None,
) -> None:
    """Replace the widths by those read in the images, options are RightOfWayOptions"""
    junctions, widths = options.junctions, options.widths
    stored, states = stored_widths(streets), stored_states(streets)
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
    _set_widths(streets, _with_settled(parts, states))
    _add_step(streets, "refine_right_of_way", ground, {})


def stored_right_of_way(
    streets, junctions: JunctionOptions | None, **widths
) -> gpd.GeoDataFrame:
    """Polygons of the stored right-of-way"""
    return draw_stored(streets, stored_widths(streets), junctions, **widths)


def stored_ground_area(streets, ground: Ground, **options) -> None:
    """Read the images of ground from the stored right-of-way, without changing it"""
    stored = stored_widths(streets)
    stored_drawing(streets, stored, ground=ground, drawn_all=False, **options)
