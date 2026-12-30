"""Right-of-way kept in the columns of the streets: widths on both sides of the axis,
and squares, see the methods of Streets with the same names."""

import copy
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.facades import add_facades, set_linear
from urbanstreets.ground import Ground
from urbanstreets.junctions import JunctionOptions
from urbanstreets.provenance import add_step
from urbanstreets.rightofway import (
    StoredWidths,
    draw_right_of_way,
    draw_stored,
    intervals,
    side_minimum,
)
from urbanstreets.utils import SIDES, linear_rules, longest_value

logger = logging.getLogger(__name__)

WIDTH_COLUMNS = {side: f"emprise_{name}" for side, name in SIDES.items()}
PLACE_ID, PLACE_SHAPE = "place_id", "emprise_place"
# widths by metre, and decimals of the positions along the streets
UNIT, DECIMALS = 10, 4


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


def _set_widths(streets, parts: pd.DataFrame) -> None:
    """Write the widths, from the parts of the sides sorted along the streets"""
    index = streets.data.index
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
        part = part.rename(columns={"value": name})
        values = longest_value(part, "id", name, "size")
        streets.data[name] = values.reindex(index).astype("uint16[pyarrow]")
        rules[name] = linear_rules(part, "id", [name], "start", "end")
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


def refine_right_of_way(
    streets, ground: Ground, junctions: JunctionOptions | None, **widths
) -> None:
    """Replace the widths by those read in the images"""
    stored = stored_widths(streets)
    _, drawing = draw_stored(streets, stored, junctions, ground, **widths)
    parts = drawing.widths
    # the bridges, and the roundabouts without image
    arcs = stored.parts["arc"]
    parts = pd.concat([parts, stored.parts[~arcs.isin(parts["arc"])]])
    _set_widths(streets, parts)
    _add_step(streets, "refine_right_of_way", ground)


def stored_right_of_way(
    streets, junctions: JunctionOptions | None, **widths
) -> gpd.GeoDataFrame:
    """Polygons of the stored right-of-way"""
    return draw_stored(streets, stored_widths(streets), junctions, **widths)[0]


def stored_ground_area(streets, ground: Ground, **options) -> None:
    """Read the images of ground from the stored right-of-way, without changing it"""
    draw_stored(streets, stored_widths(streets), ground=ground, **options)
