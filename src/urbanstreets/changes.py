"""Streets whose images have to be read again since the edition before, see
Streets.refine_right_of_way."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.chains import walk
from urbanstreets.facades import right_of_way_streets
from urbanstreets.rightofway import StoredWidths, side_minimum

# digits of the widths and positions compared
DIGITS = 6


def _ring(data: pd.DataFrame) -> np.ndarray:
    """Flag of the arcs of the roundabouts"""
    if "nature_detaillee" not in data:
        return np.zeros(len(data), dtype=bool)
    return data["nature_detaillee"].eq("Rond-point").fillna(False).to_numpy(bool)


def _facts(streets, **widths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the limits read in the images depend on beside the stored widths: what
    makes the chains of streets, and the values of the street alone"""
    data = streets.data
    chain = {"ring": _ring(data), "level": streets._level().to_numpy(float)}
    chain["measured"] = right_of_way_streets(streets)
    alone = {"square": data["place_id"].notna().to_numpy(bool)}
    for side, (mini, own) in side_minimum(streets, **widths).items():
        chain[f"own_{side}"] = own
        alone[f"mini_{side}"] = np.round(mini, DIGITS)
    return pd.DataFrame(chain), pd.DataFrame(alone)


def _different(new: pd.DataFrame, old: pd.DataFrame, rows, others) -> np.ndarray:
    """Whether the rows of new are not those of old, NaN being a value"""
    a, b = new.iloc[rows].to_numpy(float), old.iloc[others].to_numpy(float)
    return ((a != b) & ~(np.isnan(a) & np.isnan(b))).any(axis=1)


def _nodes(streets) -> np.ndarray:
    return streets.data[[streets.source, streets.target]].to_numpy("int64")


def streets_to_read(
    streets,
    stored: StoredWidths,
    previous,
    known: StoredWidths,
    changed: np.ndarray,
    reach: float,
    **widths,
) -> tuple[np.ndarray, np.ndarray]:
    """Flag of the streets whose images have to be read, and row number in previous of
    the others, -1 without one.

    A street keeps its limits when its axis, the widths of its facades (stored, and
    known for previous), its minimum and the streets at its ends are the same, and when
    no changed geometry is within reach."""
    lines, before = (
        shapely.force_2d(x.data.geometry.to_numpy()) for x in (streets, previous)
    )
    keys = [pd.Series(shapely.to_wkb(x), dtype=object) for x in (lines, before)]
    # the same axis twice does not tell which is which
    single = [x[~x.duplicated(keep=False)] for x in keys]
    found = single[0].map(pd.Series(single[1].index, index=single[1].to_numpy()))
    found = found.dropna().astype(int)
    rows, others = found.index.to_numpy(), found.to_numpy()
    match = np.full(len(lines), -1)
    match[rows] = others

    (chain, alone), (old_chain, old_alone) = (
        _facts(x, **widths) for x in (streets, previous)
    )
    moved = match < 0
    moved[rows] |= _different(chain, old_chain, rows, others)
    read = moved.copy()
    read[rows] |= _different(alone, old_alone, rows, others)

    # the same widths on both sides
    names = ["arc", "side", "start", "end", "value", "slope"]
    back = np.full(len(before), -1)
    back[others] = rows
    old = known.parts.assign(arc=back[known.parts["arc"].to_numpy(int)])
    parts = [x[names].astype(float).round(DIGITS) for x in (stored.parts, old)]
    both = parts[0].merge(parts[1], how="outer", on=names, indicator=True)
    arc = both["arc"][both["_merge"] != "both"].to_numpy(int)
    read[arc[arc >= 0]] = True

    # the streets joined to one that came, went or changed: their chain is another one
    gone = np.ones(len(before), dtype=bool)
    gone[others] = False
    shapes = np.r_[lines[moved], before[gone]]
    ends = np.r_[shapely.get_point(shapes, 0), shapely.get_point(shapes, -1)]
    tree = shapely.STRtree(lines)
    if len(ends):
        read[tree.query(ends, predicate="dwithin", distance=0.01)[1]] = True
    if len(changed):
        read[tree.query(changed, predicate="dwithin", distance=reach)[1]] = True

    # a roundabout stops at the limits of the streets around it: all of them or none
    nodes, ring = _nodes(streets), chain["ring"].to_numpy(bool)
    around = np.isin(nodes, nodes[ring]).any(axis=1)
    if around.any():
        size = 0
        while size != read.sum():
            size = read.sum()
            mine = np.isin(nodes, nodes[read & around]) & np.isin(nodes, nodes[ring])
            read |= around & mine.any(axis=1)
    return read, match


def with_joined(streets, stored: StoredWidths, read: np.ndarray) -> np.ndarray:
    """Flag of the streets to read, with those joined to them: a street and the ones
    that only follow it are measured as one"""
    ground = right_of_way_streets(streets)
    ground[stored.parts["arc"].to_numpy(int)] = True
    ground &= ~streets._level().gt(0).to_numpy(bool)
    rows = np.flatnonzero(ground)
    ring = _ring(streets.data)[rows]
    res = read.copy()
    for chain in walk(*_nodes(streets)[rows].T, ring):
        members = rows[[row for row, _ in chain]]
        res[members] = read[members].any()
    return res


def around(streets, rows: np.ndarray, distance: float) -> np.ndarray:
    """Flag of the streets within a distance of those of rows, themselves too"""
    lines = shapely.force_2d(streets.data.geometry.to_numpy())
    res = rows.copy()
    tree = shapely.STRtree(lines)
    res[tree.query(lines[rows], predicate="dwithin", distance=distance)[1]] = True
    return res


def shapes_of(values: gpd.GeoSeries | gpd.GeoDataFrame | None, crs) -> np.ndarray:
    """2D geometries of an argument in the CRS of the streets, none without it"""
    if values is None:
        return np.array([], dtype=object)
    if values.crs != crs:
        raise ValueError("changed and streets must have the same CRS")
    return shapely.force_2d(values.geometry.to_numpy())
