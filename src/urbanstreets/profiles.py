"""Cross-section profiles, the elements of the streets from left to right, see
Streets.add_profiles."""

import logging

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from urbanstreets.facades import set_linear
from urbanstreets.rightofway import _struct
from urbanstreets.sidewalks import (
    COLUMNS,
    NARROWEST,
    SHARED,
    closed_to_cars,
    in_squares,
    street_parts,
    without_sidewalk,
)
from urbanstreets.utils import (
    is_changed_na,
    is_false,
    is_true,
    linear_rules,
    longest_rows,
)
from urbanstreets.widths import TEXT, UNIT, _add_step

logger = logging.getLogger(__name__)

PROFILE, WIDTHS = "profil", "profil_largeurs"
# the widths are rounded, but for those of the sidewalks which take the difference, and
# a profile is not shorter along a street, in metres
ROUNDING, SHORTEST = 0.5, 5.0
# narrowest lane when there is no room, and widest one before a space beside the lanes
NARROW, WIDE = 2.0, 3.5
# elements estimated from what the other ones leave
ESTIMATED_CODES = ("s", "m", "f")


def _arrows(way: pd.Series) -> np.ndarray:
    """Direction of the traffic in an element, from that of the geometry"""
    return np.select([is_true(way), is_false(way)], [">", "<"], "=")


def _carriageway(streets, parts, width: np.ndarray) -> list[pd.DataFrame]:
    """The lanes of the carriageways of some width, and the spaces beside them"""
    data = parts.data
    lanes = np.ones(len(data))
    if "nombre_de_voies" in data:
        lanes = data["nombre_de_voies"].astype("float64").fillna(1).clip(1).to_numpy()
    # the bus lanes without offset are some of the lanes, the cars keep one
    tables, buses = [], np.zeros(len(data))
    for side, lane in ((1, "gauche"), (-1, "droit")):
        name = f"voie_bus_{lane}"
        if name not in data:
            continue
        bus = _struct(data, name, ["sens", "decalage"])
        inside = data[name].notna().to_numpy(bool) & bus["decalage"].isna().to_numpy()
        buses += inside
        table = pd.DataFrame({"code": "B", "way": _arrows(bus["sens"])})
        tables.append(table.assign(order=-40.0 * side)[inside])
    cars = np.maximum(lanes - buses, 1).astype(int)
    size = np.minimum(width / (cars + buses), WIDE)

    part = np.repeat(np.arange(len(data)), cars)
    rank = pd.Series(part).groupby(part).cumcount().to_numpy()
    half = cars[part] // 2
    # in both directions, the traffic keeps right
    way = np.select([rank < half, rank >= cars[part] - half], "<>", "=")
    one = _arrows(data[streets.dir_vl])[part]
    way = np.where(one == "=", way, one)
    car = pd.DataFrame({"code": "d", "way": way, "order": rank / 100.0}, index=part)
    tables.append(car)
    tables = [x.assign(width=size[x.index]) for x in tables]
    space = (width - size * (cars + buses)) / 2
    for side in (1, -1):
        table = pd.DataFrame({"code": "x", "way": "", "width": space})
        tables.append(table.assign(order=-50.0 * side))
    return tables


def _elements(streets, parts) -> pd.DataFrame:
    """The elements of each part, from left to right along its street: ``part``,
    ``code``, ``way`` and ``width`` in metres. None in the squares and the junctions"""
    data = parts.data
    left, right = (np.nan_to_num(parts.width[x]) for x in (1, -1))
    both = ~np.isnan(parts.width[1]) & ~np.isnan(parts.width[-1])
    way = parts.median > 0
    shown = np.where(way, left + right > 0, both) & ~in_squares(data)
    shared = closed_to_cars(streets, data)
    roads = without_sidewalk(data)

    taken, tables = np.zeros(len(data)), []
    for side, lane in ((1, "gauche"), (-1, "droit")):
        mine = ~np.isnan(parts.width[side])
        # the lanes, from the axis to the limit
        lanes = parts.lanes[side].sort_values(["part", "at"]).set_index("part")
        lanes["way"] = np.where(lanes["code"] == "l", "", _arrows(lanes["way"]))
        rank = lanes.groupby(level=0).cumcount()
        lanes["order"] = -side * (100.0 + rank)
        tables.append(lanes)
        walk = data[COLUMNS[side]].astype("float64").fillna(0).to_numpy() / UNIT
        # a space that nobody walks on, beside the motorways
        walk = np.where(roads & mine, np.maximum(parts.free(side), 0), walk)
        bike = _struct(data, f"amenagement_cyclable_{lane}", ["type", "decalage"])
        path = bike["type"].isin(SHARED) & bike["decalage"].isna()
        code = np.where(roads, "x", np.where(path, "m", "s"))
        table = pd.DataFrame({"code": code, "way": "", "width": walk})
        tables.append(table.assign(order=-200.0 * side))
        taken += parts.beside(side) + walk

        # half the median of a dual carriageway, on the other side of its way
        median = np.where(way & mine, np.maximum(parts.median - parts.half, 0), 0)
        table = pd.DataFrame({"code": "t", "way": "", "width": median})
        tables.append(table.assign(order=60.0 * side))
        taken += median

    # the carriageway gets what is left, and no more than its width
    lanes = data["nombre_de_voies"] if "nombre_de_voies" in data else None
    least = NARROW if lanes is None else NARROW * lanes.astype("float64").fillna(1)
    width = np.minimum(2 * parts.half, np.maximum(left + right - taken, least))
    tables += _carriageway(streets, parts, np.asarray(width, dtype=float))
    tables = [x[~shared[x.index]] for x in tables]
    whole = pd.DataFrame({"code": "f", "way": "", "width": left + right, "order": 0.0})
    res = pd.concat([*tables, whole[shared]]).rename_axis("part").reset_index()
    res = res[shown[res["part"]] & res["width"].gt(0)]
    thin = res["code"].isin(["s", "m", "x", "t"]) & res["width"].lt(NARROWEST)
    res = res[~thin].sort_values(["part", "order"], ignore_index=True)
    return res[["part", "code", "way", "width"]]


def _rounded(elements: pd.DataFrame) -> pd.Series:
    """Widths in decimetres, what the rounding changes goes to the sidewalks"""
    width, part = elements["width"], elements["part"]
    walks = elements["code"].isin(ESTIMATED_CODES)
    # halves go up
    res = np.floor(width / ROUNDING + 0.5) * ROUNDING
    lost = (width - res).where(~walks, 0).groupby(part).transform("sum")
    lost = lost / walks.groupby(part).transform("sum").clip(lower=1)
    res = res.where(~walks, (width + lost).clip(lower=0.1))
    return (res * UNIT).round().astype("uint16[pyarrow]")


def _lists(part: np.ndarray, values: pd.Series, count: int) -> pa.ListArray:
    """Values of each part, sorted by part, null without any"""
    sizes = np.bincount(part, minlength=count)
    offsets = pa.array(np.append(0, np.cumsum(sizes)), type=pa.int32())
    values = pa.array(values)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    return pa.ListArray.from_arrays(offsets, values, mask=pa.array(sizes == 0))


def _without_short_runs(arc: np.ndarray, size: np.ndarray, key: np.ndarray):
    """Keys of the parts, sorted along the arcs, where the runs of the same key shorter
    than SHORTEST take the one of their longest neighbour, the shortest run first. A
    part without key, -1, stays"""
    key = key.copy()
    while True:
        new = (arc != np.roll(arc, 1)) | (key != np.roll(key, 1))
        new[0] = True
        run = np.cumsum(new) - 1
        runs = pd.DataFrame({"arc": arc[new], "key": key[new]})
        runs["size"] = np.bincount(run, size)
        sizes = runs["size"].where(runs["key"] >= 0)
        before, after = (
            sizes.shift(x).where(runs["arc"] == runs["arc"].shift(x)) for x in (1, -1)
        )
        short = (sizes < SHORTEST) & (before.notna() | after.notna())
        short &= (sizes < before.fillna(np.inf)) & (sizes <= after.fillna(np.inf))
        if not short.any():
            return key
        near = runs["key"].shift(1).where(before.fillna(0) >= after.fillna(0))
        near = near.fillna(runs["key"].shift(-1))
        key = runs["key"].mask(short, near).to_numpy(int)[run]


def add_profiles(streets, options) -> None:
    """Add the profiles of the streets, options are RightOfWayOptions"""
    if not all(x in streets.data for x in COLUMNS.values()):
        raise ValueError("call add_sidewalks before")
    parts = street_parts(streets, options)
    count, labels = len(parts.data), streets.data.index
    elements = _elements(streets, parts)
    elements["width"] = _rounded(elements)
    elements = elements[elements["width"].gt(0).to_numpy(bool)]
    part = elements["part"].to_numpy(int)
    names = (elements["code"] + elements["way"]).astype(TEXT)
    names = pc.binary_join(_lists(part, names, count), " ")
    widths = _lists(part, elements["width"], count)
    text = _lists(part, elements["width"].astype(TEXT), count)
    text = pc.binary_join_element_wise(names, pc.binary_join(text, " "), "|")
    own = pd.factorize(text.to_pandas())[0]
    key = _without_short_runs(parts.arc, parts.size, own)

    # the first part with each profile tells what it is
    found = {"id": labels[parts.arc], "start": parts.start, "end": parts.end}
    found = pd.DataFrame(found | {"size": parts.size, "key": key})
    # one row by run: the lists do not compare
    run = is_changed_na(found[["id", "key"]]).any(axis=1).cumsum()
    last = found.groupby(run)["end"].last().to_numpy()
    size = found.groupby(run)["size"].sum().to_numpy()
    found = found.groupby(run).first().assign(end=last, size=size)
    key = found["key"].to_numpy()
    codes, first = np.unique(own, return_index=True)
    row = pa.array(first[np.searchsorted(codes, key)], mask=key < 0)
    found[PROFILE] = pd.arrays.ArrowExtensionArray(names.take(row))
    found[WIDTHS] = pd.arrays.ArrowExtensionArray(widths.take(row))
    found["key"] = pd.array(key, dtype="Int64")
    found.loc[key < 0, "key"] = pd.NA
    rows = longest_rows(found, "id", ["key"], "size")
    main = found.iloc[rows.to_numpy()].set_index(rows.index)
    rules = {}
    for name in (PROFILE, WIDTHS):
        streets.data[name] = main[name].reindex(labels)
        rules[name] = linear_rules(found, "id", [name], "start", "end")
    set_linear(streets, rules)
    _add_step(streets, "add_profiles", None, {})
    logger.info("profiles: %d streets, %d profiles", len(main), len(np.unique(key)))
