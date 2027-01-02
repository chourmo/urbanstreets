"""Right-of-way polygons of the streets, up to their facades."""

import logging
from dataclasses import dataclass

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets.chains import (
    arc_intervals,
    join_streets,
    member_limits,
    row_intervals,
    split_streets,
)
from urbanstreets.facadeline import facade_polygons
from urbanstreets.facades import facade_distances, links, right_of_way_streets
from urbanstreets.geometry import (
    CRUMB,
    MIN_AREA,
    SLIT,
    THREADS,
    attached_parts,
    closed,
    components,
    polygonal,
    share,
    simplified,
    trim_short_streets,
    union,
    without,
    without_holes,
    without_spikes,
)
from urbanstreets.ground import (
    IMAGE,
    MINIMUM,
    Ground,
    ring_polygons,
    ring_widths,
    roundabout_polygons,
)
from urbanstreets.islands import ISLAND_COLUMNS, island_columns, square_cores
from urbanstreets.junctions import (
    JunctionOptions,
    junction_polygons,
    merge_overlaps,
    plan,
)
from urbanstreets.segments import highest, segment_intervals
from urbanstreets.squares import absorb, join_around_buildings, square_polygons
from urbanstreets.tramways import TRAM_WIDTH
from urbanstreets.utils import (
    MAIN_STREET,
    PLACE_NAME,
    SYMBOL,
    carriageway_width,
    on_roundabout,
    split_places,
    street_names,
)

logger = logging.getLogger(__name__)

# widths of the lanes of bikes by type, in metres, existing streets rather than
# design standards
BIKE_WIDTHS = {"Piste": 2.0, "Bande": 1.5, "Mixte": 2.0, "Voie verte": 3.0}
# widest space for bikes and buses beside the carriageway, in metres: a lane
# farther away is another space, and does not widen the streets nor the junctions
BESIDE = 5.0
# distance to a drawn square under which an axis is in it, in metres
SQUARE_MARGIN = 5.0
# a tram ends at a polygon at most at this distance, in metres
TOUCH = 0.5
# largest hole filled in the polygons drawn from the stored widths, in m²
HOLE = 20.0
# farther than the widths, no street changes a roundabout, in metres
AROUND = 20.0


@dataclass(frozen=True)
class StoredWidths:
    """What is kept of a right-of-way: ``parts`` of the sides of the streets (``arc``,
    ``side``, 1 for the left and -1 for the right, ``start``, ``end``, from 0 to 1, and
    ``value``, from the axis, in metres, and ``slope``, see segments) and ``squares``"""

    parts: pd.DataFrame
    squares: np.ndarray


@dataclass(frozen=True)
class DrawnStreets:
    """Result of _facade_right_of_way: ``streets`` (``row`` in streets.data,
    ``troncons``, ``geometry`` and, with ground, the columns of _limit_quality),
    ``junctions`` (``troncons`` and ``geometry``), squares, ``solid`` obstacles that are
    not over a street, and with straight the ``widths``, as StoredWidths.parts"""

    streets: pd.DataFrame
    junctions: pd.DataFrame
    squares: np.ndarray
    solid: np.ndarray
    widths: pd.DataFrame | None


def _struct(data: pd.DataFrame, column: str, fields: list[str]) -> pd.DataFrame:
    """Fields of a struct column, all NA without such a column"""
    res = pd.DataFrame(index=range(len(data)), columns=fields)
    if column in data:
        array = pa.array(data[column])
        if isinstance(array, pa.ChunkedArray):
            array = array.combine_chunks()
        if pa.types.is_struct(array.type):
            for name in fields:
                if array.type.get_field_index(name) >= 0:
                    res[name] = pc.struct_field(array, name).to_pandas()
    return res


def intervals(data: pd.DataFrame, name: str) -> pd.DataFrame:
    """Value of a linear column on each part of each arc, from 0 to 1, without
    gaps: columns arc (row number), start, end and value, and the values at both ends
    of the slanted parts (first and last) for a column with some"""
    scalar = data[name].to_numpy(dtype=object, na_value=None)
    rules = pd.DataFrame(columns=["arc", "start", "end", "value"])
    if "lineaire" in data:
        array = pa.array(data["lineaire"])
        if isinstance(array, pa.ChunkedArray):
            array = array.combine_chunks()
        if array.type.get_field_index(name) >= 0:
            lists = pc.struct_field(array, name)
            flat = pc.list_flatten(lists)
            between = pc.struct_field(flat, "entre")
            rules = pd.DataFrame(
                {
                    "arc": pc.list_parent_indices(lists).to_numpy(),
                    "start": pc.list_element(between, 0).to_numpy(False),
                    "end": pc.list_element(between, 1).to_numpy(False),
                    "value": pc.struct_field(flat, "valeur").to_numpy(False),
                }
            )
            if flat.type.get_field_index("bouts") >= 0:
                both = pc.struct_field(flat, "bouts")
                for i, end in enumerate(("first", "last")):
                    rules[end] = pc.list_element(both, i).to_numpy(False)
    whole = np.setdiff1d(np.arange(len(data)), rules["arc"].to_numpy(dtype=int))
    whole = pd.DataFrame(
        {"arc": whole, "start": 0.0, "end": 1.0, "value": scalar[whole]}
    )

    # parts without a rule, before and after each one
    rules = rules.sort_values(["arc", "start"])
    previous = rules.groupby("arc")["end"].shift(fill_value=0.0)
    before = rules.assign(start=previous, end=rules["start"], value=None)
    last = rules.drop_duplicates("arc", keep="last")
    after = last.assign(start=last["end"], end=1.0, value=None)
    gaps = pd.concat([before, after])
    gaps = gaps[gaps["end"] - gaps["start"] > 1e-9]

    frames = [x for x in (whole, rules, gaps) if len(x)] or [whole]
    res = pd.concat(frames, ignore_index=True)
    return res.astype({"arc": "int64", "start": "float64", "end": "float64"})


def side_minimum(
    streets,
    lane_width: float = 3.0,
    bike_widths: dict | None = None,
    bus_width: float = 3.5,
    tram_width: float = TRAM_WIDTH,
    tram_beside: float = BESIDE,
    beside: float = BESIDE,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Minimum width of each side of the streets, 1 for the left and -1 for the right,
    and whether the side is one of the street: a dual carriageway only has the side of
    its traffic.

    The minimum is made of what is known: half the carriageway (lane_width by lane
    without a width, 3 m by default), and the bike and bus lanes which do not go farther
    than beside (BESIDE) beyond it: a lane farther away is left out. Without offset, a
    bike lane is beside the carriageway, a bus lane is one of its lanes. bike_widths
    are the widths by type of bike lane, BIKE_WIDTHS by default, and bus_width that of a
    bus lane. A tram counts when its near edge is within tram_beside, tram_width for
    each track."""
    data = streets.data
    bike_widths = BIKE_WIDTHS if bike_widths is None else bike_widths
    width = carriageway_width(data, lane_width)

    direction = data[streets.dir_vl]
    forward = direction.eq(streets.forward).fillna(False).to_numpy(bool)
    backward = direction.eq(streets.backward).fillna(False).to_numpy(bool)
    dual = _struct(data, "double_chaussee", ["decalage"])["decalage"]
    is_dual = dual.notna().to_numpy() & (forward ^ backward)
    offset = dual.astype("float64").fillna(0).to_numpy()
    traffic = np.where(forward, -1, 1)

    res = {}
    for side, lane in ((1, "gauche"), (-1, "droit")):
        mini = width / 2
        mini = np.where(is_dual, offset + width / 2, mini)

        bike = _struct(data, f"amenagement_cyclable_{lane}", ["type", "decalage"])
        size = bike["type"].map(bike_widths).astype("float64").to_numpy()
        shift = bike["decalage"].astype("float64").to_numpy()
        # the width of the carriageway does not count the bike lanes
        cycle_edge = np.where(np.isnan(shift), mini + size, shift + size / 2)
        bus = _struct(data, f"voie_bus_{lane}", ["decalage"])["decalage"]
        bus_edge = bus.astype("float64").to_numpy() + bus_width / 2
        limit, near = mini + beside, mini + tram_beside
        for edge in (cycle_edge, bus_edge):
            mini = np.fmax(mini, np.where(edge <= limit, edge, np.nan))
        # a tram is wider than the other lanes: its near edge tells if it is beside
        tram = _struct(data, f"tramway_{lane}", ["voies", "decalage"]).astype("float64")
        axis, half = tram["decalage"].to_numpy(), tram["voies"] * tram_width / 2
        half = half.to_numpy()
        mini = np.fmax(mini, np.where(axis - half <= near, axis + half, np.nan))
        res[side] = mini, ~(is_dual & (traffic != side))
    return res


def side_widths(
    streets, measured: np.ndarray, facades: pd.DataFrame | None = None, **widths
) -> pd.DataFrame:
    """Minimum width of each side of the streets flagged in measured, see side_minimum
    for widths: ``arc`` (row number in streets.data), ``side``, ``start`` and ``end`` (0
    and 1) and ``mini``. A facade closer than the minimum wins, see facade_distances:
    facades has the row numbers of the arcs as index"""
    parts = []
    for side, (mini, own) in side_minimum(streets, **widths).items():
        arc = np.flatnonzero(measured & own)
        mini = mini[arc]
        if facades is not None:
            mini = np.fmin(mini, facades[side].reindex(arc).to_numpy())
        part = {"arc": arc, "side": side, "start": 0.0, "end": 1.0, "mini": mini}
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def _without_overlaps(polygons: np.ndarray) -> np.ndarray:
    """Give the area shared by polygons to the largest one"""
    # of two equal areas, the first one wins
    priority = np.empty(len(polygons), dtype=int)
    order = np.argsort(-shapely.area(polygons), kind="stable")
    priority[order] = -np.arange(len(polygons))
    return gh.remove_overlaps(
        gpd.GeoSeries(polygons), priority, threads=THREADS
    ).to_numpy()


def _side_polygons(
    lines: np.ndarray, parts: pd.DataFrame, width: str
) -> tuple[np.ndarray, np.ndarray]:
    """Arcs (row numbers) with a width and their polygon, from the parts of their
    sides. An arc with one width on its whole length and both sides only needs
    one buffer, the others one by part of the same width and their union"""
    if not len(parts):
        return np.array([], dtype=int), np.array([], dtype=object)
    parts = parts.sort_values(["arc", "side", "start"])
    arc, side, value = (parts[x].to_numpy() for x in ("arc", "side", width))
    start, end = parts["start"].to_numpy(), parts["end"].to_numpy()

    # merge the following parts of a side with the same width
    new = np.ones(len(parts), dtype=bool)
    new[1:] = (
        (arc[1:] != arc[:-1])
        | (side[1:] != side[:-1])
        | (value[1:] != value[:-1])
        | (start[1:] - end[:-1] > 1e-9)
    )
    first = np.flatnonzero(new)
    end = end[np.r_[first[1:], len(parts)] - 1]
    arc, side, value, start = arc[first], side[first], value[first], start[first]

    # arcs of two whole sides of the same width
    whole = (start <= 1e-9) & (end >= 1 - 1e-9) & (value > 0)
    pair = np.flatnonzero((arc[1:] == arc[:-1]) & (side[1:] != side[:-1]))
    pair = pair[whole[pair] & whole[pair + 1] & (value[pair] == value[pair + 1])]
    pair = pair[np.bincount(arc)[arc[pair]] == 2]
    both = shapely.buffer(lines[arc[pair]], value[pair], cap_style="flat")

    rest = np.flatnonzero(~np.isin(arc, arc[pair]) & (value > 0))
    # a one sided buffer of a whole loop fills its inside: cut loops in two
    loop = shapely.is_closed(lines[arc[rest]])
    loop &= (start[rest] <= 1e-9) & (end[rest] >= 1 - 1e-9)
    rows = np.r_[rest, rest[loop]]
    begin, stop = start[rows], end[rows]
    stop[: len(rest)][loop] = 0.5
    begin[len(rest) :] = 0.5
    cut = gh.line_substrings(gpd.GeoSeries(lines[arc[rows]]), begin, stop).to_numpy()
    pieces = shapely.buffer(cut, value[rows] * side[rows], single_sided=True)
    kept = ~shapely.is_empty(pieces)
    others, local = np.unique(arc[rows][kept], return_inverse=True)

    arcs = np.r_[arc[pair], others]
    polygons = np.r_[both, union(pieces[kept], local, len(others))]
    order = np.argsort(arcs)
    return arcs[order], polygons[order]


def _street_table(
    streets, parts: pd.DataFrame, facades: pd.DataFrame | None
) -> tuple[np.ndarray, pd.DataFrame]:
    """Lines and table of the measured streets, one row by arc (row number in
    streets.data), see join_streets. Without facades, they are the stored widths that
    are not the minimum"""
    data = streets.data
    table = parts.groupby(["arc", "side"])["mini"].max().unstack("side")
    table = table.reindex(columns=[1, -1]).reset_index()
    arcs = table["arc"].to_numpy()
    for name in ("source", "target"):
        column = getattr(streets, name)
        table[name] = data[column].iloc[arcs].to_numpy(dtype="int64")

    # half width in the junctions, a bike lane far from the road does not widen
    # the cuts
    road = carriageway_width(data)[arcs] / 2
    dual = _struct(data, "double_chaussee", ["decalage"])["decalage"]
    road += dual.astype("float64").fillna(0).to_numpy()[arcs]
    table["half"] = np.minimum(table[[1, -1]].max(axis=1).to_numpy(), road + BESIDE)

    if facades is not None:
        walls = facades.reindex(arcs)
    else:
        walls = data[["emprise_gauche", "emprise_droite"]].iloc[arcs]
        walls = walls.astype("float64") / 10
        walls = walls.where(walls.to_numpy() > table[[1, -1]].to_numpy() + 0.05)
    table["left"], table["right"] = walls.to_numpy().T
    # the closest facades, the other side may be open
    table["wall"] = walls.min(axis=1).to_numpy()
    # only a street built on both sides has facades to reach across an opening
    table["built"] = walls.min(axis=1, skipna=False).to_numpy()
    cars = streets.is_full_acces("vl") & streets._level().eq(0)
    cars &= np.isin(np.arange(len(data)), arcs)
    table["link"] = links(streets, cars).to_numpy()[arcs]
    return shapely.force_2d(data.geometry.to_numpy())[arcs], table


def _farther(facades: np.ndarray, limits: pd.DataFrame, key: str, rows) -> np.ndarray:
    """Facades on the left and on the right of some streets, or their farthest
    limit"""
    found = limits.groupby([key, "side"])["limit"].max().unstack("side")
    found = found.reindex(index=rows, columns=[1, -1])
    return np.fmax(facades, found.to_numpy(float))


def _limit_quality(limits: pd.DataFrame) -> pd.DataFrame:
    """Quality columns of the streets measured with images, by arc"""
    limits = limits[~limits["square"]]
    keys = [limits["arc"], limits["side"]]
    res = {}
    for name, value in (("image", IMAGE), ("defaut", MINIMUM)):
        part = limits["source"].eq(value).groupby(keys).mean().unstack("side")
        for side, suffix in ((1, "gauche"), (-1, "droite")):
            res[f"part_{name}_{suffix}"] = part.get(side)
    return pd.DataFrame(res)


def _roundabouts(
    lines: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    half: np.ndarray,
    squares: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Roundabouts that are not squares, from the axes of their arcs: ``core``, the
    hull of the axes, ``half`` width of the carriageway and number of ``troncons``; and
    the row of each arc in this table, -1 for the others"""
    number = components(a, b, int(max(a.max(), b.max())) + 1)[a]
    local = pd.factorize(number)[0]
    res = pd.Series(half).groupby(local).agg(half="max", troncons="size")
    axes = pd.Series(lines).groupby(local).agg(list)
    core = shapely.convex_hull([shapely.multilinestrings(x) for x in axes])
    res["core"] = core
    # an arc alone is not a roundabout, the others being out of the network
    kept = shapely.area(core) > MIN_AREA
    kept[shapely.STRtree(squares).query(core, predicate="intersects")[0]] = False
    number = np.where(kept, np.cumsum(kept) - 1, -1)[local]
    return res[kept].reset_index(drop=True), number


def _add_roundabouts(
    junctions: pd.DataFrame, polygons: np.ndarray, troncons: np.ndarray
) -> pd.DataFrame:
    """Junctions with the polygons of the roundabouts, each one joined to the junction
    it shares most with, without overlaps"""
    shapes = junctions["geometry"].to_numpy()
    i, j = shapely.STRtree(shapes).query(polygons, predicate="intersects")
    shared = shapely.area(shapely.intersection(polygons[i], shapes[j]))
    best = pd.DataFrame({"i": i, "j": j, "shared": shared})
    best = best.loc[best.groupby("i")["shared"].idxmax()].set_index("i")["j"]
    group = best.reindex(range(len(polygons))).to_numpy(float)
    alone = np.isnan(group)
    group[alone] = len(shapes) + np.arange(alone.sum())
    group = group.astype(int)
    size = len(shapes) + alone.sum()
    shapes = union(np.r_[shapes, polygons], np.r_[np.arange(len(shapes)), group], size)
    # the other junctions stop at the roundabouts
    order = np.isin(np.arange(size), group).astype(int)
    shapes = gh.remove_overlaps(gpd.GeoSeries(shapes), order).to_numpy()
    count = np.r_[junctions["troncons"].to_numpy(), troncons[alone]]
    return pd.DataFrame({"troncons": count, "geometry": polygonal(shapes)})


def _without_small_holes(polygons: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Polygons with their holes smaller than HOLE filled, without the part of others
    in them"""
    filled = gh.clean_polygons(
        gpd.GeoSeries(polygons), MIN_AREA, HOLE, THREADS
    ).to_numpy()
    more = np.flatnonzero(shapely.area(filled) > shapely.area(polygons) + 1e-6)
    res = polygons.copy()
    if len(more):
        holes = shapely.difference(filled[more], polygons[more])
        res[more] = shapely.union(polygons[more], without(holes, others))
    return res


def _find_squares(
    streets,
    obstacles: gpd.GeoDataFrame,
    parks: np.ndarray,
    drawn: np.ndarray,
    original: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    round_: np.ndarray,
    names: pd.Series,
    solid: np.ndarray,
    lines: np.ndarray,
    table: pd.DataFrame,
    ring: np.ndarray,
    out: np.ndarray,
    short: np.ndarray,
    shapes: np.ndarray,
    junctions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Squares, and the streets and junctions without them. original, a, b (nodes),
    round_ and names are those of the arcs; lines, table and ring those of the streets
    joined, out the rows of short and shapes"""
    data = streets.data
    # the islands of add_islands, found here when it was not called
    if all(x in data for x in ISLAND_COLUMNS):
        columns = [data[x] for x in ISLAND_COLUMNS]
    else:
        found = island_columns(streets, obstacles.geometry.to_numpy())
        columns = [pd.Series(x) for x in found]
    # a square stops at the right-of-way of the main streets beside it
    main = None
    if "importance" in data:
        importance = data["importance"].iloc[table["arc"]].astype("string")
        main = pd.to_numeric(importance, errors="coerce").le(MAIN_STREET)
        main = main.fillna(False).to_numpy(bool) & ~ring
        taken = shapely.buffer(lines, table["half"].to_numpy(float), cap_style="flat")
        taken[out] = gh.in_threads(
            shapely.union,
            taken[out],
            np.where(shapely.is_missing(shapes), taken[out], shapes),
            threads=THREADS,
        )
        main = lines[main], taken[main]
    islands = square_cores(data.geometry.to_numpy(), *columns)
    squares = square_polygons(
        original, a, b, round_, names, drawn, solid, islands, parks, main
    )
    squares, shapes, junctions = absorb(squares, shapes, short, junctions)
    squares, shapes, junctions = join_around_buildings(
        *(squares, shapes, junctions, original, round_, names, solid, parks),
        None if main is None else main[0],
    )
    return squares, shapes, junctions


def _facade_right_of_way(
    streets,
    parts: pd.DataFrame,
    obstacles: gpd.GeoDataFrame,
    drawn: np.ndarray,
    parks: np.ndarray,
    gap: float,
    opening: float,
    options: JunctionOptions,
    ground: Ground | None = None,
    straight: bool = False,
    facades: pd.DataFrame | None = None,
    stored: StoredWidths | None = None,
    read: np.ndarray | None = None,
    drawn_all: bool = True,
) -> DrawnStreets:
    """Streets up to their facades, junctions and squares, without overlaps. drawn are
    the squares of the map. With straight, the limits are segments. facades
    is the result of facade_distances. With stored instead, the limits are the widths
    already known, and obstacles is empty. With read, the flag of the streets whose
    images are read, the others keep their facades. Without drawn_all, only the widths
    are asked: the polygons that they do not depend on are not made, and the others are
    not finished."""
    data = streets.data
    if not len(parts):
        # no street on the ground in the area
        nothing = pd.DataFrame({"row": [], "troncons": [], "geometry": []})
        solid = obstacles.geometry.to_numpy()
        solid = solid[np.isin(shapely.get_type_id(solid), (3, 6))]
        names = ["arc", "side", "start", "end", "value", "slope"]
        widths = pd.DataFrame(columns=names, dtype=float)
        squares = np.array([], dtype=object) if stored is None else stored.squares
        return DrawnStreets(
            nothing, nothing.drop(columns="row"), squares, solid, widths
        )
    original, table = _street_table(streets, parts, facades)
    arcs = table["arc"].to_numpy()
    own = table.set_index("arc")[["left", "right", "half"]]
    ring = on_roundabout(data)[arcs]

    # the squares are looked for on the streets as they are
    names = street_names(data, streets.is_public_acces("vl").to_numpy(bool))
    names = names.iloc[arcs].reset_index(drop=True)
    codes = pd.factorize(np.r_[table["source"], table["target"]])[0]
    a, b, round_ = codes[: len(arcs)], codes[len(arcs) :], ring

    # the streets that are a square, without facades: by their name, then those that
    # cross one or are beside it
    if stored is None:
        inside = names.str.match(PLACE_NAME, case=False).fillna(False)
    else:
        inside = data["place_id"].iloc[arcs].notna()
    flags = pd.DataFrame({"arc": np.arange(len(arcs)), "start": 0.0, "end": 1.0})
    flags["value"] = inside.to_numpy(bool)
    areas = shapely.buffer(drawn[shapely.area(drawn) >= SYMBOL], SQUARE_MARGIN)

    # streets only following each other are one, cut into junctions
    lines, table, flags, ring, members = join_streets(original, table, flags, ring)
    size = shapely.length(lines)
    known = extents = None
    if stored is not None:
        arc = table["arc"].to_numpy(int)
        known = row_intervals(stored.parts, arc, size, members)
        rows = known.groupby("row")
        extents = pd.DataFrame({"start": rows["start"].min(), "end": rows["end"].max()})
    table, pairs = plan(lines, table, ring, options, extents, obstacles.geometry)

    # the streets between the junctions, up to their facades
    out = np.flatnonzero(~table["inner"].to_numpy())
    cut = table.iloc[out]
    begin = cut["cut_0"].to_numpy()
    short = gh.line_substrings(
        gpd.GeoSeries(lines[out]),
        begin,
        size[out] - cut["cut_1"].to_numpy(),
        normalized=False,
    ).to_numpy()
    cut = cut.assign(arc=out, begin=begin, full=size[out])
    if read is not None:
        # the limits are smoothed along the streets joined
        mine = table["arc"].to_numpy(int)
        some = pd.Series(read[mine])
        if len(members):
            joined = read[members["arc"].to_numpy(int)]
            some.update(pd.Series(joined).groupby(members["row"].to_numpy(int)).any())
        cut["read"] = some.to_numpy(bool)[out]
    if not drawn_all:
        # only the roundabouts are measured from the polygons of what is around them
        far = ground.reach + max(ground.reach, highest(known).max()) + AROUND
        rings = shapely.STRtree(lines[ring])
        cut["drawn"] = False
        beside = rings.query(short, predicate="dwithin", distance=far)[0]
        cut.iloc[np.unique(beside), cut.columns.get_loc("drawn")] = True
    flags = flags[flags["arc"].isin(out)]
    # a side without polygon is known by the other one
    sides = table[[1, -1]].to_numpy(float)
    sides = np.where(np.isnan(sides), table[["half"]].to_numpy(float), sides)
    shapes, ends, solid, limits = facade_polygons(
        short,
        cut.assign(ring=ring[out]).reset_index(drop=True),
        obstacles.geometry,
        flags,
        areas,
        lines,
        sides,
        gap=gap,
        opening=opening,
        ground=ground,
        straight=straight,
        stored=known,
    )
    shapes = polygonal(simplified(closed(shapes)))
    facades = table[["left", "right"]].to_numpy(float)[out]
    half = table["half"].to_numpy()[out]
    widths = None
    if straight:
        between = cut.assign(stop=cut["full"] - cut["cut_1"])
        widths = segment_intervals(limits, between)
        widths = arc_intervals(widths, table["arc"].to_numpy(int), size, members)
    # what bounds the short streets beside their facades
    farthest = None
    if limits is not None:
        images = limits[limits["source"] == IMAGE]
        facades = _farther(facades, images, "row", out)
        limits = member_limits(limits, table["arc"].to_numpy(int), members)
        farthest = limits[limits["source"] == IMAGE]
    if stored is not None:
        far = known.assign(limit=highest(known))
        facades = _farther(facades, far, "row", out)
        farthest = pd.concat(
            [farthest, stored.parts.assign(limit=highest(stored.parts))]
        )
        shapes = _without_small_holes(shapes, shapes)
    shapes = trim_short_streets(shapes, short, facades, half)
    shapes = attached_parts(shapes, short)

    # junctions, then squares that absorb what they cover
    count, junctions = junction_polygons(
        lines, table, pairs, ends, solid, shapes, options
    )
    if stored is None:
        squares, shapes, junctions = _find_squares(
            *(streets, obstacles, parks, drawn, original, a, b, round_, names, solid),
            *(lines, table, ring, out, short, shapes, junctions),
        )
    else:
        squares = stored.squares
        _, shapes, junctions = absorb(squares, shapes, short, junctions)
    local, junctions = merge_overlaps(polygonal(simplified(junctions)))
    junctions = pd.DataFrame(
        {
            "troncons": pd.Series(count).groupby(local).sum().to_numpy(),
            "geometry": polygonal(junctions),
        }
    )
    if (ground is not None or stored is not None) and round_.any():
        halves, axes = own["half"].to_numpy(float)[round_], original[round_]
        found, number = _roundabouts(axes, a[round_], b[round_], halves, squares)
        core, halves = found["core"].to_numpy(), found["half"].to_numpy()
        rounds = np.full(len(found), None, dtype=object)
        if stored is not None:
            rounds = ring_polygons(axes, number, core, halves, arcs[round_], stored)
        if ground is not None:
            beside = shapes[~ring[out] & ~shapely.is_missing(shapes)]
            seen = roundabout_polygons(core, halves, beside, solid, ground, data.crs)
            rounds = np.where(shapely.is_missing(seen), rounds, seen)
        rounds = polygonal(simplified(without(rounds, squares)))
        kept = ~shapely.is_missing(rounds)
        if straight and kept.any():
            mine = np.flatnonzero((number >= 0) & kept[number])
            sides = ring_widths(
                axes[mine],
                core[number[mine]],
                rounds[number[mine]],
                halves[number[mine]],
            )
            sides = sides.assign(arc=arcs[round_][mine][sides["row"].to_numpy(int)])
            widths = pd.concat([widths, sides[widths.columns]], ignore_index=True)
        if not drawn_all:
            kept[:] = False
        if kept.any():
            rounds, count = rounds[kept], found["troncons"].to_numpy()[kept]
            junctions = _add_roundabouts(junctions, rounds, count)
            shapes = without(shapes, rounds)
    if not drawn_all:
        empty = pd.DataFrame({"row": [], "troncons": [], "geometry": []})
        return DrawnStreets(empty, junctions, squares, solid, widths)
    if stored is not None:
        others = np.r_[junctions["geometry"].to_numpy(), shapes, squares]
        junctions["geometry"] = polygonal(
            _without_small_holes(junctions["geometry"].to_numpy(), others)
        )
    # the carriageways stay, even narrow
    roads = shapely.buffer(original, own["half"].to_numpy(float))
    junctions["geometry"] = polygonal(
        without_spikes(junctions["geometry"].to_numpy(), roads)
    )
    shapes = polygonal(simplified(shapes))
    squares = polygonal(simplified(squares))

    # the merged streets are given back to their own arcs, then nothing overlaps
    merged = np.isin(out, members["row"].to_numpy())
    pieces = split_streets(shapes[merged], out[merged], lines, members)
    arc = pieces["arc"].to_numpy(int)
    back = own.loc[arc]
    walls = back[["left", "right"]].to_numpy(float)
    if farthest is not None:
        walls = _farther(walls, farthest, "arc", arc)
    pieces = trim_short_streets(
        pieces["geometry"].to_numpy(),
        shapely.force_2d(data.geometry.to_numpy()[arc]),
        walls,
        back["half"].to_numpy(),
    )
    count = table["count"].to_numpy()
    chain = members.set_index("arc")["row"].reindex(arc).to_numpy(int)
    together = np.r_[count[out][~merged], count[chain]]
    arc = np.r_[table["arc"].to_numpy()[out][~merged], arc]
    shapes = np.r_[shapes[~merged], polygonal(pieces)]
    axes = shapely.force_2d(data.geometry.to_numpy()[arc])
    shapes = polygonal(share(shapes, axes, own.loc[arc, "half"].to_numpy()))
    shapes = polygonal(without_spikes(shapes, roads))
    # a part cut off its street does not belong to it
    shapes = attached_parts(shapes, axes)
    logger.info(
        "right of way: %d streets, %d junctions, %d squares",
        len(arc),
        len(junctions),
        len(squares),
    )
    res = pd.DataFrame({"row": arc, "troncons": together, "geometry": shapes})
    if ground is not None:
        res = res.join(_limit_quality(limits), on="row")
    return DrawnStreets(res, junctions, squares, solid, widths)


def _bridge_polygons(
    streets, rows: np.ndarray, polygons: np.ndarray, others: list[tuple]
) -> np.ndarray:
    """Polygons of the bridges (row numbers in streets.data) without the ones they
    join at their ends; they stay over what they cross.

    others are the pairs of row numbers and polygons of the streets on the ground,
    the row numbers None for the junctions and squares."""
    data = streets.data
    nodes = data[[streets.source, streets.target]].to_numpy()
    lines = shapely.force_2d(data.geometry.to_numpy()[rows])
    res = polygons
    for owners, shapes in others:
        i, j = shapely.STRtree(shapes).query(res, predicate="intersects")
        if owners is None:
            tips = [shapely.get_point(lines[i], end) for end in (0, -1)]
            joined = [shapely.dwithin(tip, shapes[j], 0.1) for tip in tips]
            joined = np.logical_or(*joined)
        else:
            a, b = nodes[rows[i]], nodes[owners[j]]
            joined = (a[:, :, None] == b[:, None, :]).any(axis=(1, 2))
        pairs = pd.DataFrame({"row": i[joined], "polygon": j[joined]})
        res = gh.remove_polygons(
            gpd.GeoSeries(res), gpd.GeoSeries(shapes), pairs, THREADS
        ).to_numpy()
    return polygonal(res)


def _with_bridges(
    streets, rows: np.ndarray, polygons: np.ndarray, drawing: DrawnStreets
) -> pd.DataFrame:
    """The streets of a drawing and the bridges, without what they join"""
    found, junctions = drawing.streets, drawing.junctions
    others = [
        (found["row"].to_numpy(int), found["geometry"].to_numpy()),
        (None, junctions["geometry"].to_numpy()),
        (None, drawing.squares),
    ]
    decks = _bridge_polygons(streets, rows, polygons, others)
    decks = pd.DataFrame({"row": rows, "troncons": 1, "geometry": decks})
    return pd.concat([found, decks], ignore_index=True)


def right_of_way(
    streets,
    places: gpd.GeoDataFrame | None = None,
    overlap: bool = True,
    obstacles: gpd.GeoDataFrame | None = None,
    gap: float = 10.0,
    opening: float = 50.0,
    junctions: JunctionOptions | None = None,
    ground: Ground | None = None,
    **widths,
) -> gpd.GeoDataFrame:
    """Polygons of the minimum and maximum right-of-way, see
    Streets.right_of_way"""
    options = {"gap": gap, "opening": opening, "junctions": junctions}
    options |= {"ground": ground} | widths
    return draw_right_of_way(streets, places, overlap, obstacles, **options)[0]


def draw_right_of_way(
    streets,
    places: gpd.GeoDataFrame | None,
    overlap: bool,
    obstacles: gpd.GeoDataFrame | None,
    gap: float,
    opening: float,
    junctions: JunctionOptions | None,
    ground: Ground | None,
    straight: bool = False,
    **widths,
) -> tuple[gpd.GeoDataFrame, DrawnStreets]:
    """Polygons of right_of_way and the streets they come from, see
    _facade_right_of_way for straight"""
    data = streets.data
    if obstacles is None:
        raise ValueError(
            "right_of_way needs the obstacles, or the columns of add_right_of_way"
        )
    for name, other in (("obstacles", obstacles), ("places", places)):
        if other is not None and other.crs != data.crs:
            raise ValueError(f"{name} and streets must have the same CRS")
    places, parks = split_places(places)
    lines = shapely.force_2d(data.geometry.to_numpy())
    measured = right_of_way_streets(streets)
    high = streets._level().gt(0).to_numpy(bool)
    # the bridges touch no facade
    rows = np.flatnonzero(measured & ~high)
    axes = gpd.GeoSeries(lines[rows], index=rows, crs=data.crs)
    facades = facade_distances(axes, obstacles.geometry)
    parts = side_widths(streets, measured, facades, **widths)

    def frame(emprise, geometry, rows=None, **columns) -> gpd.GeoDataFrame:
        res = gpd.GeoDataFrame(
            {"emprise": [emprise] * len(geometry), **columns},
            geometry=geometry,
            crs=data.crs,
        )
        if rows is None:
            return res
        res.insert(0, "arc", data.index.to_numpy()[rows])
        for name in ("cleabs", "nom_voie"):
            if name in data:
                res[name] = data[name].iloc[rows].to_numpy()
        return res

    rows, polygons = _side_polygons(lines, parts, "mini")
    polygons = closed(polygons)
    # holes are artefacts, except inside loops
    filled = ~shapely.is_closed(lines[rows])
    polygons[filled] = without_holes(polygons[filled])
    if not overlap:
        polygons = _without_overlaps(polygonal(polygons))
    polygons = polygonal(polygons)
    frames = [frame("mini", polygons, rows)]
    bridges, decks = rows[high[rows]], polygons[high[rows]]

    squares = np.array([], dtype=object)
    if places is not None:
        squares = shapely.force_2d(places.geometry.to_numpy())
    drawing = _facade_right_of_way(
        streets,
        parts[~high[parts["arc"].to_numpy(int)]],
        obstacles,
        squares,
        parks,
        gap,
        opening,
        junctions or JunctionOptions(),
        ground,
        straight,
        facades,
    )
    found, crossings = drawing.streets, drawing.junctions
    covered = [found["geometry"].to_numpy(), crossings["geometry"].to_numpy()]
    covered = np.concatenate([*covered, drawing.solid])
    if len(bridges):
        found = _with_bridges(streets, bridges, decks, drawing)
    others = found.drop(columns=["row", "geometry"])
    frames.append(
        frame(
            "maxi" if ground is None else "reelle",
            found["geometry"].to_numpy(),
            found["row"].to_numpy(int),
            **{name: others[name].to_numpy() for name in others},
        )
    )
    frames.append(
        frame(
            "carrefour",
            crossings["geometry"].to_numpy(),
            troncons=crossings["troncons"].to_numpy(),
        )
    )
    frames.append(frame("place", drawing.squares))

    # the squares drawn away from the streets of a square; a symbol is not the outline
    # of a square
    drawn = shapely.area(squares) >= SYMBOL
    tree = shapely.STRtree(drawing.squares)
    drawn[tree.query(squares, predicate="intersects")[0]] = False
    if drawn.any():
        shapes = without(squares[drawn], covered)
        res = frame("place", polygonal(shapes))
        if "toponyme" in places:
            res["nom_voie"] = places["toponyme"].to_numpy()[drawn]
        frames.append(res)

    res = pd.concat(frames, ignore_index=True)
    # no crumbs of squares
    square = res["emprise"].eq("place").to_numpy()
    if square.any():
        cleaned = gh.clean_polygons(res.geometry[square], CRUMB, MIN_AREA)
        res.loc[square, "geometry"] = cleaned
    res = res[~(res.geometry.isna() | res.geometry.is_empty)]
    return gpd.GeoDataFrame(res.reset_index(drop=True), crs=data.crs), drawing


def stored_drawing(
    streets,
    stored: StoredWidths,
    junctions: JunctionOptions | None = None,
    ground: Ground | None = None,
    read: np.ndarray | None = None,
    measured: np.ndarray | None = None,
    drawn_all: bool = True,
    **widths,
) -> DrawnStreets:
    """Streets with the stored right-of-way: with ground, the widths read again in the
    images, only for the streets of read (and those they are joined to) if it is given.
    measured are the streets with a right-of-way, when they are known from a larger
    network. See _facade_right_of_way for drawn_all"""
    data = streets.data
    high = streets._level().gt(0).to_numpy(bool)
    if measured is None:
        measured = right_of_way_streets(streets)
    measured[stored.parts["arc"].to_numpy(int)] = True
    return _facade_right_of_way(
        streets,
        side_widths(streets, measured & ~high, **widths),
        gpd.GeoDataFrame(geometry=[], crs=data.crs),
        np.array([], dtype=object),
        np.array([], dtype=object),
        0.0,
        0.0,
        junctions or JunctionOptions(),
        ground,
        ground is not None,
        None,
        stored,
        read,
        drawn_all,
    )


def draw_stored(
    streets,
    stored: StoredWidths,
    junctions: JunctionOptions | None = None,
    ground: Ground | None = None,
    **widths,
) -> gpd.GeoDataFrame:
    """Polygons of the stored right-of-way, see stored_drawing"""
    drawing = stored_drawing(streets, stored, junctions, ground, **widths)
    data = streets.data
    lines = shapely.force_2d(data.geometry.to_numpy())
    high = streets._level().gt(0).to_numpy(bool)
    found = drawing.streets
    decks = stored.parts[high[stored.parts["arc"].to_numpy(int)]]
    if len(decks):
        rows, polygons = _side_polygons(lines, decks, "value")
        polygons = polygonal(without_holes(closed(polygons)))
        found = _with_bridges(streets, rows, polygons, drawing)

    rows = found["row"].to_numpy(int)
    count = [found["troncons"], drawing.junctions["troncons"]]
    names = ["reelle", "carrefour", "place"]
    shapes = [found["geometry"], drawing.junctions["geometry"], drawing.squares]
    size = [len(x) for x in shapes]
    res = pd.DataFrame(
        {
            "arc": pd.Series(data.index.to_numpy()[rows]).reindex(range(sum(size))),
            "emprise": np.repeat(names, size),
            "troncons": pd.concat(count, ignore_index=True).reindex(range(sum(size))),
        }
    )
    for name in ("cleabs", "nom_voie"):
        if name in data:
            values = data[name].iloc[rows].reset_index(drop=True)
            res[name] = values.reindex(range(sum(size)))
    res = gpd.GeoDataFrame(res, geometry=np.concatenate(shapes), crs=data.crs)
    res = res[~(res.geometry.isna() | res.geometry.is_empty)].reset_index(drop=True)
    longest = (junctions or JunctionOptions()).tram
    return _with_trams(streets, res, widths.get("tram_width", TRAM_WIDTH), longest)


def _tram_bands(
    streets, polygons: gpd.GeoSeries, width: float, longest: float
) -> gpd.GeoSeries:
    """Bands around the trams on the ground between two polygons, as in the turns: up
    to longest, in metres, with width for each track"""
    data = streets.data
    none = gpd.GeoSeries([], crs=data.crs)
    columns = {"nature_detaillee", "nombre_de_voies", "position_par_rapport_au_sol"}
    if not columns <= set(data) or not len(polygons) or longest <= 0:
        return none
    trams = data["nature_detaillee"].eq("Tramway").fillna(False).to_numpy(bool)
    trams = data[trams].reset_index(drop=True)
    if not len(trams):
        return none
    parts = intervals(trams, "position_par_rapport_au_sol")
    parts = parts[pd.to_numeric(parts["value"]).fillna(0).eq(0)].reset_index(drop=True)
    lines = trams.geometry.force_2d().iloc[parts["arc"]].reset_index(drop=True)
    lines = gh.line_substrings(lines, parts["start"], parts["end"])
    left = gh.remove_polygons(lines, polygons, threads=THREADS).dropna()
    left = shapely.get_parts(shapely.line_merge(shapely.union_all(left.to_numpy())))
    left = left[(shapely.length(left) > 1) & (shapely.length(left) <= longest)]
    tree = shapely.STRtree(polygons.to_numpy())
    for end in (0, -1):
        at, _ = tree.query(shapely.get_point(left, end), "dwithin", distance=TOUCH)
        left = left[np.unique(at)]
    if not len(left):
        return none
    arc = shapely.STRtree(trams.geometry.to_numpy()).nearest(
        shapely.line_interpolate_point(left, 0.5, normalized=True)
    )
    tracks = trams["nombre_de_voies"].astype("float64").fillna(1).clip(1)
    half = tracks.to_numpy(float)[arc] * width / 2
    # the round ends fill the corners between a band and the polygons
    bands = gpd.GeoSeries(shapely.buffer(left, half), crs=data.crs)
    near = bands.sindex.query(bands, "dwithin", distance=2 * TOUCH)
    bands = gh.union_by_group(bands, components(*near, len(bands)), THREADS)
    bands = gpd.GeoSeries(closed(bands.to_numpy()), crs=data.crs)
    return gh.remove_polygons(bands, polygons, threads=THREADS)


def _with_trams(
    streets, drawn: gpd.GeoDataFrame, width: float, longest: float
) -> gpd.GeoDataFrame:
    """The polygons with the trams between them: in the junction or the square that
    they touch the most, else in a junction of their own"""
    bands = _tram_bands(streets, drawn.geometry, width, longest)
    bands = gpd.GeoSeries(polygonal(bands.to_numpy()), crs=drawn.crs).dropna()
    bands = bands.reset_index(drop=True)
    if not len(bands):
        return drawn
    shared = np.flatnonzero(drawn["emprise"].isin(["carrefour", "place"]))
    shapes = drawn.geometry.to_numpy().copy()
    i, j = shapely.STRtree(shapes[shared]).query(
        bands.to_numpy(), "dwithin", distance=SLIT
    )
    edge = shapely.buffer(bands.to_numpy()[i], SLIT)
    touch = shapely.area(shapely.intersection(edge, shapes[shared[j]]))
    pairs = pd.DataFrame({"band": i, "row": shared[j], "touch": touch})
    pairs = pairs.sort_values("touch", ascending=False).drop_duplicates("band")
    for row, band in pairs.groupby("row")["band"]:
        shapes[row] = shapely.union_all([shapes[row], *bands.iloc[band]])
    rows = pairs["row"].unique()
    shapes[rows] = closed(shapes[rows])
    drawn = drawn.set_geometry(gpd.GeoSeries(shapes, drawn.index, crs=drawn.crs))
    alone = bands.drop(pairs["band"])
    if not len(alone):
        return drawn
    alone = gpd.GeoDataFrame(
        {"emprise": "carrefour"}, geometry=alone, index=alone.index
    )
    alone = alone.reindex(columns=drawn.columns).astype(
        {x: t for x, t in drawn.dtypes.items() if x in ("arc", "cleabs", "nom_voie")}
    )
    return pd.concat([drawn, alone], ignore_index=True)
