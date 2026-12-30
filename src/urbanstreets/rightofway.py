"""Right-of-way polygons of the streets, from the distances to the facades."""

import logging

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets.chains import join_streets, member_limits, split_streets
from urbanstreets.facadeline import facade_polygons
from urbanstreets.facades import links
from urbanstreets.geometry import (
    CRUMB,
    MIN_AREA,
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
from urbanstreets.ground import IMAGE, MINIMUM, Ground, roundabout_polygons
from urbanstreets.islands import ISLAND_COLUMNS, island_columns, square_cores
from urbanstreets.junctions import (
    JunctionOptions,
    junction_polygons,
    merge_overlaps,
    plan,
)
from urbanstreets.squares import absorb, join_around_buildings, square_polygons
from urbanstreets.utils import (
    MAIN_STREET,
    SYMBOL,
    carriageway_width,
    split_places,
    street_names,
)

logger = logging.getLogger(__name__)

# widths of the lanes of bikes by type, in metres, existing streets rather than
# design standards
BIKE_WIDTHS = {"Piste": 2.0, "Bande": 1.5, "Mixte": 2.0, "Voie verte": 3.0}
# lanes outside the carriageway when their offset is unknown
BIKE_OUTSIDE = ("Piste", "Mixte", "Voie verte")
# columns of add_facades copied to the polygons of the streets
QUALITY = (
    "part_ouverte_gauche",
    "part_ouverte_droite",
    "obstacle_gauche",
    "obstacle_droite",
)
# widest space for bikes and buses beside the carriageway, in metres: a lane
# farther away is another space, and does not widen the streets nor the junctions
BESIDE = 5.0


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


def _intervals(data: pd.DataFrame, name: str) -> pd.DataFrame:
    """Value of a linear column on each part of each arc, from 0 to 1, without
    gaps: columns arc (row number), start, end and value"""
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

    frames = [x for x in (whole, rules, gaps) if len(x)]
    res = pd.concat(frames, ignore_index=True)
    return res.astype({"arc": "int64", "start": "float64", "end": "float64"})


def side_widths(
    streets,
    lane_width: float = 3.0,
    bike_widths: dict | None = None,
    bus_width: float = 3.5,
) -> pd.DataFrame:
    """Minimum and maximum width of each side of the measured streets.

    The minimum is made of what is known: half the carriageway (lane_width by
    lane without a width), and the bike and bus lanes which do not go farther
    than BESIDE beyond it: a lane farther away is left out. A dual carriageway
    only covers the side of its traffic. The maximum is the distance to the
    facades; where nothing was touched, and in squares, it is the minimum. A
    facade closer than the minimum wins.

    Parameters
    ----------
    streets : Streets
        Streets with the columns of add_facades.
    lane_width : float, default 3
        Width of a lane for the streets without carriageway width, in metres.
    bike_widths : dict, optional
        Width by type of bike lane, BIKE_WIDTHS by default.
    bus_width : float, default 3.5
        Width of a bus lane, in metres.

    Returns
    -------
    pandas.DataFrame
        One row per part of a side: ``arc`` (row number in streets.data),
        ``side`` (1 left, -1 right), ``start``, ``end`` (from 0 to 1), ``mini``
        and ``maxi`` (distances from the axis, in metres).
    """
    data = streets.data
    if "recul_debut" not in data:
        raise ValueError("call add_facades before")
    bike_widths = BIKE_WIDTHS if bike_widths is None else bike_widths
    measured = data["recul_debut"].notna().to_numpy(bool)

    width = carriageway_width(data, lane_width)

    direction = data[streets.dir_vl]
    forward = direction.eq(streets.forward).fillna(False).to_numpy(bool)
    backward = direction.eq(streets.backward).fillna(False).to_numpy(bool)
    dual = _struct(data, "double_chaussee", ["decalage"])["decalage"]
    is_dual = dual.notna().to_numpy() & (forward ^ backward)
    offset = dual.astype("float64").fillna(0).to_numpy()
    traffic = np.where(forward, -1, 1)

    places = None
    if "place" in data:
        places = _intervals(data, "place")

    result, crossed = [], 0
    for side, suffix, lane in ((1, "gauche", "gauche"), (-1, "droite", "droit")):
        mini = width / 2
        mini = np.where(is_dual, offset + width / 2, mini)

        bike = _struct(data, f"amenagement_cyclable_{lane}", ["type", "decalage"])
        size = bike["type"].map(bike_widths).astype("float64").to_numpy()
        shift = bike["decalage"].astype("float64").to_numpy()
        outside = bike["type"].isin(BIKE_OUTSIDE).to_numpy()
        cycle_edge = np.where(
            np.isnan(shift),
            np.where(outside, mini + size, np.nan),
            shift + size / 2,
        )
        bus = _struct(data, f"voie_bus_{lane}", ["decalage"])["decalage"]
        bus_edge = bus.astype("float64").to_numpy() + bus_width / 2
        limit = mini + BESIDE
        for edge in (cycle_edge, bus_edge):
            mini = np.fmax(mini, np.where(edge <= limit, edge, np.nan))

        covered = measured & ~(is_dual & (traffic != side))
        part = _intervals(data, f"facade_{suffix}")
        if places is not None:
            # cut the parts of the facades at the limits of the squares
            cuts = pd.concat([part[["arc", "start"]], places[["arc", "start"]]])
            cuts = cuts.drop_duplicates().sort_values("start", kind="stable")
            for table, column in ((part, "value"), (places, "place")):
                table = table.rename(columns={"value": column})
                cuts = pd.merge_asof(
                    cuts,
                    table[["arc", "start", column]].sort_values("start"),
                    on="start",
                    by="arc",
                )
            cuts = cuts.sort_values(["arc", "start"])
            cuts["end"] = cuts.groupby("arc")["start"].shift(-1, fill_value=1.0)
            part = cuts[cuts["end"] - cuts["start"] > 1e-9]
        part = part[covered[part["arc"].to_numpy()]]

        arc = part["arc"].to_numpy()
        maxi = pd.to_numeric(part["value"], errors="coerce").to_numpy("float64")
        if places is not None:
            maxi = np.where(part["place"].notna().to_numpy(), np.nan, maxi)
        crossed += int((maxi < mini[arc]).sum())
        maxi = np.where(np.isnan(maxi), mini[arc], maxi)
        result.append(
            pd.DataFrame(
                {
                    "arc": arc,
                    "side": side,
                    "start": part["start"].to_numpy(),
                    "end": part["end"].to_numpy(),
                    "mini": np.minimum(mini[arc], maxi),
                    "maxi": maxi,
                }
            )
        )
    logger.info("right of way: %d parts with a facade within the minimum", crossed)
    return pd.concat(result, ignore_index=True)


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


def _street_table(streets, parts: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Lines and table of the measured streets, one row by arc (row number in
    streets.data), see join_streets"""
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

    walls = data[["facade_gauche", "facade_droite"]].iloc[arcs].astype("float64")
    table["left"], table["right"] = walls.to_numpy().T
    # the closest facades, the other side may be open
    table["wall"] = walls.min(axis=1).to_numpy()
    # only a street built on both sides has facades to reach across an opening
    table["built"] = walls.min(axis=1, skipna=False).to_numpy()
    cars = streets.is_full_acces("vl")
    cars &= data["recul_debut"].notna().astype(bool) & streets._level().eq(0)
    table["link"] = links(streets, cars).to_numpy()[arcs]
    return shapely.force_2d(data.geometry.to_numpy())[arcs], table


def _farther(facades: np.ndarray, limits: pd.DataFrame, key: str, rows) -> np.ndarray:
    """Facades on the left and on the right of some streets, or the farthest limit
    read in the images"""
    found = limits[limits["source"] == IMAGE]
    found = found.groupby([key, "side"])["limit"].max().unstack("side")
    found = found.reindex(index=rows, columns=[1, -1])
    return np.fmax(facades, found.to_numpy(float))


def _limit_quality(limits: pd.DataFrame) -> pd.DataFrame:
    """Quality columns of the streets measured with images, by arc"""
    limits = limits[~limits["square"]]
    groups = limits.groupby(["arc", "side"])["source"]
    res = {}
    for name, value in (("image", IMAGE), ("defaut", MINIMUM)):
        part = groups.agg(lambda x, value=value: (x == value).mean()).unstack("side")
        for side, suffix in ((1, "gauche"), (-1, "droite")):
            res[f"part_{name}_{suffix}"] = part.get(side)
    return pd.DataFrame(res)


def _roundabouts(
    lines: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    half: np.ndarray,
    squares: np.ndarray,
) -> pd.DataFrame:
    """Roundabouts that are not squares, from the axes of their arcs: ``core``, the
    hull of the axes, ``half`` width of the carriageway and number of ``troncons``"""
    number = components(a, b, int(max(a.max(), b.max())) + 1)[a]
    local = pd.factorize(number)[0]
    res = pd.Series(half).groupby(local).agg(half="max", troncons="size")
    axes = pd.Series(lines).groupby(local).agg(list)
    core = shapely.convex_hull([shapely.multilinestrings(x) for x in axes])
    res["core"] = core
    # an arc alone is not a roundabout, the others being out of the network
    kept = shapely.area(core) > MIN_AREA
    kept[shapely.STRtree(squares).query(core, predicate="intersects")[0]] = False
    return res[kept].reset_index(drop=True)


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


def _facade_right_of_way(
    streets,
    parts: pd.DataFrame,
    obstacles: gpd.GeoDataFrame,
    places: gpd.GeoDataFrame | None,
    parks: np.ndarray,
    gap: float,
    opening: float,
    options: JunctionOptions,
    ground: Ground | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Streets up to their facades, junctions and squares, without overlaps.

    Returns the streets (``row`` in streets.data, ``troncons``, ``geometry`` and,
    with ground, the columns of _limit_quality),
    the junctions (``troncons`` and ``geometry``), the squares and the obstacles
    that are not over a street."""
    data = streets.data
    if obstacles.crs != data.crs:
        raise ValueError("obstacles and streets must have the same CRS")
    drawn = np.array([], dtype=object)
    if places is not None:
        drawn = shapely.force_2d(places.geometry.to_numpy())
    original, table = _street_table(streets, parts)
    arcs = table["arc"].to_numpy()
    own = table.set_index("arc")[["left", "right", "half"]]
    ring = np.zeros(len(arcs), dtype=bool)
    if "nature_detaillee" in data:
        kind = data["nature_detaillee"].iloc[arcs]
        ring = kind.eq("Rond-point").fillna(False).to_numpy(bool)

    # the squares are looked for on the streets as they are
    names = street_names(data, streets.is_public_acces("vl").to_numpy(bool))
    names = names.iloc[arcs].reset_index(drop=True)
    codes = pd.factorize(np.r_[table["source"], table["target"]])[0]
    a, b, round_ = codes[: len(arcs)], codes[len(arcs) :], ring

    # streets only following each other are one, cut into junctions
    flags = None
    if "place" in data:
        flags = _intervals(data, "place").sort_values(["arc", "start"])
        rows = pd.Series(np.arange(len(arcs)), index=arcs)
        flags = flags.assign(arc=flags["arc"].map(rows)).dropna(subset=["arc"])
        flags = flags.astype({"arc": int})
    lines, table, flags, ring, members = join_streets(original, table, flags, ring)
    table, pairs = plan(lines, table, ring, options)

    # the streets between the junctions, up to their facades
    size = shapely.length(lines)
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
    if flags is not None:
        flags = flags[flags["arc"].isin(out)]
    # a side without polygon is known by the other one
    sides = table[[1, -1]].to_numpy(float)
    sides = np.where(np.isnan(sides), table[["half"]].to_numpy(float), sides)
    shapes, ends, solid, limits = facade_polygons(
        short,
        cut.assign(ring=ring[out]).reset_index(drop=True),
        obstacles.geometry,
        flags,
        lines,
        sides,
        gap=gap,
        opening=opening,
        ground=ground,
    )
    shapes = polygonal(simplified(closed(shapes)))
    facades = table[["left", "right"]].to_numpy(float)[out]
    half = table["half"].to_numpy()[out]
    if limits is not None:
        facades = _farther(facades, limits, "row", out)
        limits = member_limits(limits, table["arc"].to_numpy(int), lines, members)
    shapes = trim_short_streets(shapes, short, facades, half)
    shapes = attached_parts(shapes, short)

    # junctions, then squares that absorb what they cover
    count, junctions = junction_polygons(
        lines, table, pairs, ends, solid, shapes, options
    )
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
    local, junctions = merge_overlaps(polygonal(simplified(junctions)))
    junctions = pd.DataFrame(
        {
            "troncons": pd.Series(count).groupby(local).sum().to_numpy(),
            "geometry": polygonal(junctions),
        }
    )
    if ground is not None and round_.any():
        halves = own["half"].to_numpy(float)[round_]
        found = _roundabouts(original[round_], a[round_], b[round_], halves, squares)
        beside = shapes[~ring[out] & ~shapely.is_missing(shapes)]
        core, halves = found["core"].to_numpy(), found["half"].to_numpy()
        rounds = roundabout_polygons(core, halves, beside, solid, ground, data.crs)
        rounds = polygonal(simplified(without(rounds, squares)))
        kept = ~shapely.is_missing(rounds)
        if kept.any():
            rounds, count = rounds[kept], found["troncons"].to_numpy()[kept]
            junctions = _add_roundabouts(junctions, rounds, count)
            shapes = without(shapes, rounds)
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
    if limits is not None:
        walls = _farther(walls, limits, "arc", arc)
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
    if limits is not None:
        res = res.join(_limit_quality(limits), on="row")
    return res, junctions, squares, solid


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
    if ground is not None and obstacles is None:
        raise ValueError("ground needs the obstacles given to add_facades")
    parts = side_widths(streets, **widths)
    places, parks = split_places(places)
    data = streets.data
    lines = shapely.force_2d(data.geometry.to_numpy())

    def frame(emprise, geometry, rows=None, **columns) -> gpd.GeoDataFrame:
        res = gpd.GeoDataFrame(
            {"emprise": [emprise] * len(geometry), **columns},
            geometry=geometry,
            crs=data.crs,
        )
        if rows is None:
            return res
        res.insert(0, "arc", data.index.to_numpy()[rows])
        for name in ("cleabs", "nom_voie", *QUALITY):
            if name in data:
                res[name] = data[name].iloc[rows].to_numpy()
        return res

    def rectangles(kind) -> tuple[np.ndarray, np.ndarray]:
        rows, polygons = _side_polygons(lines, parts, kind)
        polygons = closed(polygons)
        # holes are artefacts, except inside loops
        filled = ~shapely.is_closed(lines[rows])
        polygons[filled] = without_holes(polygons[filled])
        if not overlap:
            polygons = _without_overlaps(polygonal(polygons))
        return rows, polygonal(polygons)

    squares = np.array([], dtype=object)
    if places is not None:
        squares = shapely.force_2d(places.geometry.to_numpy())
    # a symbol is not the outline of a square
    drawn = shapely.area(squares) >= SYMBOL

    rows, polygons = rectangles("mini")
    frames = [frame("mini", polygons, rows)]
    high = streets._level().gt(0).to_numpy(bool)
    bridges, decks = rows[high[rows]], polygons[high[rows]]
    if obstacles is None:
        rows, polygons = rectangles("maxi")
        frames.append(frame("maxi", polygons, rows))
        covered = polygons if not overlap else []
    else:
        options = junctions or JunctionOptions()
        below = parts[~high[parts["arc"].to_numpy(int)]]
        found, crossings, found_squares, solid = _facade_right_of_way(
            streets,
            below,
            obstacles,
            places,
            parks,
            gap,
            opening,
            options,
            ground,
        )
        covered = [found["geometry"].to_numpy(), crossings["geometry"].to_numpy()]
        covered = np.concatenate([*covered, solid])
        if len(bridges):
            # they touch no facade
            owners, shapes = found["row"].to_numpy(int), found["geometry"].to_numpy()
            others = [(owners, shapes), (None, crossings["geometry"].to_numpy())]
            others.append((None, found_squares))
            decks = _bridge_polygons(streets, bridges, decks, others)
            decks = pd.DataFrame({"row": bridges, "troncons": 1, "geometry": decks})
            found = pd.concat([found, decks], ignore_index=True)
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
        frames.append(frame("place", found_squares))
        # the squares drawn away from the streets of a square
        tree = shapely.STRtree(found_squares)
        drawn[tree.query(squares, predicate="intersects")[0]] = False

    if drawn.any():
        shapes = squares[drawn]
        if len(covered):
            shapes = without(shapes, covered)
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
    return gpd.GeoDataFrame(res.reset_index(drop=True), crs=data.crs)
