"""Right-of-way read on the cadastral blocks: the public space is the void between them.

A street is settled where a block bounds each of its sides, at the distance it has in
its middle. The rest of the void around the axes is the squares and the junctions. No
ray is cast. The junctions, and what the blocks do not bound, are left to the facades
and to the images."""

import logging
from dataclasses import dataclass

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pandasgraph import node_groups

from urbanstreets.facades import right_of_way_streets
from urbanstreets.geometry import THREADS, without
from urbanstreets.rightofway import side_widths
from urbanstreets.segments import (
    cut_parts,
    segment_intervals,
    slopes,
    straight_limits,
)
from urbanstreets.utils import PLACE_NAME, on_roundabout, street_names

logger = logging.getLogger(__name__)

LEFT_RIGHT = ["left", "right"]
# parts of the streets measured at once, and farthest block of a street, in metres
STEP, FAR = 2.0, 30.0
# width counted for a side without block, to tell a street from a square, in metres
OPEN = 60.0
# a street is not wider than in its middle, within this tolerance, in metres
TOLERANCE = 1.5
# opening ignored along a street, and shortest street between two openings, in metres
OPENING, SHORTEST = 15.0, 6.0
# overlap of two streets side by side, so that their limits leave no gap, in metres
OVERLAP = 0.3
# extent of a square from the axes, and alley not followed from it, in metres
REACH, ALLEY = 60.0, 5.0
# share of the outline of a void bounded by blocks and streets
CLOSED = 0.9
# a square is this times wider than the streets it joins, and at least this wide (m)
WIDER, WIDE = 1.5, 25.0
# a void around a roundabout is a square from this width, without a name, in metres
ROUNDABOUT = 40.0
# largest angle between two carriageways side by side, and between a bridge and the
# street it extends, in degrees
ASIDE = 30.0
# blocks cut around the streets: on the whole width of a street drawn inside a parcel,
# when more than INSIDE of it is, and on a strip of the others, in metres
INSIDE, CLEAR, STRIP = 0.05, 25.0, 0.5


@dataclass(frozen=True)
class SettledStreets:
    """Result of settled_streets: ``parts`` of the sides (``arc``, ``side``, ``start``,
    ``end``, ``value`` and ``slope``, as StoredWidths) of the settled streets and decks,
    ``inside``, the parts of the streets in a square (``arc``, ``start`` and ``end``),
    ``squares``, and ``area``, the polygons of the settled streets and of the voids"""

    parts: pd.DataFrame
    inside: pd.DataFrame
    squares: np.ndarray
    area: np.ndarray

    def __len__(self) -> int:
        return self.parts["arc"].nunique()

    def __repr__(self) -> str:
        return f"SettledStreets({len(self)} streets, {len(self.squares)} squares)"


def open_blocks(blocks: gpd.GeoSeries, lines: gpd.GeoSeries) -> gpd.GeoSeries:
    """The blocks as obstacles: without the streets inside them, as an obstacle that
    crosses an axis is not one"""
    i, j = blocks.sindex.query(lines, predicate="intersects")
    axes, shapes = lines.to_numpy(), blocks.to_numpy()
    length = shapely.length(shapely.intersection(axes[i], shapes[j]))
    inside = np.bincount(i, length, len(lines)) > INSIDE * shapely.length(axes)
    strips = shapely.buffer(axes, np.where(inside, CLEAR, STRIP), cap_style="flat")
    parts = shapely.get_parts(without(shapes, strips))
    parts = parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON]
    return gpd.GeoSeries(parts, crs=blocks.crs)


def _groups(first, second, index: pd.Index) -> pd.Series:
    """Group of each label of index joined by the pairs, alone without a pair"""
    found = node_groups(np.asarray(first), np.asarray(second)).reindex(index)
    return found.fillna(pd.Series(index, index)).astype("int64")


def _joined(
    data: gpd.GeoDataFrame, ends: pd.DataFrame, rows: np.ndarray, square: np.ndarray
) -> tuple[gpd.GeoSeries, pd.DataFrame]:
    """One line for the streets (rows) that only follow each other, and its members as
    in join_streets. A street named as a square only joins another one"""
    nodes = pd.concat([ends["source"].iloc[rows], ends["target"].iloc[rows]])
    nodes = nodes.set_axis(np.r_[rows, rows])
    two = nodes[nodes.map(nodes.value_counts()).eq(2)].sort_values(kind="stable")
    first, second = two.index.to_numpy()[::2], two.index.to_numpy()[1::2]
    same = square[first] == square[second]
    group = _groups(first[same], second[same], pd.Index(rows))
    group = group.sort_values(kind="stable")
    arcs = shapely.force_2d(data.geometry.to_numpy()[group.index])
    code = np.unique(group, return_inverse=True)[1]
    merged = shapely.line_merge(shapely.multilinestrings(arcs, indices=code))
    lines = gpd.GeoSeries(merged, crs=data.crs).explode(ignore_index=True)

    # the line of each street, its place on it and its direction
    middle = shapely.line_interpolate_point(arcs, 0.5, normalized=True)
    after = shapely.line_interpolate_point(arcs, 0.51, normalized=True)
    i, j = lines.sindex.query(middle, predicate="dwithin", distance=0.01)
    _, one = np.unique(i, return_index=True)
    # two arcs drawn at the same place have one line
    used, row = np.unique(j[one], return_inverse=True)
    lines = lines.iloc[used].reset_index(drop=True)
    line, size = lines.to_numpy()[row], shapely.length(arcs)
    at = shapely.line_locate_point(line, middle)
    members = {"row": row, "arc": group.index, "start": at - size / 2, "size": size}
    back = shapely.line_locate_point(line, after) < at
    return lines, pd.DataFrame(members | {"back": back})


def _usual(parts: pd.DataFrame) -> pd.DataFrame:
    """Usual distance of each side of the lines: the median of the 40 % in the middle,
    NaN when most of it has nothing within FAR"""
    size = parts.groupby("line")["end"].transform("max")
    middle = (parts["start"] + parts["end"] - size).abs() <= np.maximum(
        0.4 * size, STEP
    )
    inner = parts[middle].fillna(dict.fromkeys(LEFT_RIGHT, np.inf))
    res = inner.groupby("line")[LEFT_RIGHT].median()
    return res.where(res <= FAR)


def _measure(
    lines: gpd.GeoSeries, blocks: gpd.GeoSeries
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Distance to the blocks by parts of the lines, usual distance of each side, the
    sides without block, which go to the axis beside them, as between two
    carriageways, and the distance to this axis where it comes before the block"""
    parts = gh.side_distances(lines, blocks.boundary, STEP, FAR + TOLERANCE)
    usual = _usual(parts)
    # an axis behind the blocks does not count: the void is shared in its middle
    reach = 2 * (usual.max(axis=1, skipna=False) + TOLERANCE)
    reach = reach.reindex(lines.index).fillna(np.inf).clip(upper=FAR + TOLERANCE)
    axes = gh.side_distances(lines, lines, STEP, reach, on_line=False)
    beside = _usual(axes)
    bare, before = usual.isna(), beside < usual
    keys = ["line", "start"]
    axes = axes.set_index(keys).reindex(pd.MultiIndex.from_frame(parts[keys]))
    axes = axes[LEFT_RIGHT].set_axis(parts.index)
    free, before = (x.loc[parts["line"]].to_numpy() for x in (bare, before))
    parts[LEFT_RIGHT] = parts[LEFT_RIGHT].where(~free, axes)
    parts[["left_axis", "right_axis"]] = axes.where(before)
    return parts, usual.fillna(beside), bare


def _runs(line: pd.Series, flag: pd.Series) -> pd.Series:
    """Number of each run of following parts of a line with the same flag"""
    return (line.ne(line.shift()) | flag.ne(flag.shift())).cumsum()


def _is_street(parts: pd.DataFrame, usual: pd.DataFrame, void: pd.Series) -> pd.Series:
    """Flag of the parts not wider than the middle of their line. void are the lines
    that are in a square. The short openings of a street are in it, and the short
    streets between two openings are not"""
    line, size = parts["line"], parts.groupby("line")["end"].transform("max")
    void = void.loc[line].to_numpy()
    res = (parts[LEFT_RIGHT] <= usual.loc[line].to_numpy() + TOLERANCE).all(axis=1)
    res &= ~void
    for value, longest in ((False, OPENING), (True, SHORTEST)):
        run = parts.groupby(_runs(line, res))
        start, end = run["start"].transform("min"), run["end"].transform("max")
        turned = res.eq(value) & (end - start < longest)
        if not value:
            turned &= (start > 0) & (end < size) & ~void
        res = res ^ turned
    return res


def _beside_void(pieces: pd.DataFrame, axes: gpd.GeoSeries, bands) -> pd.Series:
    """Flag of the streets that are not one: most of their length is beside the axis
    of a square, or they lean on a carriageway whose other side is open. From one
    carriageway to the next one"""
    some = pieces.index[pieces["settled"]]
    i, j = axes.sindex.query(bands[some], predicate="intersects")
    pairs = pd.DataFrame({"row": some[i], "other": axes.index[j]})
    pairs = pairs[pairs["row"].ne(pairs["other"])]
    way = gh.line_vectors(axes)
    way = pd.Series(np.asarray(gh.bearing(way["dx"], way["dy"]), float), axes.index)
    one, other = (way[pairs[x]].to_numpy() for x in ("row", "other"))
    turn = np.asarray(gh.angle_diff(one, other, symmetric=True), dtype=float)
    pairs = pairs[turn < ASIDE]
    beside = shapely.intersection(
        axes[pairs["other"]].to_numpy(), bands[pairs["row"]].to_numpy()
    )
    share = shapely.length(beside) / axes.length[pairs["row"]].to_numpy()
    square = pairs["other"].map(pieces["square"])
    leaning = pairs["row"].map(pieces["leaning"])
    opened = pieces[LEFT_RIGHT].isna().any(axis=1)
    res = pd.Series(False, pieces.index)
    while True:
        counted = square | leaning & pairs["other"].map(opened | res)
        total = pd.Series(share[counted]).groupby(pairs["row"][counted].to_numpy())
        new = res | total.sum().reindex(pieces.index).ge(0.5)
        if new.equals(res):
            return res
        res = new


def _bridge_widths(
    bridges: gpd.GeoSeries,
    mini: pd.Series,
    ground: gpd.GeoSeries,
    usual: pd.DataFrame,
    blocks: gpd.GeoSeries,
) -> pd.DataFrame:
    """Width of each side of the bridges: the narrowest of the streets they extend and
    of the void, when the blocks follow the bridge, and at least the minimum"""

    def ends(lines):
        size, values = lines.length, lines.to_numpy()
        frames = []
        for end, way in enumerate(
            (gh.line_vectors(lines, 10.0, 0.0), gh.line_vectors(lines, size - 10, size))
        ):
            out = np.asarray(gh.bearing(way["dx"], way["dy"]), dtype=float)
            table = {"line": lines.index, "end": end, "bearing": out}
            points = shapely.get_point(values, -end)
            frames.append(gpd.GeoDataFrame(table, geometry=points, crs=lines.crs))
        return pd.concat(frames, ignore_index=True)

    mine = ends(bridges)
    other = ends(ground).join(usual, on="line").dropna(subset=LEFT_RIGHT)
    i, j = other.sindex.query(mine.geometry, predicate="dwithin", distance=0.2)
    mine, other = (x.iloc[y].reset_index(drop=True) for x, y in ((mine, i), (other, j)))
    turn = np.asarray(gh.angle_diff(mine["bearing"], other["bearing"]), dtype=float)
    # the same direction when the end of one touches the start of the other
    same = mine["end"].ne(other["end"])
    widths = pd.DataFrame(
        {
            "left": other["left"].where(same, other["right"]),
            "right": other["right"].where(same, other["left"]),
        }
    )
    widths = widths[turn > 180 - ASIDE].groupby(mine["line"]).min()
    parts = gh.side_distances(bridges, blocks.boundary, STEP, FAR)
    void = parts.groupby("line")[LEFT_RIGHT].median()
    away = (parts[LEFT_RIGHT] - void.loc[parts["line"]].to_numpy()).abs()
    follows = (away <= TOLERANCE).groupby(parts["line"]).mean() >= 0.5
    widths = widths.reindex(bridges.index)
    return pd.DataFrame(
        {
            x: np.fmax(np.fmin(widths[x], void[x].where(follows[x])), mini)
            for x in LEFT_RIGHT
        }
    )


def _spans(pieces: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Pieces of the lines (``line``, ``start`` and ``end``, in metres) as parts of
    their streets: ``arc``, ``start`` and ``end`` from 0 to 1, and ``back``. The
    ``value`` is the one of the part, and the ``slope`` is by unit of these positions"""
    found = pieces.rename(columns={"line": "row"}).merge(
        members.rename(columns={"start": "from"}), on="row"
    )
    origin, size = found["from"], found["size"]
    start, end = (
        found[x].clip(origin, origin + size).to_numpy() for x in ("start", "end")
    )
    if "value" in found:
        found = cut_parts(found, start, end)
        found["slope"] *= size
    low, high = (start - origin) / size, (end - origin) / size
    back = found["back"].to_numpy(bool)
    found["start"] = np.where(back, 1 - high, low)
    found["end"] = np.where(back, 1 - low, high)
    found = found[(high - low) * found["size"] > 0.01]
    return found.drop(columns=["row", "from", "size"]).reset_index(drop=True)


def _sides(spans: pd.DataFrame) -> pd.DataFrame:
    """Parts of the sides of the streets from the spans of the widths of the lines
    (``side``, ``value`` and ``slope``), turned for a street read backwards"""
    way = np.where(spans["back"], -1, 1)
    res = spans.assign(side=way * spans["side"], slope=way * slopes(spans))
    res = res[res["value"].notna()].drop(columns="back")
    return res.sort_values(["arc", "side", "start"], ignore_index=True)


def _street_widths(
    parts: pd.DataFrame, usual: pd.DataFrame, bare: pd.DataFrame, mini: pd.Series
) -> pd.DataFrame:
    """Widths of the sides of the settled streets (``piece`` of parts), as straight
    segments: ``line``, ``side``, ``start``, ``end``, ``value`` and ``slope``, in
    metres, without the side of another carriageway without block. Two streets between
    the same blocks share their void in its middle"""
    line, piece = parts["line"], parts["piece"].to_numpy(int)
    low = mini.loc[line].to_numpy()
    size = (parts["end"] - parts["start"]).to_numpy()
    middle = ((parts["start"] + parts["end"]) / 2).to_numpy()
    groups = parts.groupby("piece")
    cut = pd.DataFrame({"begin": groups["start"].min(), "stop": groups["end"].max()})
    frames = []
    for side, name in zip((1, -1), LEFT_RIGHT, strict=True):
        most = usual.loc[line, name].set_axis(parts.index) + TOLERANCE
        value = np.fmin(parts[name].fillna(most - TOLERANCE), most)
        value = np.fmin(value, parts[f"{name}_axis"] / 2 + OVERLAP)
        value = np.maximum(value.to_numpy(float), low)
        limit, segment = straight_limits(value, piece, middle, size, low)
        limits = {"row": piece, "side": side, "position": middle, "limit": limit}
        found = segment_intervals(pd.DataFrame(limits | {"part": segment}), cut)
        found["line"] = groups["line"].first().loc[found["row"]].to_numpy()
        kept = ~bare.loc[found["line"], name].to_numpy()
        frames.append(found[kept].drop(columns="row"))
    return pd.concat(frames, ignore_index=True)


def _voids(
    rest: gpd.GeoSeries, blocks: gpd.GeoSeries, streets: gpd.GeoSeries, water
) -> tuple[gpd.GeoSeries, pd.Series, pd.Series]:
    """The voids around the axes that are not a street, whether they are closed by the
    blocks and the streets, and the void of each axis"""
    walls = pd.concat([blocks, streets], ignore_index=True)
    around = gh.remove_polygons(rest.buffer(REACH), walls, threads=THREADS)
    voids = gh.touching_parts(around, rest, 0.1).dropna()
    # a void with the axis of another one is the same: few pairs are left to compare
    middle = rest[voids.index].interpolate(0.5, normalized=True)
    first, second = (voids.index[x] for x in voids.sindex.query(middle, "intersects"))
    group = _groups(first, second, voids.index).to_numpy()
    i, j = voids.sindex.query(voids, predicate="intersects")
    left = (i < j) & (group[i] != group[j])
    i, j = i[left], j[left]
    shapes = voids.to_numpy()
    same = shapely.area(shapely.intersection(shapes[i], shapes[j])) > 1
    first = first.append(voids.index[i[same]])
    second = second.append(voids.index[j[same]])
    owner = _groups(first, second, voids.index)
    voids = gh.union_by_group(voids, owner, THREADS)
    edge = voids.boundary
    free = gh.remove_polygons(edge, walls.buffer(0.2, quad_segs=2), threads=THREADS)
    closed = free.length / edge.length <= 1 - CLOSED
    # a river is not in the street, a pool is in its square
    if len(water):
        pools = np.unique(water.sindex.query(voids, predicate="contains")[1])
        voids = gh.remove_polygons(voids, water.drop(water.index[pools]))
    kept = rest.buffer(ALLEY, cap_style="flat")
    voids = gh.remove_spikes(voids, ALLEY, kept=kept, threads=THREADS)
    # an invalid void may come back with lines, which have no inscribed circle
    voids = gh.clean_polygons(voids, threads=THREADS)
    voids = voids[~(voids.isna() | voids.is_empty)]
    return voids, closed[voids.index], owner[owner.isin(voids.index)]


def _find_squares(
    voids: gpd.GeoSeries, rest: gpd.GeoSeries, bits: pd.DataFrame
) -> tuple[gpd.GeoSeries, pd.Series]:
    """Squares among the voids, and the void of each axis: one with several names of
    squares is shared between them. bits has one row by axis of rest: ``void``,
    ``size``, ``name`` (of a square), ``walk`` (not open to all cars),
    ``ring`` (of a roundabout) and ``widest`` (width of the streets that reach it)"""
    void = bits["void"].astype("string")
    voids = voids.set_axis(voids.index.astype("string"))
    named = bits["name"].notna()
    several = named & (bits.groupby("void")["name"].transform("nunique") > 1)
    if several.any():
        mine = bits[several]
        parts = gh.nearest_parts(voids, rest[mine.index], void[several])
        key = void[several] + " " + mine["name"]
        found = parts.notna()
        parts = gh.union_by_group(parts[found], key[found])
        whole = voids[~voids.index.isin(void[several])]
        voids = pd.concat([whole, parts])
        void = key.reindex(bits.index).fillna(void)
    table = bits.assign(
        named=bits["size"].where(named, 0), walk=bits["size"].where(bits["walk"], 0)
    )
    table = table.groupby(void).agg(
        {"size": "sum", "named": "sum", "walk": "sum", "widest": "max", "ring": "any"}
    )
    table = table.reindex(voids.index)
    circle = shapely.maximum_inscribed_circle(voids.to_numpy())
    circle = 2 * shapely.length(circle)
    square = circle > WIDER * table["widest"].fillna(0)
    square |= table[["named", "walk"]].max(axis=1) > table["size"] / 2
    # a roundabout is read in the images, unless it is the middle of a large square
    small = table["ring"].eq(True) & table["named"].eq(0) & (circle < ROUNDABOUT)
    square &= ~small
    return voids[square & (circle > WIDE)], void


def settled_streets(
    streets, blocks: gpd.GeoSeries, water: gpd.GeoSeries, **widths
) -> SettledStreets:
    """Streets, squares and bridges bounded by the blocks.

    Parameters
    ----------
    streets : Streets
        Network, with the columns of the filter.
    blocks : geopandas.GeoSeries
        Polygons of the blocks, in the CRS of the streets.
    water : geopandas.GeoSeries
        Water surfaces, out of the squares.
    **widths
        See rightofway.side_minimum.
    """
    data = streets.data
    blocks, water = (x.reset_index(drop=True).force_2d() for x in (blocks, water))
    measured = right_of_way_streets(streets)
    high = streets._level().gt(0).fillna(False).to_numpy(bool)
    # the two sides together: a tram on one side only widens this one
    low = side_widths(streets, measured, **widths).groupby("arc")["mini"].mean()
    public = streets.is_public_acces("vl").to_numpy(bool)
    names = street_names(data, public)
    square = names.str.match(PLACE_NAME, case=False).fillna(False).to_numpy(bool)
    nodes = data[[streets.source, streets.target]].reset_index(drop=True)
    nodes = nodes.set_axis(["source", "target"], axis=1)
    rows = np.flatnonzero(measured & ~high)
    if not len(rows) or not len(blocks):
        parts = pd.DataFrame(columns=["arc", "side", "start", "end", "value"])
        none = np.array([], dtype=object)
        return SettledStreets(parts, parts[["arc", "start", "end"]], none, none)

    # the streets, and what is as wide as in their middle
    lines, members = _joined(data, nodes, rows, square)
    of_line = members.assign(
        low=members["arc"].map(low).fillna(0), square=square[members["arc"]]
    )
    of_line = of_line.groupby("row")[["low", "square"]].max()
    parts, usual, bare = _measure(lines, blocks)
    void = usual.fillna(OPEN).sum(axis=1) > lines.length
    parts["street"] = _is_street(parts, usual, void | of_line["square"])
    parts["piece"] = (_runs(parts["line"], parts["street"]) - 1).to_numpy()
    pieces = parts.groupby("piece").agg(
        line=("line", "first"),
        street=("street", "first"),
        start=("start", "min"),
        end=("end", "max"),
    )
    pieces = pieces.join(usual, on="line").join(of_line, on="line")
    axes = gh.line_substrings(
        lines.loc[pieces["line"]].set_axis(pieces.index),
        pieces["start"],
        pieces["end"],
        normalized=False,
    )
    crossed = np.unique(blocks.sindex.query(axes, predicate="intersects")[0])
    pieces["settled"] = (
        pieces["street"]
        & ~np.isin(np.arange(len(pieces)), crossed)
        & (pieces["left"] + pieces["right"] >= 2 * pieces["low"] - 1)
    )
    pieces["leaning"] = bare.any(axis=1).loc[pieces["line"]].to_numpy()
    wide = {x: (pieces[x] + TOLERANCE).fillna(pieces["low"]) for x in LEFT_RIGHT}
    bands = gh.side_buffers(axes, wide["left"], wide["right"])
    other = _beside_void(pieces, axes, bands)
    for name in ("street", "settled"):
        pieces[name] &= ~other

    # the rest of the void
    rest = axes[~pieces["street"]]
    voids, closed, owner = _voids(rest, blocks, bands[pieces["street"]], water)
    middle = rest[owner.index].interpolate(0.5, normalized=True)
    arcs = data.geometry.iloc[rows].force_2d()
    i, j = arcs.sindex.query(middle, predicate="dwithin", distance=0.1)
    arc = pd.Series(rows[j], owner.index[i]).groupby(level=0).first()
    bits = pd.DataFrame({"void": owner, "size": rest.length[owner.index]})
    bits["arc"] = arc.reindex(bits.index)
    bits = bits.dropna(subset="arc").astype({"arc": int})
    at = bits["arc"].to_numpy()
    bits["walk"] = ~public[at]
    bits["name"] = names.str.lower().where(square).iloc[at].to_numpy()
    bits["ring"] = on_roundabout(data)[at]
    fast = np.zeros(len(data), dtype=bool)
    for name, value in (("type_autoroutier", True), ("nature_detaillee", "Bretelle")):
        if name in data:
            fast |= data[name].eq(value).fillna(False).to_numpy(bool)
    # a motorway has no block beside it: its void is read in the images
    motorway = pd.Series(fast[at]).groupby(bits["void"].to_numpy()).any()
    closed &= ~motorway.reindex(closed.index).eq(True)
    bits = bits[bits["void"].map(closed)]
    total = (pieces["left"] + pieces["right"])[pieces["street"]]
    i, j = axes[total.index].sindex.query(
        rest[bits.index], predicate="dwithin", distance=0.1
    )
    bits["widest"] = pd.Series(total.to_numpy()[j]).groupby(bits.index[i]).max()
    squares, void_of = _find_squares(voids[closed], rest, bits)

    # back to the streets
    within = void_of.index[void_of.isin(squares.index)]
    within = _spans(pieces.loc[within, ["line", "start", "end"]], members)
    found = _street_widths(
        parts[parts["piece"].map(pieces["settled"])], usual, bare, of_line["low"]
    )
    found = [_sides(_spans(found, members))]
    over = np.flatnonzero(measured & high)
    if len(over):
        bridges, decks = _joined(data, nodes, over, square)
        least = decks["arc"].map(low).fillna(0).groupby(decks["row"]).max()
        deck = _bridge_widths(bridges, least, lines, usual, blocks)
        deck = pd.concat(
            pd.DataFrame({"line": deck.index, "side": side, "value": deck[name]})
            for side, name in zip((1, -1), LEFT_RIGHT, strict=True)
        )
        deck = deck.assign(start=0.0, end=bridges.length.loc[deck["line"]].to_numpy())
        found.append(_sides(_spans(deck, decks)))
    # a dual carriageway only has the side of its traffic
    sides = side_widths(streets, measured, **widths)[["arc", "side"]]
    res = SettledStreets(
        pd.concat(found, ignore_index=True).merge(sides, on=["arc", "side"]),
        within[["arc", "start", "end"]],
        squares.to_numpy(),
        np.r_[bands[pieces["settled"]].to_numpy(), voids[closed].to_numpy()],
    )
    logger.info(
        "right of way: %d streets and %d squares bounded by the blocks",
        len(res),
        len(res.squares),
    )
    return res
