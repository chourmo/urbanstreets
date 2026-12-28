"""Right-of-way polygons of the streets, from the distances to the facades."""

import logging

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets.facadeline import SIMPLIFY, attached_parts, facade_polygons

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
# half width of the slits closed in a polygon, in metres
SLIT = 0.05
# smallest part or hole of a polygon, in m²
MIN_AREA = 1.0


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
    lane without a width), bike and bus lanes. A dual carriageway only covers
    the side of its traffic. The maximum is the distance to the facades; where
    nothing was touched, and in squares, it is the minimum. A facade closer than
    the minimum wins.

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

    def numbers(column, default=np.nan):
        if column not in data:
            return np.full(len(data), default)
        return data[column].astype("float64").fillna(default).to_numpy()

    lanes = np.maximum(numbers("nombre_de_voies", 1.0), 1.0)
    width = numbers("largeur_de_chaussee")
    width = np.where(width > 0, width, lanes * lane_width)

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
        from_axis = np.where(
            np.isnan(shift),
            np.where(outside, mini + size, np.nan),
            shift + size / 2,
        )
        bus = _struct(data, f"voie_bus_{lane}", ["decalage"])["decalage"]
        from_axis = np.fmax(from_axis, bus.astype("float64").to_numpy() + bus_width / 2)
        mini = np.fmax(mini, from_axis)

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


def _union(geometries: np.ndarray, group: np.ndarray, size: int) -> np.ndarray:
    """Union of the geometries of each group, None for a group without any"""
    res = np.full(size, None, dtype=object)
    if len(geometries):
        order = np.argsort(group, kind="stable")
        keys, local = np.unique(group[order], return_inverse=True)
        collections = shapely.geometrycollections(geometries[order], indices=local)
        res[keys] = shapely.buffer(collections, 0)
    return res


def _without_overlaps(polygons: np.ndarray) -> np.ndarray:
    """Give the area shared by polygons to the largest one"""
    rank = np.empty(len(polygons), dtype=int)
    rank[np.argsort(-shapely.area(polygons), kind="stable")] = np.arange(len(polygons))
    tree = shapely.STRtree(polygons)
    i, j = tree.query(polygons, predicate="intersects")
    keep = rank[j] < rank[i]
    others = _union(polygons[j[keep]], i[keep], len(polygons))
    cut = ~shapely.is_missing(others)
    res = polygons.copy()
    res[cut] = shapely.difference(polygons[cut], others[cut])
    return res


def _closed(geometries: np.ndarray) -> np.ndarray:
    """Close the slits left between the pieces of a union"""
    for distance in (SLIT, -SLIT):
        geometries = shapely.buffer(
            geometries, distance, join_style="mitre", mitre_limit=2
        )
    return geometries


def _without_holes(geometries: np.ndarray) -> np.ndarray:
    """Polygons or multipolygons filled, None without any area"""
    parts, index = shapely.get_parts(geometries, return_index=True)
    kept = (shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)
    parts = shapely.polygons(shapely.get_exterior_ring(parts[kept]))
    res = np.full(len(geometries), None, dtype=object)
    keys, local = np.unique(index[kept], return_inverse=True)
    res[keys] = shapely.multipolygons(parts, indices=local)
    return res


def _polygonal(geometries: np.ndarray) -> np.ndarray:
    """Valid polygons or multipolygons of the geometries, without the parts and
    holes smaller than MIN_AREA, None without any area"""
    parts, index = shapely.get_parts(shapely.make_valid(geometries), return_index=True)
    parts, sub = shapely.get_parts(parts, return_index=True)
    index = index[sub]
    kept = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) >= MIN_AREA)
    parts, index = parts[kept], index[kept]

    # drop the small holes, the first ring of a polygon is its outline
    rings, part = shapely.get_rings(parts, return_index=True)
    if len(rings):
        outline = np.r_[True, part[1:] != part[:-1]]
        big = outline | (shapely.area(shapely.polygons(rings)) >= MIN_AREA)
        parts = shapely.polygons(rings[big], indices=part[big])
    res = np.full(len(geometries), None, dtype=object)
    keys, local = np.unique(index, return_inverse=True)
    res[keys] = shapely.multipolygons(parts, indices=local)
    return res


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
    polygons = np.r_[both, _union(pieces[kept], local, len(others))]
    order = np.argsort(arcs)
    return arcs[order], polygons[order]


def _facade_line(
    streets,
    lines: np.ndarray,
    parts: pd.DataFrame,
    obstacles: gpd.GeoDataFrame,
    gap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Arcs (row numbers) and their polygon up to the line of the facades"""
    data = streets.data
    if obstacles.crs != data.crs:
        raise ValueError("obstacles and streets must have the same CRS")
    table = parts.groupby(["arc", "side"])["mini"].max().unstack("side")
    table = table.reindex(columns=[1, -1]).reset_index()
    arcs = table["arc"].to_numpy()
    for name, column in (("low", "recul_debut"), ("high", "recul_fin")):
        table[name] = data[column].iloc[arcs].astype("float64").to_numpy()
    for name in ("source", "target"):
        column = getattr(streets, name)
        table[name] = data[column].iloc[arcs].to_numpy(dtype="int64")
    places = None
    if "place" in data:
        places = _intervals(data, "place").sort_values(["arc", "start"])
    shapes = facade_polygons(
        lines[arcs], table, obstacles.geometry, _union, places, gap=gap
    )
    shapes = _polygonal(shapely.simplify(_closed(shapes), SIMPLIFY))
    shapes = attached_parts(shapes, lines[arcs])
    kept = ~shapely.is_missing(shapes)
    return arcs[kept], shapes[kept]


def right_of_way(
    streets,
    places: gpd.GeoDataFrame | None = None,
    overlap: bool = True,
    obstacles: gpd.GeoDataFrame | None = None,
    gap: float = 10.0,
    **widths,
) -> gpd.GeoDataFrame:
    """Polygons of the minimum and maximum right-of-way, see
    Streets.right_of_way"""
    parts = side_widths(streets, **widths)
    data = streets.data
    lines = shapely.force_2d(data.geometry.to_numpy())

    frames = []
    for kind in ("mini", "maxi"):
        if kind == "maxi" and obstacles is not None:
            arcs, polygons = _facade_line(streets, lines, parts, obstacles, gap)
        else:
            arcs, polygons = _side_polygons(lines, parts, kind)
            polygons = _closed(polygons)
            # holes are artefacts, except inside loops
            filled = ~shapely.is_closed(lines[arcs])
            polygons[filled] = _without_holes(polygons[filled])
        if not overlap:
            polygons = _without_overlaps(_polygonal(polygons))
        frame = gpd.GeoDataFrame(
            {"arc": data.index.to_numpy()[arcs], "emprise": kind},
            geometry=_polygonal(polygons),
            crs=data.crs,
        )
        for column in ("cleabs", "nom_voie", *QUALITY):
            if column in data:
                frame[column] = data[column].iloc[arcs].to_numpy()
        frames.append(frame)

    if places is not None and len(places):
        squares = shapely.force_2d(places.geometry.to_numpy())
        if not overlap and len(frames[1]):
            streets_area = frames[1].geometry.to_numpy()
            i, j = shapely.STRtree(streets_area).query(squares, predicate="intersects")
            others = _union(streets_area[j], i, len(squares))
            cut = ~shapely.is_missing(others)
            squares = squares.copy()
            squares[cut] = shapely.difference(squares[cut], others[cut])
        frame = gpd.GeoDataFrame(
            {"emprise": ["place"] * len(squares)},
            geometry=_polygonal(squares),
            crs=data.crs,
        )
        if "toponyme" in places:
            frame["nom_voie"] = places["toponyme"].to_numpy()
        frames.append(frame)

    res = pd.concat(frames, ignore_index=True)
    res = res[~(res.geometry.isna() | res.geometry.is_empty)]
    return gpd.GeoDataFrame(res.reset_index(drop=True), crs=data.crs)
