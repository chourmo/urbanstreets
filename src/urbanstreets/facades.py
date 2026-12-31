"""Distances from the axis of the streets to the facades, by rays, and the streets
where they are measured, see the methods of Streets with the same names."""

from collections.abc import Callable

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets.geometry import THREADS, components
from urbanstreets.utils import (
    PLACE_NAME,
    SYMBOL,
    align_arrow,
    linear_rules,
    longest_value,
    split_places,
    street_names,
)

# streets whose facade rays are cast at once
RAY_BLOCK = 10000


def _facade_quality(
    rays: pd.DataFrame, kind: pd.Series, precision: pd.Series
) -> pd.DataFrame:
    """Quality columns of add_facades, by street, from the rays kept"""
    hit = rays["obstacle"].notna()
    labels = rays.loc[hit, "obstacle"].to_numpy()
    found = rays.loc[hit, ["arc", "side"]].assign(
        kind=kind.reindex(labels).to_numpy(),
        precision=precision.reindex(labels).to_numpy(dtype="float64"),
    )
    counts = found.value_counts(dropna=False).reset_index()
    most = counts.drop_duplicates(["arc", "side"]).set_index(["arc", "side"])
    opened = rays.assign(open=rays["distance"].isna())
    opened = opened.groupby(["arc", "side"])["open"].mean()

    res = {}
    for code, suffix in ((1, "gauche"), (-1, "droite")):
        side = most[most.index.get_level_values("side") == code].droplevel("side")
        share = opened[opened.index.get_level_values("side") == code]
        res[f"part_ouverte_{suffix}"] = share.droplevel("side")
        res[f"obstacle_{suffix}"] = side["kind"]
        res[f"precision_{suffix}"] = side["precision"]
    res["part_couverte"] = rays.groupby("arc")["covered"].mean()
    return pd.DataFrame(res)


def _facade_values(
    rays: pd.DataFrame,
    size: pd.Series,
    step: float,
    length: float,
    window: int,
    resolution: float,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Facade distances and square flag of add_facades from the rays kept: value of
    the longest part of each street, and linear rules"""
    rays = rays.sort_values(["arc", "side", "position"], ignore_index=True)
    arc, side = rays["arc"].to_numpy(), rays["side"].to_numpy()
    place = rays["place"].fillna("").to_numpy(object)
    first = np.r_[True, (arc[1:] != arc[:-1]) | (side[1:] != side[:-1])]
    first = first[: len(rays)]
    last = np.r_[first[1:], True][: len(rays)]

    # running median within a street, a side and a run of the square flag; an open
    # ray counts as a far facade, a ray from inside a building as none
    group = np.cumsum(first | np.r_[True, place[1:] != place[:-1]][: len(rays)])
    smooth = (
        rays["distance"]
        .fillna(2 * length)
        .mask(rays["covered"].astype(bool))
        .groupby(group)
        .rolling(window, center=True, min_periods=1)
        .median()
        .to_numpy()
    )
    value = np.round(smooth / resolution) * resolution
    value[smooth > length] = np.nan

    # part of the street of each ray, from 0 to 1
    total = size.reindex(rays["arc"]).to_numpy()
    position = rays["position"].to_numpy()
    start = np.where(first, 0.0, (position - step / 2) / total)
    end = np.where(last, 1.0, (position + step / 2) / total)
    parts = pd.DataFrame({"id": arc, "start": start, "end": end, "size": end - start})

    values, rules = {}, {}
    for code, name in ((1, "facade_gauche"), (-1, "facade_droite")):
        sub = parts[side == code].reset_index(drop=True)
        sub[name] = pd.arrays.ArrowExtensionArray(
            pa.array(value[side == code], type=pa.float32(), from_pandas=True)
        )
        values[name] = longest_value(sub, "id", name, "size")
        rules[name] = linear_rules(sub, "id", [name], "start", "end")

    # the flag is the same on both sides; no flag is a value of the longest part
    sub = parts[side == 1].reset_index(drop=True)
    flag = pd.Series(place[side == 1], dtype="string[pyarrow]")
    values["place"] = longest_value(sub.assign(place=flag), "id", "place", "size")
    sub["place"] = flag.mask(flag.eq(""))
    rules["place"] = linear_rules(sub, "id", ["place"], "start", "end")
    return pd.DataFrame(values), rules


def service_roads(streets) -> pd.Series:
    """Flag the ways that only serve what is inside"""
    res = pd.Series(False, index=streets.data.index)
    if "nom_voie" not in streets.data or "importance" not in streets.data:
        return res
    keep = streets.data[streets.urbain].eq(True).fillna(False).astype(bool)
    keep &= streets.is_full_acces("vl")
    data = streets.data[keep]
    if not len(data):
        return res
    candidate = data["importance"].astype("string").isin(["5", "6"])
    for name in ("nom_voie", "adresse_gauche", "adresse_droite"):
        if name in data:
            candidate &= data[name].isna()
    candidate = candidate.fillna(False).to_numpy(bool)
    codes = pd.factorize(
        np.r_[data[streets.source].to_numpy(), data[streets.target].to_numpy()]
    )[0]
    a, b = codes[: len(data)], codes[len(data) :]
    size = codes.max() + 1
    group = components(a[candidate], b[candidate], size)
    other = np.zeros(size, dtype=bool)
    other[np.r_[a[~candidate], b[~candidate]]] = True
    nodes = np.unique(np.r_[a[candidate], b[candidate]])
    joins = np.bincount(group[nodes[other[nodes]]], minlength=size)
    res.loc[data.index] = candidate & (joins[group[a]] < 2)
    return res


def links(streets, keep: pd.Series, longest: float = 40.0) -> pd.Series:
    """Short roads closed to cars (tramway or pedestrian sections) joining two
    streets of keep: they are part of their junctions"""
    if "nature" not in streets.data:
        return pd.Series(False, index=streets.data.index)
    nodes = np.r_[
        streets.data[streets.source][keep].to_numpy(),
        streets.data[streets.target][keep].to_numpy(),
    ]
    res = ~keep & streets.data["nature"].astype("string").str.startswith("Route")
    res &= streets.data[streets.urbain].eq(True).fillna(False).astype(bool)
    res &= streets.data[streets.source].isin(nodes)
    res &= streets.data[streets.target].isin(nodes)
    res &= streets.geometry.length <= longest
    return res.fillna(False).astype(bool)


def _built_streets(streets, service_roads: bool) -> pd.Series:
    """Flag of the urban streets with a right-of-way, at any level: open to
    cars, or closed to them with a name"""
    urban = streets.data[streets.urbain].eq(True).fillna(False).astype(bool)
    cars = streets.is_full_acces("vl")
    keep = urban & cars
    if not service_roads:
        keep &= ~streets.service_roads()
    if "nature" in streets.data and "nom_voie" in streets.data:
        road = streets.data["nature"].astype("string").str.startswith("Route")
        road = road.fillna(False).astype(bool)
        keep |= urban & ~cars & road & streets.data["nom_voie"].notna()
    return keep


def _facade_streets(streets, service_roads: bool) -> np.ndarray:
    """Flag of the streets measured by facade_rays"""
    ground = streets._level().eq(0)
    keep = _built_streets(streets, service_roads) & ground
    keep |= links(streets, keep & streets.is_full_acces("vl")) & ground
    return keep.to_numpy(bool)


def right_of_way_streets(streets, service_roads: bool = False) -> np.ndarray:
    """Flag of the streets with a right-of-way: those of facade_rays and the bridges"""
    bridges = _built_streets(streets, service_roads) & streets._level().gt(0)
    return _facade_streets(streets, service_roads) | bridges.to_numpy(bool)


def _ray_caster(
    streets,
    obstacles: gpd.GeoDataFrame,
    places: gpd.GeoDataFrame | None,
    margin: float,
    length: float,
) -> Callable[..., pd.DataFrame]:
    """Function casting the rays of facade_rays on the streets at some rows, the
    first ones at start along each street. The indexes of the obstacles and of
    the squares are built once"""
    areas = None
    places, _ = split_places(places)
    if places is not None and len(places):
        if places.crs != streets.data.crs:
            raise ValueError("places and streets must have the same CRS")
        drawn = places.geometry.to_numpy()
        drawn = drawn[shapely.area(drawn) >= SYMBOL]
        areas = shapely.STRtree(shapely.buffer(drawn, margin))
    named = street_names(
        streets.data, streets.is_public_acces("vl").to_numpy(bool)
    ).str.match(PLACE_NAME, case=False)
    named = named.fillna(False).to_numpy(bool)
    geometry = streets.geometry
    caster = gh.RayCaster(obstacles.geometry, threads=THREADS)

    def cast(rows: np.ndarray, step: float, start=0.0) -> pd.DataFrame:
        part = geometry.iloc[rows]
        rays = gh.perpendicular_rays(part, step, length, start)
        hits = caster.first(rays.geometry)
        res = rays[["position", "side"]].join(hits)
        row = rays["row"].to_numpy()
        res.insert(0, "arc", part.index.to_numpy()[row])

        source = np.full(len(rays), None, dtype=object)
        if areas is not None:
            origins = shapely.get_point(rays.geometry.to_numpy(), 0)
            source[areas.query(origins, predicate="within")[0]] = "polygone"
        source[named[rows][row]] = "nom"
        res["place"] = pd.array(source, dtype="string[pyarrow]")
        return pd.DataFrame(res)

    return cast


def facade_rays(
    streets,
    obstacles: gpd.GeoDataFrame,
    step: float,
    length: float,
    places: gpd.GeoDataFrame | None,
    margin: float,
    service_roads: bool,
) -> pd.DataFrame:
    """Distance from the street axis to the first obstacle, on both sides"""
    cast = _ray_caster(streets, obstacles, places, margin, length)
    rows = np.flatnonzero(_facade_streets(streets, service_roads))
    blocks = [
        cast(rows[first : first + RAY_BLOCK], step)
        for first in range(0, max(len(rows), 1), RAY_BLOCK)
    ]
    return pd.concat(blocks, ignore_index=True)


def junction_setbacks(
    streets, size: pd.Series, margin: float, excluded: pd.Series | None = None
) -> pd.DataFrame:
    """Length without facade measure at each end of the streets, see
    add_facades"""
    width = streets.data.get("largeur_de_chaussee")
    half = np.zeros(len(streets.data))
    if width is not None:
        half = width.astype("float64").fillna(0).to_numpy() / 2
    n = len(streets.data)
    node = np.r_[
        streets.data[streets.source].to_numpy(dtype="int64"),
        streets.data[streets.target].to_numpy(dtype="int64"),
    ]
    counted = np.ones(n, dtype=bool)
    if excluded is not None:
        counted = ~excluded.to_numpy(bool)
    half = np.where(counted, half, 0.0)
    ends = pd.DataFrame(
        {
            "node": node,
            "half": np.r_[half, half],
            "counted": np.r_[counted, counted],
        }
    )

    # widest other street of the node: the second one for the widest
    widest = ends.sort_values(["node", "half"], ascending=[True, False])
    rank = widest.groupby("node").cumcount()
    first = widest.loc[rank == 0].set_index("node")["half"]
    second = widest.loc[rank == 1].set_index("node")["half"]
    other = first.reindex(ends["node"]).to_numpy(copy=True)
    top = rank.sort_index().to_numpy() == 0
    other[top] = second.reindex(ends.loc[top, "node"]).to_numpy()
    degree = ends.groupby("node")["counted"].transform("sum").to_numpy()
    setback = np.where(degree >= 3, other + margin, 0.0)
    cap = 0.4 * size.to_numpy()
    return pd.DataFrame(
        {
            "recul_debut": np.minimum(setback[:n], cap),
            "recul_fin": np.minimum(setback[n:], cap),
        },
        index=streets.data.index,
    )


def add_facades(
    streets,
    obstacles: gpd.GeoDataFrame,
    places: gpd.GeoDataFrame | None,
    step: float,
    length: float,
    window: int,
    resolution: float,
    margin: float,
    setback_margin: float,
    service_roads: bool,
) -> None:
    """Add the distance from the axis to the facades, and the square flag"""
    cast = _ray_caster(streets, obstacles, places, margin, length)
    rows = np.flatnonzero(_facade_streets(streets, service_roads))
    size = streets.geometry.length
    excluded = None if service_roads else streets.service_roads()
    setbacks = junction_setbacks(streets, size, setback_margin, excluded)
    low = setbacks["recul_debut"]
    high = size - setbacks["recul_fin"]

    kind = pd.Series(pd.NA, index=obstacles.index, dtype="string")
    if "type_obstacle" in obstacles:
        kind = obstacles["type_obstacle"].astype("string")
    if "origine_du_batiment" in obstacles:
        kind = obstacles["origine_du_batiment"].astype("string").fillna(kind)
    precision = pd.Series(np.nan, index=obstacles.index)
    if "precision_planimetrique" in obstacles:
        precision = pd.to_numeric(obstacles["precision_planimetrique"])

    measured = np.zeros(len(streets.data), dtype=bool)
    qualities, values, rules = [], [], []
    # by blocks of streets, close to each other in a sorted file, to bound the
    # memory on large networks; only the setbacks need the whole network
    for first in range(0, max(len(rows), 1), RAY_BLOCK):
        block = rows[first : first + RAY_BLOCK]
        arcs = streets.data.index[block]
        rays = cast(block, step)
        found = arcs.isin(rays["arc"])
        measured[block] = found
        position = rays["position"].to_numpy()
        inside = position >= low.reindex(rays["arc"]).to_numpy() - 1e-6
        inside &= position <= high.reindex(rays["arc"]).to_numpy() + 1e-6
        rays = rays[inside]

        # streets too short for their setbacks get one ray in their middle
        short = found & ~arcs.isin(rays["arc"])
        if short.any():
            middle = size.to_numpy()[block[short]] / 2
            alone = 2 * float(middle.max()) + 1
            extra = cast(block[short], alone, middle)
            rays = pd.concat([rays, extra], ignore_index=True)
        qualities.append(_facade_quality(rays, kind, precision))
        part, part_rules = _facade_values(rays, size, step, length, window, resolution)
        values.append(part)
        rules.append(part_rules)

    bridges = _built_streets(streets, service_roads) & streets._level().gt(0)
    measured |= bridges.to_numpy(bool)

    def column(series, dtype):
        series = series.reindex(streets.data.index)
        array = pa.array(series.to_numpy(), type=dtype, from_pandas=True)
        return pd.arrays.ArrowExtensionArray(array)

    for name in setbacks:
        streets.data[name] = column(setbacks[name].where(measured), pa.float32())
    quality = pd.concat(qualities)
    for name in quality:
        dtype = pa.string() if name.startswith("obstacle") else pa.float32()
        streets.data[name] = column(quality[name], dtype)
    joined = pd.concat(values)
    for name in ("facade_gauche", "facade_droite"):
        streets.data[name] = joined[name].reindex(streets.data.index)
    place = joined["place"].reindex(streets.data.index)
    streets.data["place"] = place.mask(place.eq(""))
    names = rules[0].keys()
    set_linear(streets, {x: pd.concat([part[x] for part in rules]) for x in names})


def set_linear(streets, rules: dict[str, pd.Series | None]) -> None:
    """Set the fields of rules in the lineaire column, keeping the others; a field
    without rules is removed"""
    arrays = {}
    if "lineaire" in streets.data:
        old = pa.array(streets.data["lineaire"])
        if isinstance(old, pa.ChunkedArray):
            old = old.combine_chunks()
        for field in old.type:
            arrays[field.name] = pc.struct_field(old, field.name)
    for name, values in rules.items():
        if values is None:
            arrays.pop(name, None)
            continue
        array = align_arrow(values, streets.data.index)
        if isinstance(array, pa.ChunkedArray):
            array = array.combine_chunks()
        arrays[name] = array
    mask = np.logical_and.reduce(
        [x.is_null().to_numpy(zero_copy_only=False) for x in arrays.values()]
    )
    struct = pa.StructArray.from_arrays(
        list(arrays.values()), names=list(arrays), mask=pa.array(mask)
    )
    streets.data["lineaire"] = pd.Series(
        pd.arrays.ArrowExtensionArray(struct), index=streets.data.index
    )
