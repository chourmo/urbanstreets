"""Streets with a right-of-way, and the distance from their axis to the facades."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from urbanstreets.geometry import THREADS, components
from urbanstreets.utils import align_arrow

# rays of facade_distances: distance between two of them and length, in metres, and
# part of the streets without rays at each end, near the junctions
STEP, LENGTH, ENDS = 5.0, 30.0, 0.3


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


def _built_streets(streets) -> pd.Series:
    """Flag of the urban streets with a right-of-way, at any level: open to
    cars, or closed to them with a name, and the pedestrian streets with a tram"""
    urban = streets.data[streets.urbain].eq(True).fillna(False).astype(bool)
    cars = streets.is_full_acces("vl")
    keep = urban & cars & ~streets.service_roads()
    if "nature" in streets.data and "nom_voie" in streets.data:
        road = streets.data["nature"].astype("string").str.startswith("Route")
        road = road.fillna(False).astype(bool)
        for name in ("tramway_gauche", "tramway_droit"):
            if name in streets.data:
                road |= streets.data[name].notna()
        keep |= urban & ~cars & road & streets.data["nom_voie"].notna()
    return keep


def right_of_way_streets(streets) -> np.ndarray:
    """Flag of the streets with a right-of-way: on the ground, with the short links
    between them, and the bridges"""
    built, level = _built_streets(streets), streets._level()
    ground = level.eq(0)
    joined = links(streets, built & ground & streets.is_full_acces("vl"))
    return (built & level.ge(0) | joined & ground).to_numpy(bool, copy=True)


def facade_distances(lines: gpd.GeoSeries, obstacles: gpd.GeoSeries) -> pd.DataFrame:
    """Distance from each line to the facades on its left (column 1) and on its right
    (column -1), with the index of lines: the median of the rays that touch one, in its
    middle, as those near the junctions go down the crossing streets. NaN when none
    does"""
    ends = ENDS * lines.length.to_numpy()
    rays = gh.perpendicular_rays(
        lines, STEP, LENGTH, ends, ends, fit=True, tangent=1.0, geometry=False
    )
    hits = gh.RayCaster(obstacles, threads=THREADS).first(rays)
    # a ray from inside a building has no facade
    distance = hits["distance"].mask(hits["covered"])
    found = distance.groupby([rays["row"], rays["side"]]).median().unstack("side")
    found = found.reindex(index=range(len(lines)), columns=[1, -1])
    return found.set_axis(lines.index)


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
