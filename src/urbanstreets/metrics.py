"""Facades of the streets as lines by side, and the measures made on them.

Both are made outside the junctions and squares of Streets.right_of_way.
"""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.facadeline import other_streets, samples
from urbanstreets.geometry import union

# names of the sides, 1 is the left of the geometry
SIDES = {1: "gauche", -1: "droite"}
COLUMNS = [
    "arc",
    "cote",
    "debut",
    "fin",
    "longueur",
    "longueur_facade",
    "distance",
    "hauteur",
    "rapport_hauteur",
]


def outside_junctions(streets, emprise: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """Axis of the measured streets, bridges excepted, without the junctions and
    squares of the right-of-way, indexed by arc (row number in streets.data)"""
    data = streets.data
    if "recul_debut" not in data:
        raise ValueError("call add_facades before")
    measured = data["recul_debut"].notna().to_numpy(bool)
    rows = np.flatnonzero(measured & streets._level().eq(0).to_numpy(bool))
    lines = shapely.force_2d(data.geometry.to_numpy()[rows])
    crossed = emprise["emprise"].isin(["carrefour", "place"])
    areas = emprise.geometry[crossed].to_numpy()
    if len(areas):
        i, j = shapely.STRtree(areas).query(lines, predicate="intersects")
        over = union(areas[j], i, len(lines))
        cut = ~shapely.is_missing(over)
        lines[cut] = shapely.difference(lines[cut], over[cut])
    return gpd.GeoSeries(lines, index=rows, crs=data.crs)


def _hits(
    streets,
    outside: gpd.GeoSeries,
    buildings: gpd.GeoDataFrame,
    step: float,
    length: float,
) -> pd.DataFrame:
    """One row by point of the streets and side, with the facade seen from it"""
    data = streets.data
    axes = shapely.force_2d(data.geometry.to_numpy()[outside.index])
    parts, owner = shapely.get_parts(outside.to_numpy(), return_index=True)
    kept = shapely.length(parts) >= step
    parts, owner = parts[kept], owner[kept]
    start = shapely.line_locate_point(axes[owner], shapely.get_point(parts, 0))
    points = samples(parts, step)
    part = points["row"].to_numpy()
    count = np.bincount(part)[part]
    rank = points.groupby("row").cumcount().to_numpy()

    # a building over a street does not bound it
    walls = buildings.geometry.to_numpy()
    over = shapely.STRtree(walls).query(axes, predicate="intersects")[1]
    buildings = buildings.iloc[np.setdiff1d(np.arange(len(buildings)), over)]
    height = np.full(len(buildings), np.nan)
    if "hauteur" in buildings:
        height = buildings["hauteur"].astype("float64").to_numpy()

    width = data.get("largeur_de_chaussee")
    half = np.full(len(data), 1.5)
    if width is not None:
        half = width.astype("float64").fillna(3).to_numpy() / 2
    half = half[outside.index]
    sides = np.stack([half, half], axis=1)
    others = {"tree": shapely.STRtree(axes), "lines": axes, "mini": sides}

    xy = points[["x", "y"]].to_numpy()
    frames = []
    for side in SIDES:
        normal = side * points[["nx", "ny"]].to_numpy()
        rays = shapely.linestrings(np.stack([xy, xy + length * normal], axis=1))
        hits = gh.ray_distances(
            gpd.GeoSeries(rays, crs=buildings.crs), buildings.geometry
        )
        # an axis inside a building has no facade of its own
        distance = hits["distance"].mask(hits["covered"]).to_numpy("float64")
        found = buildings.index.get_indexer(hits["obstacle"])
        # behind another street, the building bounds that one
        limit, crossing = other_streets(rays, normal, half[owner[part]], others)
        seen = distance <= np.minimum(np.minimum(limit, crossing), length)
        facade = xy + np.where(seen, distance, 0)[:, None] * normal
        frames.append(
            pd.DataFrame(
                {
                    "part": part,
                    "arc": outside.index.to_numpy()[owner[part]],
                    "side": side,
                    "rank": rank,
                    "step": points["size"].to_numpy() / count,
                    "start": start[part],
                    "distance": np.where(seen, distance, np.nan),
                    "hauteur": np.where(seen & (found >= 0), height[found], np.nan),
                    "x": facade[:, 0],
                    "y": facade[:, 1],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def facade_lines(
    streets,
    obstacles: gpd.GeoDataFrame,
    emprise: gpd.GeoDataFrame,
    step: float = 1.0,
    length: float = 30.0,
    tolerance: float = 2.0,
) -> gpd.GeoDataFrame:
    """Lines of the facades on both sides of the streets, see
    Streets.facade_lines"""
    if obstacles.crs != streets.data.crs:
        raise ValueError("obstacles and streets must have the same CRS")
    buildings = obstacles
    if "type_obstacle" in obstacles:
        buildings = obstacles[obstacles["type_obstacle"] == "batiment"]
    outside = outside_junctions(streets, emprise)
    hits = _hits(streets, outside, buildings, step, length)
    hits = hits[hits["distance"].notna()]
    hits = hits.sort_values(["part", "side", "rank"], ignore_index=True)

    # a new segment after an opening longer than the tolerance
    before = hits["rank"].diff() - 1
    new = hits["part"].diff().ne(0) | hits["side"].diff().ne(0)
    new |= before * hits["step"] > tolerance
    hits["segment"] = new.cumsum()
    hits["rapport"] = hits["hauteur"] / hits["distance"].clip(lower=1)
    groups = hits.groupby("segment")
    res = groups.agg(
        arc=("arc", "first"),
        side=("side", "first"),
        start=("start", "first"),
        first=("rank", "first"),
        last=("rank", "last"),
        size=("rank", "size"),
        step=("step", "first"),
        distance=("distance", "mean"),
        hauteur=("hauteur", "mean"),
        rapport_hauteur=("rapport", "mean"),
    )
    res["debut"] = res["start"] + res["first"] * res["step"]
    res["fin"] = res["start"] + (res["last"] + 1) * res["step"]
    res["longueur"] = res["fin"] - res["debut"]
    res["longueur_facade"] = res["size"] * res["step"]
    res["cote"] = res["side"].map(SIDES)
    # a line needs two points
    kept = res["size"].to_numpy() >= 2
    rows = hits["segment"].isin(res.index[kept])
    local = pd.factorize(hits.loc[rows, "segment"])[0]
    geometry = shapely.linestrings(hits.loc[rows, ["x", "y"]].to_numpy(), indices=local)
    res = res[kept]
    res["arc"] = streets.data.index.to_numpy()[res["arc"].to_numpy(int)]
    return gpd.GeoDataFrame(
        res[COLUMNS].reset_index(drop=True), geometry=geometry, crs=streets.data.crs
    )


def facade_metrics(
    streets, lines: gpd.GeoDataFrame, emprise: gpd.GeoDataFrame
) -> pd.DataFrame:
    """Measures of the facades by street and side, see Streets.facade_metrics"""
    outside = outside_junctions(streets, emprise)
    size = pd.Series(shapely.length(outside.to_numpy()), name="longueur")
    size.index = streets.data.index[outside.index]
    size = size[size > 0]
    index = pd.MultiIndex.from_product(
        [size.index, SIDES.values()], names=["arc", "cote"]
    )
    res = size.reindex(index, level="arc").to_frame()

    keys = [lines["arc"], lines["cote"]]
    weight = lines["longueur_facade"]
    groups = lines.groupby(keys)
    res["longueur_facade"] = groups["longueur_facade"].sum()
    res["longueur_facade"] = res["longueur_facade"].fillna(0)
    res["part_facade"] = (res["longueur_facade"] / res["longueur"]).clip(upper=1)
    # means weighted by the length of facade, on the segments with a value
    for name in ("distance", "hauteur", "rapport_hauteur"):
        total = (lines[name] * weight).groupby(keys).sum(min_count=1)
        known = weight.where(lines[name].notna()).groupby(keys).sum()
        res[name] = total / known
    res["nb_segments"] = groups.size()
    res["nb_segments"] = res["nb_segments"].fillna(0).astype(int)
    res["plus_long_segment"] = groups["longueur"].max()
    res["plus_long_segment"] = res["plus_long_segment"].fillna(0)
    res["continuite"] = (res["plus_long_segment"] / res["longueur"]).clip(upper=1)
    return res.reset_index()
