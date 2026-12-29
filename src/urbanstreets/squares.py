"""Squares: one polygon around a roundabout, the streets named as a square or an
island that is a square, up to the buildings around it."""

import numpy as np
import pandas as pd
import shapely

from urbanstreets.geometry import CRUMB, components, union
from urbanstreets.utils import PLACE_NAME

# distance between the rays looking for the buildings around a square, in metres
STEP = 2.0
# angle between the rays turning around a corner, in degrees
TURN = 7.0
# farthest building from the streets of a square, in metres
REACH = 30.0
# share of the rays that must reach a building
BUILT = 0.5
# neighbouring rays of the running median, wider than the mouth of a street
WINDOW = 15
# smallest area enclosed by the streets of a square, in m²
SMALLEST = 200.0


def _cores(
    lines: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    ring: np.ndarray,
    names: pd.Series,
    drawn: np.ndarray,
) -> list:
    """Convex hull of each roundabout and of the streets of each square, with the
    squares drawn that it crosses"""
    size = int(max(a.max(), b.max())) + 1
    named = names.astype("string").str.match(PLACE_NAME, case=False)
    named = named.fillna(False).to_numpy(bool)
    named_ring, named = named & ring, named & ~ring
    cores = []
    for kind, key in ((ring, None), (named, names)):
        if not kind.any():
            continue
        number = components(a[kind], b[kind], size)[a[kind]]
        label = number if key is None else key.to_numpy()[kind]
        frame = pd.DataFrame({"number": number, "label": label})
        for rows in frame.groupby(["number", "label"]).indices.values():
            parts = list(lines[np.flatnonzero(kind)[rows]])
            if key is not None and len(drawn):
                core = shapely.convex_hull(shapely.union_all(parts))
                parts += list(drawn[shapely.intersects(drawn, core)])
            core = shapely.convex_hull(shapely.geometrycollections(parts))
            # a small roundabout named as a square is one
            is_named = named_ring if key is None else named
            small = shapely.area(core) < SMALLEST
            ringed = key is None and is_named[np.flatnonzero(kind)[rows]].any()
            if not small or (ringed and shapely.area(core) > 0):
                cores.append(core)
    return cores


def _outward(core) -> tuple[np.ndarray, np.ndarray]:
    """Points around a convex core and the direction leaving it at each one, with
    a fan of directions at the corners"""
    corners = shapely.get_coordinates(core)[:-1]
    if not shapely.is_ccw(shapely.get_exterior_ring(core)):
        corners = corners[::-1]
    edges = np.roll(corners, -1, axis=0) - corners
    angle = np.arctan2(-edges[:, 0], edges[:, 1])
    turn = (angle - np.roll(angle, 1)) % (2 * np.pi)
    points, angles = [], []
    for corner, edge, after, more in zip(corners, edges, angle, turn, strict=True):
        fan = int(np.ceil(np.degrees(more) / TURN))
        points.append(np.tile(corner, (fan, 1)))
        angles.append(after - more + more * np.arange(fan) / max(fan, 1))
        along = int(np.ceil(np.hypot(*edge) / STEP)) + 1
        points.append(corner + edge * np.linspace(0, 1, along)[:, None])
        angles.append(np.full(along, after))
    angles = np.concatenate(angles)
    return np.concatenate(points), np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _up_to_buildings(core, buildings: np.ndarray, tree: shapely.STRtree):
    """The core extended to the buildings around it, None when mostly open.

    The open directions go as far as most of the built ones."""
    start, direction = _outward(core)
    rays = shapely.linestrings(np.stack([start, start + REACH * direction], axis=1))
    i, j = tree.query(rays, predicate="intersects")
    hits = shapely.intersection(rays[i], buildings[j])
    distance = np.full(len(rays), np.inf)
    np.minimum.at(distance, i, shapely.distance(shapely.points(start[i]), hits))
    built = distance <= REACH
    if built.mean() < BUILT:
        return None
    usual = np.quantile(distance[built], 0.75)
    extra = np.where(built, distance, usual)
    # a few rays going down a street make a spike: no farther than the neighbours
    around = np.pad(extra, WINDOW // 2, mode="wrap")
    around = np.lib.stride_tricks.sliding_window_view(around, WINDOW)
    extra = np.minimum(extra, np.median(around, axis=1))
    reached = shapely.polygons(start + extra[:, None] * direction)
    return shapely.union(shapely.make_valid(reached), core)


def square_polygons(
    lines: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    ring: np.ndarray,
    names: pd.Series,
    drawn: np.ndarray,
    solid: np.ndarray,
    islands: list | None = None,
) -> np.ndarray:
    """Polygons of the squares, without the buildings. Squares that overlap are
    merged. islands are the convex cores of the islands that are squares."""
    tree = shapely.STRtree(solid)
    found = []
    for core in _cores(lines, a, b, ring, names, drawn) + (islands or []):
        polygon = _up_to_buildings(core, solid, tree)
        if polygon is None:
            continue
        near = tree.query(polygon, predicate="intersects")
        if len(near):
            polygon = shapely.difference(polygon, shapely.union_all(solid[near]))
        parts = shapely.get_parts(polygon)
        parts = parts[shapely.get_type_id(parts) == 3]
        if len(parts):
            found.append(parts[np.argmax(shapely.area(parts))])
    return shapely.get_parts(shapely.union_all(found)) if found else np.array([])


def absorb(
    squares: np.ndarray,
    streets: np.ndarray,
    lines: np.ndarray,
    junctions: np.ndarray,
    shortest: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Streets and junctions without the squares.

    A junction mostly in a square, and a street with less than shortest metres
    outside of it, are part of it. Returns the squares, streets and junctions,
    None for what is absorbed."""
    squares = squares.copy()
    streets, junctions = streets.copy(), junctions.copy()
    tree = shapely.STRtree(squares)
    for polygons, gone in ((junctions, None), (streets, lines)):
        i, j = tree.query(polygons, predicate="intersects")
        if not len(i):
            continue
        # one square by polygon, the one it covers most
        shared = shapely.area(shapely.intersection(polygons[i], squares[j]))
        best = pd.DataFrame({"i": i, "j": j, "shared": shared})
        best = best.loc[best.groupby("i")["shared"].idxmax()]
        i, j = best["i"].to_numpy(), best["j"].to_numpy()
        if gone is None:
            inside = best["shared"].to_numpy() > 0.5 * shapely.area(polygons[i])
        else:
            left = shapely.difference(gone[i], squares[j])
            inside = shapely.length(left) < shortest
        for number in np.unique(j[inside]):
            members = polygons[i[inside & (j == number)]]
            squares[number] = shapely.union_all(
                np.r_[squares[number : number + 1], members]
            )
        polygons[i[inside]] = None
    for polygons in (streets, junctions):
        i, j = shapely.STRtree(squares).query(polygons, predicate="intersects")
        others = union(squares[j], i, len(polygons))
        cut = np.flatnonzero(~shapely.is_missing(others))
        polygons[cut] = shapely.difference(polygons[cut], others[cut])
    # crumbs left around the squares
    parts, index = shapely.get_parts(streets, return_index=True)
    size = shapely.area(parts)
    largest = pd.Series(size).groupby(index).transform("max").to_numpy()
    kept = (size >= CRUMB) | (size == largest)
    keys, local = np.unique(index[kept], return_inverse=True)
    streets[keys] = shapely.multipolygons(parts[kept], indices=local)
    return squares, streets, junctions
