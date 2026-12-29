"""Squares: one polygon around a roundabout, the streets named as a square or an
island that is a square, up to the buildings around it."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import shapely

from urbanstreets.geometry import CRUMB, THREADS, components, union
from urbanstreets.utils import PLACE_NAME, SYMBOL

# largest share of buildings between the streets of a square, and of a "place", more
# surely a square than an "esplanade" or a "square"
INNER, INNER_PLACE = 0.2, 0.3
# distance between the rays looking for the buildings around a square, in metres
STEP = 2.0
# angle between the rays turning around a corner, in degrees
TURN = 7.0
# farthest building from the streets of a square, in metres
REACH = 30.0
# the same from a symbol, a point of the square
SYMBOL_REACH = 60.0
# share of the rays that must reach a building
BUILT = 0.5
# neighbouring rays of the running median, wider than the mouth of a street
WINDOW = 15
# smallest area enclosed by the streets of a square, in m²
SMALLEST = 200.0
# streets of one name closer than this are around the same square, in metres
TOGETHER = 60.0
# streets too open to make a square alone take the squares drawn this close, in metres
MARGIN = 5.0
# squares sharing more than this part of the smaller one are the same
SHARED = 0.5


def _built_inside(core, solid: np.ndarray, tree: shapely.STRtree, most: float) -> bool:
    """True when the streets are around buildings and not around a square"""
    near = solid[tree.query(core, predicate="intersects")]
    inner = shapely.intersection(shapely.union_all(near), core)
    return shapely.area(inner) > most * shapely.area(core)


def _cores(
    lines: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    ring: np.ndarray,
    names: pd.Series,
    drawn: np.ndarray,
    solid: np.ndarray,
    tree: shapely.STRtree,
) -> list:
    """Convex hull of each roundabout and of the streets of each square, with the
    squares drawn that it crosses. The streets around buildings do not make a square:
    only each street of a "place", taken alone. A "cours" is long and seldom
    straight, it is not checked"""
    named = names.astype("string").str.match(PLACE_NAME, case=False)
    named = named.fillna(False).to_numpy(bool)
    long = names.astype("string").str.match(r"cours\b", case=False)
    long = long.fillna(False).to_numpy(bool)
    sure = names.astype("string").str.match(r"(place|pl|placette)\b", case=False)
    sure = sure.fillna(False).to_numpy(bool)
    cores = []
    if ring.any():
        size = int(max(a.max(), b.max())) + 1
        number = components(a[ring], b[ring], size)[a[ring]]
        for rows in pd.Series(number).groupby(number).indices.values():
            rows = np.flatnonzero(ring)[rows]
            core = shapely.convex_hull(shapely.multilinestrings(list(lines[rows])))
            # a small roundabout named as a square is one
            smallest = 0 if named[rows].any() else SMALLEST
            if shapely.area(core) > smallest:
                cores.append(core)

    rows = np.flatnonzero(named & ~ring)
    if len(rows):
        # the streets of a square may not meet, a lone one is only a line
        label = pd.factorize(names.iloc[rows])[0]
        i, j = shapely.STRtree(lines[rows]).query(
            lines[rows], predicate="dwithin", distance=TOGETHER
        )
        same = label[i] == label[j]
        number = components(i[same], j[same], len(rows))
        for part in pd.Series(number).groupby(number).indices.values():
            around = shapely.multilinestrings(list(lines[rows[part]]))
            core = shapely.convex_hull(shapely.buffer(around, 1.0))
            joined = drawn[shapely.intersects(drawn, core)]
            core = shapely.convex_hull(shapely.geometrycollections([core, *joined]))
            first = rows[part[0]]
            most = INNER_PLACE if sure[first] else INNER
            if long[first] or not _built_inside(core, solid, tree, most):
                cores.append(core)
            elif sure[first]:
                alone = shapely.convex_hull(shapely.buffer(lines[rows[part]], 1.0))
                cores += [x for x in alone if not _built_inside(x, solid, tree, most)]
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


def _up_to_buildings(
    core,
    buildings: np.ndarray,
    tree: shapely.STRtree,
    reach: float = REACH,
    outline: bool = False,
):
    """The core extended to the buildings around it, None when mostly open.

    The open directions go as far as most of the built ones. With outline, the core
    is the known limit of the square: it is kept in the open directions."""
    start, direction = _outward(core)
    rays = shapely.linestrings(np.stack([start, start + reach * direction], axis=1))
    i, j = tree.query(rays, predicate="intersects")
    hits = shapely.intersection(rays[i], buildings[j])
    distance = np.full(len(rays), np.inf)
    np.minimum.at(distance, i, shapely.distance(shapely.points(start[i]), hits))
    built = distance <= reach
    if not outline and built.mean() < BUILT:
        return None
    usual = 0.0 if outline else np.quantile(distance[built], 0.75)
    extra = np.where(built, distance, usual)
    # a few rays going down a street make a spike: no farther than the neighbours
    around = np.pad(extra, WINDOW // 2, mode="wrap")
    around = np.lib.stride_tricks.sliding_window_view(around, WINDOW)
    extra = np.minimum(extra, np.median(around, axis=1))
    reached = shapely.polygons(start + extra[:, None] * direction)
    return shapely.union(shapely.make_valid(reached), core)


def _first_keeps(squares: np.ndarray) -> np.ndarray:
    """Squares without what they share with the ones before"""
    i, j = shapely.STRtree(squares).query(squares, predicate="intersects")
    before = j < i
    others = union(squares[j[before]], i[before], len(squares))
    cut = np.flatnonzero(~shapely.is_missing(others))
    squares = squares.copy()
    squares[cut] = shapely.difference(squares[cut], others[cut])
    return squares


def _apart(squares: np.ndarray) -> np.ndarray:
    """Squares without overlaps, the ones mostly shared being merged"""
    if not len(squares):
        return squares
    i, j = shapely.STRtree(squares).query(squares, predicate="intersects")
    area = shapely.area(squares)
    shared = shapely.area(shapely.intersection(squares[i], squares[j]))
    same = shared > SHARED * np.minimum(area[i], area[j])
    group = components(i[same], j[same], len(squares))
    keys, group = np.unique(group, return_inverse=True)
    squares = _first_keeps(union(squares, group, len(keys)))
    # the largest part, a square cut in two is not two squares
    parts, index = shapely.get_parts(squares, return_index=True)
    largest = pd.Series(shapely.area(parts)).groupby(index).idxmax().to_numpy()
    parts = parts[largest]
    return parts[shapely.area(parts) > CRUMB]


def square_polygons(
    lines: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    ring: np.ndarray,
    names: pd.Series,
    drawn: np.ndarray,
    solid: np.ndarray,
    islands: list | None = None,
    parks: np.ndarray | None = None,
    main: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Polygons of the squares, without the buildings. The squares mostly shared are
    merged, the first one keeps what it shares with the others.

    drawn are the squares of the map, a small one is only a point of the square.
    islands are the convex cores of the islands that are squares. The squares stop
    at the parks, that are not facades: they do not make a square. main are the main
    streets and their right-of-way, where a square beside them stops."""
    tree = shapely.STRtree(solid)
    found = []
    axes, roads = main or (np.array([], dtype=object), np.array([], dtype=object))
    axis = shapely.STRtree(axes)
    symbol = shapely.area(drawn) < SYMBOL
    cores = _cores(lines, a, b, ring, names, drawn, solid, tree) + (islands or [])

    def square(core, reach, outline, beside_drawn):
        """The polygon of a core, None without one"""
        polygon = _up_to_buildings(core, solid, tree, reach, outline)
        if polygon is None and beside_drawn:
            beside = drawn[~symbol & shapely.dwithin(drawn, core, MARGIN)]
            if len(beside):
                core = shapely.convex_hull(shapely.geometrycollections([core, *beside]))
                polygon = _up_to_buildings(core, solid, tree, reach)
        if polygon is None:
            return None
        beside = axis.query(polygon, predicate="intersects")
        within = shapely.length(shapely.intersection(axes[beside], core))
        beside = beside[within < 0.5 * shapely.length(axes[beside])]
        if len(beside):
            taken = shapely.union_all(roads[beside])
            parts = shapely.get_parts(shapely.difference(polygon, taken))
            if not len(parts):
                return None
            inside = shapely.area(shapely.intersection(parts, core))
            polygon = parts[np.argmax(inside)]
        near = tree.query(polygon, predicate="intersects")
        if len(near):
            polygon = shapely.difference(polygon, shapely.union_all(solid[near]))
        parts = shapely.get_parts(polygon)
        parts = parts[shapely.get_type_id(parts) == 3]
        return parts[np.argmax(shapely.area(parts))] if len(parts) else None

    # the squares drawn, then the symbols, where no square was found before
    with ThreadPoolExecutor(THREADS) as pool:
        for starts, *options in (
            (cores, REACH, False, True),
            (shapely.convex_hull(drawn[~symbol]), REACH, True, False),
            (drawn[symbol], SYMBOL_REACH, False, False),
        ):
            before = shapely.STRtree(found)
            new = [x for x in starts if not len(before.query(x, "intersects"))]
            polygons = pool.map(lambda x, options=options: square(x, *options), new)
            found += [x for x in polygons if x is not None]
    found = np.array(found, dtype=object)
    if parks is not None and len(parks) and len(found):
        i, j = shapely.STRtree(parks).query(found, predicate="intersects")
        others = union(parks[j], i, len(found))
        cut = np.flatnonzero(~shapely.is_missing(others))
        found[cut] = shapely.difference(found[cut], others[cut])
        found = found[~shapely.is_empty(found)]
    return _apart(found)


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
    # what is absorbed may cross another square
    squares = _first_keeps(squares)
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
