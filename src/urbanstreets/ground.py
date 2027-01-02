"""Limit of the ground of the streets in images, where the facades do not tell it."""

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Protocol

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.geometry import THREADS, side_shapes, union, without
from urbanstreets.outlines import Outlines
from urbanstreets.segments import (
    WIDEST,
    right_angles,
    segment_intervals,
    straight_limits,
    swept,
    widths_at,
)

# points read at once, to bound the memory
POINTS = 1_000_000
# distances from the axis read one after the other, in metres: most limits are found in
# the first ones, the images are not read farther
BANDS = (6.0, 12.0)
# what gives the limit of a side at a point of the axis
FACADE, IMAGE, MINIMUM = 0, 1, 2
# farthest origins of two rays that follow each other, in metres
NEXT = 2.0
# distance between the rays around a roundabout, in metres, and angle between the
# ones turning around a corner, in degrees
RING_STEP, RING_TURN = 0.5, 7.0
# length of the running median of the limits around a roundabout, in metres
RING_WINDOW = 3.0
# half width of the narrowest part of a roundabout, in metres: the rays going between
# two cars or down a path make spikes
RING_OPENING = 4.0
# smallest share of the rays with an image around a roundabout
RING_SEEN = 0.5


class Image(Protocol):
    """What is needed of an image: a RasterSeries of rasterhelpers has it.

    An image with an attribute ``crs`` equal to the one of the streets gets a DataFrame
    with the columns ``x`` and ``y`` instead of points: making millions of points takes
    longer than reading the image."""

    def sample(self, points: gpd.GeoSeries | pd.DataFrame) -> pd.DataFrame:
        """Value under each point in the first column, NA without data"""


class _Land:
    """Private land and walls, prepared once"""

    def __init__(self, shapes: gpd.GeoSeries) -> None:
        self.crs = shapes.crs
        self.caster = gh.RayCaster(shapes)
        values = shapely.make_valid(shapes.to_numpy())
        self.polygons = values[shapely.get_dimensions(values) == 2]
        self.tree = shapely.STRtree(self.polygons)

    def first(
        self, origin: np.ndarray, normal: np.ndarray, low: np.ndarray, reach: float
    ) -> np.ndarray:
        """Distance from the origin of each ray to the first land beyond low, infinite
        without any. The polygons that hold the origin are ignored"""
        begin = origin + low[:, None] * normal
        length = np.maximum(reach - low, 0.0)
        vector = length[:, None] * normal
        rays = {"x": begin[:, 0], "y": begin[:, 1]}
        rays |= {"dx": vector[:, 0], "dy": vector[:, 1]}
        hit = self.caster.first(pd.DataFrame(rays))["distance"].to_numpy(float)
        res = low + np.where(np.isnan(hit), np.inf, hit)
        # the minimum ends inside a polygon that the axis is out of
        ray, land = self.tree.query(shapely.points(begin), predicate="intersects")
        axis = shapely.points(origin[ray])
        out = ray[~shapely.intersects(self.polygons[land], axis)]
        res[out] = low[out]
        return res


@dataclass(frozen=True)
class Ground:
    """Images of the land cover, and how they are used by Streets.right_of_way.

    The facades bound a side of a street when they are regular: most of the rays
    touch one, at about the same distance, not far behind the end of the ground.
    Else the limit of the side is the end of the ground in the images: the
    carriageway, the parking lanes and the sidewalks, up to the plants, the walls or
    the buildings. It stays between the minimum of the street and its facades.

    The roundabouts that are not squares stop at the end of the ground around them, or
    at the first obstacle.

    Parameters
    ----------
    images : image, geopandas.GeoDataFrame or sequence of them
        Land cover. An image is what ``RasterSeries.segment_to_folder`` of rasterhelpers
        writes, or anything with its ``sample`` method. A GeoDataFrame has the polygons
        of all the classes, in the CRS of the streets, with their class in its first
        column: the limits are read on their outlines, faster than in an image drawn
        from them. A ray reads the first image that has data on its whole length.
    classes : sequence of int
        Values of the ground in the images (paved and bare ground), the same in all
        of them.
    share : float, default 0.7
        Smallest part of the rays of a regular side that touch a facade.
    spread : float, default 1
        Largest dispersion of the facades of a regular side, in metres: the median of
        the differences with their median distance.
    setback : float, default 8
        Farthest facades of a regular side behind the end of the ground, in metres
        (median): farther, there are gardens in front of the houses.
    reach : float, default 25
        Farthest limit from the axis read in the images, in metres.
    edge : float, default 1
        Length without ground that ends it, in metres: a shorter one is a post or a
        shadow.
    stretch : float, default 100
        Length along which a side is regular or not, in metres: a street is cut in
        equal parts of about this length.
    window : float, default 30
        Length of the running median of the limits along a street, in metres.
    step : float, default 0.2
        Distance between two points read along a ray, in metres: the resolution of
        the images. Not used with polygons.
    private : geopandas.GeoSeries or geopandas.GeoDataFrame, optional
        Land that is not part of the streets though its ground is the same: polygons
        of private car parks, schools, sports grounds or industrial areas, and lines
        of walls and fences, in the CRS of the streets. The ground ends where a ray
        meets one, beyond the minimum of the street. A polygon around the axis is
        ignored there: the street goes through it. Only for the sides read in the
        images. The public car parks belong to the public space, leave them out.

    Examples
    --------
    >>> import rasterhelpers as rh  # doctest: +SKIP
    >>> cover = rh.RasterSeries.from_folder("land_cover/")  # doctest: +SKIP
    >>> ground = Ground(cover, classes=(3, 7))  # doctest: +SKIP

    The polygons of a land cover, read around the streets:

    >>> cover = gpd.read_parquet(  # doctest: +SKIP
    ...     "cosia.parquet", columns=["numero", "geometry"], bbox=bounds
    ... )
    >>> ground = Ground(cover, classes=(3, 5))  # doctest: +SKIP
    """

    images: Image | gpd.GeoDataFrame | Sequence[Image | gpd.GeoDataFrame]
    classes: Sequence[int]
    share: float = 0.7
    spread: float = 1.0
    setback: float = 8.0
    reach: float = 25.0
    edge: float = 1.0
    stretch: float = 100.0
    window: float = 30.0
    step: float = 0.2
    private: gpd.GeoSeries | gpd.GeoDataFrame | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def thresholds(self) -> dict:
        """The classes and the thresholds, as simple values"""
        names = [x.name for x in fields(self) if x.name not in ("images", "private")]
        res = {x: getattr(self, x) for x in names}
        return res | {"classes": list(self.classes)}

    def __post_init__(self) -> None:
        images = self.images
        # a GeoDataFrame has a sample method too, an other one
        table = isinstance(images, gpd.GeoDataFrame | Outlines)
        images = (images,) if table or hasattr(images, "sample") else tuple(images)
        known = gpd.GeoDataFrame | Outlines
        if not images or not all(
            isinstance(x, known) or hasattr(x, "sample") for x in images
        ):
            raise ValueError(
                "images are RasterSeries, or have the same sample method, or are "
                "GeoDataFrames of polygons"
            )
        # the dataclass is frozen
        object.__setattr__(self, "classes", tuple(int(x) for x in self.classes))
        if not self.classes:
            raise ValueError("classes are the values of the ground in the images")
        if not 0 <= self.share <= 1:
            raise ValueError(f"share is between 0 and 1, not {self.share}")
        for name in ("reach", "edge", "stretch", "window", "step"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, not {getattr(self, name)}")
        for name in ("spread", "setback"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} cannot be negative")
        land = None
        if self.private is not None:
            if not isinstance(self.private, gpd.GeoSeries | gpd.GeoDataFrame):
                raise TypeError("private is a GeoSeries or a GeoDataFrame")
            shapes = self.private.geometry
            if shapes.crs is None:
                raise ValueError("private has no CRS")
            shapes = shapes[~(shapes.isna() | shapes.is_empty)].force_2d()
            shapes = shapes.reset_index(drop=True)
            land = _Land(shapes) if len(shapes) else None
        object.__setattr__(self, "land", land)
        images = tuple(
            Outlines(x, self.classes) if isinstance(x, gpd.GeoDataFrame) else x
            for x in images
        )
        object.__setattr__(self, "images", images)


class _NoImage:
    """In the place of an image, never read"""

    def sample(self, points: gpd.GeoSeries) -> pd.DataFrame:
        raise NotImplementedError


class Rays(Ground):
    """Thresholds of a Ground without images, that keeps the rays read in them: the
    limits are those of the facades"""

    def __init__(self, **options) -> None:
        super().__init__(_NoImage(), (0,), **options)
        # origin, unit vector and length of the rays; the streets are measured in
        # several threads, and the calls are not in order
        object.__setattr__(self, "kept", [])

    def polygons(self) -> np.ndarray:
        """What the rays cover, one polygon by continuous part of a side"""
        if not self.kept:
            return np.array([], dtype=object)
        shapes, owners, number = [], [], 0
        for origin, normal, length in self.kept:
            # the rays of a side follow each other
            apart = np.hypot(*np.diff(origin, axis=0, prepend=np.inf).T) > NEXT
            group = np.cumsum(apart) - 1
            first = np.flatnonzero(apart)
            last = np.r_[first[1:], len(group)] - 1
            # around a roundabout, the last ray is beside the first one
            closed = np.hypot(*(origin[last] - origin[first]).T) <= NEXT
            closed &= last - first > 2
            several = np.repeat(last > first, last - first + 1)
            order = np.r_[np.flatnonzero(several), first[closed]]
            order = order[np.argsort(group[order], kind="stable")]
            ends = origin + length[:, None] * normal
            if len(order):
                sides = side_shapes(origin[order], ends[order], group[order])
                owners.append(sides[0] + number)
                shapes.append(sides[1])
            alone = first[first == last]
            pair = np.stack([origin[alone], ends[alone]], axis=1)
            owners.append(group[alone] + number)
            thin = shapely.linestrings(pair)
            shapes.append(shapely.buffer(thin, 0.01, cap_style="flat"))
            number += len(first)
        return union(np.concatenate(shapes), np.concatenate(owners), number)


def _end(
    origin: np.ndarray,
    normal: np.ndarray,
    low: np.ndarray,
    far: np.ndarray,
    land: np.ndarray,
    away: np.ndarray,
    size: int,
    image: Image,
    ground: Ground,
    crs,
) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the end of the ground on each ray in an image, see _ends, and whether
    the image has data up to there. The points are read from the axis outwards, and no
    farther than the end"""
    asked = away <= far[:, None] + ground.edge
    known, other = np.ones(asked.shape, bool), np.zeros(asked.shape, bool)
    end = np.full(len(origin), np.inf)
    going = np.arange(len(origin))
    cuts = np.searchsorted(away, [0, *BANDS, np.inf])
    same = crs is not None and getattr(image, "crs", None) == crs
    for first, last in zip(cuts[:-1], cuts[1:], strict=True):
        if first == last or not len(going):
            continue
        ray, place = np.nonzero(asked[going, first:last])
        ray, place = going[ray], place + first
        xy = origin[ray] + away[place, None] * normal[ray]
        if same:
            points = pd.DataFrame(xy, columns=["x", "y"], copy=False)
        else:
            points = gpd.GeoSeries(gpd.points_from_xy(*xy.T), crs=crs)
        values = image.sample(points).iloc[:, 0]
        known[ray, place] = values.notna().to_numpy(bool)
        other[ray, place] = ~values.isin(ground.classes).fillna(False).to_numpy(bool)
        part = other[going, :last]
        behind = away[:last] > land[going, None]
        known[going, :last] |= behind
        part = (part | behind) & (away[:last] > low[going, None])
        # length without ground from each point on
        count = np.cumsum(np.pad(part, ((0, 0), (1, 0))), axis=1, dtype=np.int32)
        stop = count[:, size:] - count[:, :-size] == size
        found = stop.any(axis=1)
        end[going[found]] = away[stop[found].argmax(axis=1)] - ground.step / 2
        # without data, an other image is read: no need to go on either
        lost = ~known[going, :last].all(axis=1)
        going = going[~(found | lost)]
    # what is beyond the end does not matter
    whole = (known | (away > end[:, None] + ground.edge)).all(axis=1)
    return end, whole


def _ends(
    origin: np.ndarray,
    normal: np.ndarray,
    low: np.ndarray,
    far: np.ndarray,
    ground: Ground,
    crs,
) -> np.ndarray:
    """Distance to the end of the ground on each ray beyond low: infinite when it
    goes on up to far, where the image is not needed any more, NaN without image"""
    far = np.minimum(far, ground.reach)
    if isinstance(ground, Rays):
        if len(origin):
            # up to the length without ground that ends it
            ground.kept.append((origin, normal, far + ground.edge))
        return np.full(len(origin), np.nan)
    away = np.arange(ground.step / 2, ground.reach, ground.step)
    land = np.full(len(origin), np.inf)
    if ground.land is not None and len(origin):
        if ground.land.crs != crs:
            raise ValueError("private and streets must have the same CRS")
        land = ground.land.first(origin, normal, low, ground.reach)
    size = max(int(round(ground.edge / ground.step)), 1)
    res = np.full(len(origin), np.nan)
    rows = max(POINTS // len(away), 1)
    for start in range(0, len(origin), rows):
        left = np.arange(start, min(start + rows, len(origin)))
        for image in ground.images:
            if not len(left):
                break
            rays = (origin[left], normal[left], low[left], far[left], land[left])
            if isinstance(image, Outlines):
                if image.crs != crs:
                    raise ValueError("polygons and streets must have the same CRS")
                end, whole = image.end(*rays, ground.edge)
            else:
                end, whole = _end(*rays, away, size, image, ground, crs)
            res[left[whole]] = end[whole]
            left = left[~whole]
    return res


def ground_limits(
    origin: np.ndarray,
    normal: np.ndarray,
    group: np.ndarray,
    mini: np.ndarray,
    distance: np.ndarray,
    wall: np.ndarray,
    skipped: np.ndarray,
    step: float,
    ground: Ground,
    crs,
) -> tuple[np.ndarray, np.ndarray]:
    """Limits of a side of some streets, from their facades and the images.

    Parameters
    ----------
    origin, normal : numpy.ndarray
        Points along the axes, and unit vectors towards the side.
    group : numpy.ndarray
        Street of each point, the points of a street follow each other.
    mini, distance : numpy.ndarray
        Minimum width of the side, and distance to the facade where wall is True.
    skipped : numpy.ndarray
        Points that keep their facade or minimum, as in the squares.
    step : float
        Distance between two points along a street, in metres.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Distance of the limit from the axis, and what gives it: FACADE, IMAGE or
        MINIMUM.
    """
    limit = np.where(wall, distance, mini)
    source = np.where(wall, FACADE, MINIMUM)
    use = np.flatnonzero(~skipped)
    if not len(use):
        return limit, source
    g, low = group[use], mini[use]
    seen = pd.Series(np.where(wall[use], distance[use], np.nan))
    # equal parts of each street, their numbers follow each other
    streets = pd.Series(g).groupby(g)
    size = streets.transform("size")
    count = (size * step / ground.stretch).round().clip(lower=1)
    piece = (streets.cumcount() * count // size).to_numpy()
    piece = np.cumsum((np.diff(g, prepend=-1) != 0) | (np.diff(piece, prepend=0) != 0))
    part = seen.notna().groupby(piece).transform("mean")
    gap = (seen - seen.groupby(piece).transform("median")).abs()
    regular = (part >= ground.share) & (
        gap.groupby(piece).transform("median") <= ground.spread
    )
    # the end of the ground is beyond the minimum: closer facades are not set back
    behind = (seen - low).groupby(piece).transform("median")
    asked = np.flatnonzero(~regular | (behind > ground.setback))
    if not len(asked):
        return limit, source
    # no farther than the facades; the ground without end up to an open side, as a
    # car park, tells nothing
    far = np.minimum(seen.fillna(ground.reach).to_numpy(), ground.reach)
    end = np.full(len(use), np.nan)
    rays = use[asked]
    end[asked] = _ends(origin[rays], normal[rays], low[asked], far[asked], ground, crs)

    known = np.isfinite(end) | (~np.isnan(end) & seen.notna().to_numpy())
    end = pd.Series(np.where(known, np.minimum(end, far), np.nan))
    size = max(int(round(ground.window / step)) // 2 * 2 + 1, 1)
    end = end.groupby(g).rolling(size, center=True, min_periods=max(size // 4, 1))
    end = end.median().droplevel(0).sort_index()
    end = np.maximum(np.minimum(end.to_numpy(), far), np.minimum(low, far))

    back = (seen - end).groupby(piece).transform("median") <= ground.setback
    # without image, the facades are kept
    kept = (regular & back).to_numpy() | np.isnan(end)
    limit[use] = np.where(kept, limit[use], end)
    source[use] = np.where(kept, source[use], IMAGE)
    return limit, source


def _around(limit: np.ndarray, row: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Limits smoothed around each closed line, the unknown ones between their
    neighbours, low where a line has none. The rays of a row follow each other"""
    size = len(limit)
    # three turns, the middle one has neighbours on both sides
    turn = np.repeat([0, 1, 2], size)
    index = np.tile(np.arange(size), 3)
    order = np.lexsort((turn, row[index]))
    index, turn = index[order], turn[order]
    empty = pd.Series(limit).groupby(row).transform("count").eq(0).to_numpy()
    values = pd.Series(np.where(empty, low, limit)[index])
    window = int(round(RING_WINDOW / RING_STEP)) // 2 * 2 + 1
    near = values.groupby(row[index]).rolling(window, center=True, min_periods=1)
    near = near.median().droplevel(0).sort_index()
    values = near.where(values.notna()).interpolate(limit_direction="both")
    res = np.empty(size)
    res[index[turn == 1]] = values[turn == 1]
    return res


def roundabout_polygons(
    cores: np.ndarray,
    half: np.ndarray,
    streets: np.ndarray,
    solid: np.ndarray,
    ground: Ground,
    crs,
) -> np.ndarray:
    """Right-of-way of the roundabouts, up to the end of the ground around them.

    Parameters
    ----------
    cores : numpy.ndarray
        Convex hull of the axes of each roundabout.
    half : numpy.ndarray
        Half width of the carriageway of each roundabout, its smallest limit.
    streets, solid : numpy.ndarray
        Polygons of the streets that meet the roundabouts, where they stop, and
        obstacles.

    Returns
    -------
    numpy.ndarray
        One polygon for each core, None when most of it has no image.
    """
    res = np.full(len(cores), None, dtype=object)
    if not len(cores):
        return res
    reach = ground.reach
    rays = gh.outward_rays(gpd.GeoSeries(cores), RING_STEP, reach, RING_TURN)
    row = rays["row"].to_numpy(int)
    origin = rays[["x", "y"]].to_numpy(float)
    normal = rays[["dx", "dy"]].to_numpy(float) / reach
    low = half[row]

    def first(polygons):
        """Distance to the first polygon of each ray, 0 inside of one"""
        near = shapely.STRtree(polygons).query(cores, "dwithin", distance=reach)[1]
        near = polygons[np.unique(near)]
        if not len(near):
            return np.full(len(rays), np.inf)
        hits = gh.RayCaster(gpd.GeoSeries(near)).first(rays)
        distance = hits["distance"].mask(hits["covered"], 0.0)
        return distance.fillna(np.inf).to_numpy(float)

    wall, street = first(solid), first(streets)
    # the streets are not known yet when the images are not
    far = wall if isinstance(ground, Rays) else np.minimum(wall, street)
    end = _ends(origin, normal, low, far, ground, crs)
    seen = pd.Series(~np.isnan(end)).groupby(row).mean()
    seen = seen.reindex(range(len(cores)), fill_value=0) >= RING_SEEN
    end = np.fmin(end, wall)
    mouth = np.isfinite(street) & ~(street > end)
    # the ground without end, as a car park, tells nothing
    limit = np.where(mouth | ~np.isfinite(end), np.nan, end)
    limit = np.where(mouth, street, _around(limit, row, low))
    limit = np.maximum(limit, low)

    found = np.flatnonzero(seen)
    kept = np.isin(row, found)
    if not len(found):
        return res
    corners = (origin + limit[:, None] * normal)[kept]
    rings = shapely.linearrings(corners, indices=pd.factorize(row[kept])[0])
    polygons = shapely.union(shapely.make_valid(shapely.polygons(rings)), cores[found])
    polygons = without(polygons, solid)
    for distance in (-RING_OPENING, RING_OPENING):
        polygons = gh.in_threads(shapely.buffer, polygons, distance, threads=THREADS)
    around = shapely.buffer(cores[found], half[found])
    polygons = without(shapely.union(polygons, around), solid)
    # the part of the roundabout, without what an obstacle cuts from it
    parts, index = shapely.get_parts(polygons, return_index=True)
    shared = shapely.area(shapely.intersection(parts, cores[found][index]))
    order = np.lexsort((-shared, index))
    keys, best = np.unique(index[order], return_index=True)
    res[found[keys]] = parts[order[best]]
    return res


def ring_widths(
    lines: np.ndarray, cores: np.ndarray, polygons: np.ndarray, half: np.ndarray
) -> pd.DataFrame:
    """Widths of the outer side of the arcs of roundabouts, as segments, from the core
    and the polygon of the roundabout of each one and its half carriageway: ``row`` in
    lines, ``side``, ``start``, ``end`` (from 0 to 1), ``value`` and ``slope``"""
    rays = gh.perpendicular_rays(
        gpd.GeoSeries(lines), 1.0, WIDEST, fit=True, tangent=1.0, geometry=False
    )
    row, side = rays["row"].to_numpy(int), rays["side"].to_numpy()
    origin = rays[["x", "y"]].to_numpy(float)
    vector = rays[["dx", "dy"]].to_numpy(float)
    segments = shapely.linestrings(np.stack([origin, origin + vector], axis=1))
    # the rays of the inner side go through the roundabout
    inside = shapely.length(shapely.intersection(segments, cores[row]))
    inside = pd.Series(inside).groupby([row, side]).sum().unstack()
    outer = np.where(inside[1] <= inside[-1], 1, -1)
    kept = np.flatnonzero(side == pd.Series(outer, index=inside.index)[row].to_numpy())
    kept = kept[np.lexsort((rays["position"].to_numpy()[kept], row[kept]))]
    row, side, origin = row[kept], side[kept], origin[kept]
    position = rays["position"].to_numpy()[kept]
    normal = vector[kept] / WIDEST

    pieces, ray = shapely.get_parts(
        shapely.intersection(segments[kept], polygons[row]), return_index=True
    )
    near = shapely.distance(shapely.points(origin[ray]), pieces) < 0.3
    limit = np.zeros(len(kept))
    np.maximum.at(limit, ray[near], shapely.length(pieces[near]))
    limit = np.maximum(limit, half[row])
    limit, part = straight_limits(
        limit, row, position, swept(origin, normal, limit, row), half[row]
    )
    size = shapely.length(lines)
    limits = {"row": row, "side": side, "position": position, "limit": limit}
    limits["part"] = part
    ends = pd.DataFrame({"begin": 0.0, "stop": size})
    res = segment_intervals(pd.DataFrame(limits), ends)
    res["slope"] *= size[res["row"].to_numpy()]
    res[["start", "end"]] /= size[res["row"].to_numpy()][:, None]
    return res


def ring_polygons(
    lines: np.ndarray,
    number: np.ndarray,
    cores: np.ndarray,
    half: np.ndarray,
    arcs: np.ndarray,
    stored,
) -> np.ndarray:
    """Polygons of the roundabouts from the stored widths of their arcs (see
    StoredWidths), None without any. number is the roundabout of each line, -1 for
    none, cores and half are those of each roundabout"""
    res = np.full(len(cores), None, dtype=object)
    rows = pd.Series(np.arange(len(arcs)), index=arcs)[number >= 0]
    parts = stored.parts[stored.parts["arc"].isin(rows.index)]
    if not len(parts):
        return res
    parts = parts.assign(row=rows.reindex(parts["arc"]).to_numpy(int))
    rays = gh.perpendicular_rays(
        gpd.GeoSeries(lines), 1.0, 1.0, fit=True, tangent=1.0, geometry=False
    )
    size = shapely.length(lines)
    row, side = rays["row"].to_numpy(int), rays["side"].to_numpy(int)
    at = np.minimum(rays["position"].to_numpy() / size[row], 1)
    value, part = widths_at(parts, row, side, at)
    rays = rays.assign(value=value, part=part, group=row * 2 + (side == 1), at=at)
    rays = rays.dropna(subset="value").sort_values(["group", "at"])
    axis, facade, group = right_angles(
        rays[["x", "y"]].to_numpy(float),
        rays["value"].to_numpy(float),
        rays[["dx", "dy"]].to_numpy(float),
        rays["group"].to_numpy(),
        rays["part"].to_numpy(),
    )
    owner, shapes = side_shapes(axis, facade, group)
    owner = number[owner // 2]
    found = np.unique(owner)
    around = shapely.union(shapely.buffer(cores[found], half[found]), cores[found])
    joined = union(np.r_[shapes, around], np.r_[owner, found], len(cores))
    res[found] = joined[found]
    return res
