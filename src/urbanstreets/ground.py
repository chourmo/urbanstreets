"""Limit of the ground of the streets in images, where the facades do not tell it."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import geopandas as gpd
import numpy as np
import pandas as pd

# points read at once, to bound the memory
POINTS = 1_000_000
# what gives the limit of a side at a point of the axis
FACADE, IMAGE, MINIMUM = 0, 1, 2


class Image(Protocol):
    """What is needed of an image: a RasterSeries of rasterhelpers has it."""

    def sample(self, points: gpd.GeoSeries) -> pd.DataFrame:
        """Value under each point in the first column, NA without data"""


@dataclass(frozen=True)
class Ground:
    """Images of the land cover, and how they are used by Streets.right_of_way.

    The facades bound a side of a street when they are regular: most of the rays
    touch one, at about the same distance, not far behind the end of the ground.
    Else the limit of the side is the end of the ground in the images: the
    carriageway, the parking lanes and the sidewalks, up to the plants, the walls or
    the buildings. It stays between the minimum of the street and its facades.

    Parameters
    ----------
    images : image or sequence of images
        Land cover, as written by ``RasterSeries.segment_to_folder`` of rasterhelpers:
        anything with its ``sample`` method. A ray reads the first image that has
        data on its whole length.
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
        the images.

    Examples
    --------
    >>> import rasterhelpers as rh  # doctest: +SKIP
    >>> cover = rh.RasterSeries.from_folder("land_cover/")  # doctest: +SKIP
    >>> ground = Ground(cover, classes=(3, 7))  # doctest: +SKIP
    """

    images: Image | Sequence[Image]
    classes: Sequence[int]
    share: float = 0.7
    spread: float = 1.0
    setback: float = 8.0
    reach: float = 25.0
    edge: float = 1.0
    stretch: float = 100.0
    window: float = 30.0
    step: float = 0.2

    def __post_init__(self) -> None:
        images = self.images
        images = (images,) if hasattr(images, "sample") else tuple(images)
        if not images or not all(hasattr(x, "sample") for x in images):
            raise ValueError("images are RasterSeries, or have the same sample method")
        # the dataclass is frozen
        object.__setattr__(self, "images", images)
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


def _ends(
    origin: np.ndarray, normal: np.ndarray, low: np.ndarray, ground: Ground, crs
) -> np.ndarray:
    """Distance to the end of the ground on each ray beyond low: infinite when it
    goes on up to the reach, NaN without image"""
    away = np.arange(ground.step / 2, ground.reach, ground.step)
    size = max(int(round(ground.edge / ground.step)), 1)
    res = np.full(len(origin), np.nan)
    rows = max(POINTS // len(away), 1)
    for start in range(0, len(origin), rows):
        left = np.arange(start, min(start + rows, len(origin)))
        for image in ground.images:
            if not len(left):
                break
            xy = origin[left, None] + away[None, :, None] * normal[left, None]
            points = gpd.GeoSeries(
                gpd.points_from_xy(xy[..., 0].ravel(), xy[..., 1].ravel()), crs=crs
            )
            values = image.sample(points).iloc[:, 0]
            known = values.notna().to_numpy(bool).reshape(len(left), -1)
            other = ~values.isin(ground.classes).fillna(False).to_numpy(bool)
            other = other.reshape(len(left), -1) & (away > low[left, None])
            # length without ground from each point on
            count = np.cumsum(np.pad(other, ((0, 0), (1, 0))), axis=1)
            stop = count[:, size:] - count[:, :-size] == size
            found = stop.any(axis=1)
            end = np.where(found, away[stop.argmax(axis=1)] - ground.step / 2, np.inf)
            # what is beyond the end does not matter
            whole = (known | (away > end[:, None] + ground.edge)).all(axis=1)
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
    end = np.full(len(use), np.nan)
    end[asked] = _ends(origin[use[asked]], normal[use[asked]], low[asked], ground, crs)

    # no farther than the facades; the ground without end up to an open side, as a
    # car park, tells nothing
    far = np.minimum(seen.fillna(ground.reach).to_numpy(), ground.reach)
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
