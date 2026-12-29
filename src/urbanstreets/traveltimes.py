"""Travel times of the walk and the bike: slopes, curvature, crossings and pedestrian
zones, see the methods of Streets with the same names."""

import geometryhelpers as gh
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa

# bike speed models of Flügel et al. (TØI, Oslo, Table 5.1, speedmodel_TRPa_final):
# log-speed coefficients by link gradient class, relative to the 0-1 % class, and
# of the horizontal curvature index (length / air distance - 1), for the bicycle and
# the electric bike. Gradients are given at the centre of their class.
OSLO_GRADIENTS = np.array(
    [-10, -8, -6.5, -5.5, -4.5, -3.5, -2.5, -1.5, -0.5]
    + [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 8, 10]
)
OSLO_BIKE = {
    False: np.array(
        [0.0491, 0.1081, 0.1357, 0.1795, 0.1802, 0.1494, 0.1124, 0.0589, 0.0412]
        + [0, -0.0973, -0.1299, -0.1951, -0.2669, -0.3034, -0.3854, -0.3949, -0.4267]
    ),
    True: np.array(
        [0.0518, 0.0617, 0.1228, 0.1861, 0.1488, 0.1196, 0.0779, 0.0312, 0.0196]
        + [0, -0.0376, -0.077, -0.0778, -0.1218, -0.1448, -0.1807, -0.2434, -0.3232]
    ),
}
OSLO_CURVATURE = {False: -0.2230, True: -0.1945}
# the largest curvature index of the Oslo data
OSLO_MAX_CURVATURE = 1.5


def _walk_ratio(slope: np.ndarray) -> np.ndarray:
    """Walking speed relative to the flat, Tobler's hiking function"""
    return np.exp(-3.5 * (np.abs(slope + 0.05) - 0.05))


def _bike_ratio(slope: np.ndarray, electric: bool = False) -> np.ndarray:
    """Cycling speed relative to the flat, from the Oslo gradient classes linearly
    interpolated, 1 for a slope of 0"""
    coef = OSLO_BIKE[electric]
    flat = np.interp(0, OSLO_GRADIENTS, coef)
    return np.exp(np.interp(slope * 100, OSLO_GRADIENTS, coef) - flat)


def walk_time(
    streets,
    default_speed: float,
    urban_penalty: float,
    reverse: bool,
    zone_size: int | None,
) -> pd.Series:
    """Travel time of a pedestrian in seconds"""
    if streets.length is None:
        streets.cache_lengths()
    factor = streets.slope_factor(_walk_ratio, clip=0.25, reverse=reverse)
    time = streets.travel_time(streets.data[streets.length], default_speed) * factor
    return time + streets.crossing_penalty(urban_penalty, "walk", zone_size)


def bike_time(
    streets,
    default_speed: float,
    bike_lane_bonus: float,
    urban_penalty: float,
    reverse: bool,
    electric: bool,
    zone_size: int | None,
    pedestrian_speed: float | None,
) -> pd.Series:
    """Travel time of a bike in seconds"""
    if streets.length is None:
        streets.cache_lengths()
    factor = streets.slope_factor(
        lambda slope: _bike_ratio(slope, electric), clip=0.10, reverse=reverse
    )
    factor = factor * np.exp(-OSLO_CURVATURE[electric] * streets.curvature())
    time = streets.travel_time(streets.data[streets.length], default_speed) * factor

    # walking pace in pedestrian zones
    if pedestrian_speed is not None:
        slow = streets.pedestrian_zones().notna().to_numpy()
        values = time.to_numpy(dtype=float, na_value=np.nan)
        length = streets.data[streets.length].to_numpy(dtype=float, na_value=np.nan)
        walking = streets.travel_time(length, pedestrian_speed)
        values = np.where(slow, np.fmax(values, walking), values)
        time = pd.Series(values, index=time.index, name=time.name)

    mode = "vae" if electric else "velo"
    time = time + streets.crossing_penalty(urban_penalty, mode, zone_size)

    # bonus for the bike lanes usable in the direction of travel
    time.loc[streets.bike_lanes(reverse).to_numpy()] *= 1 - bike_lane_bonus

    return time


def bike_lanes(streets, reverse: bool) -> pd.Series:
    """True for the streets with a bike lane usable in a direction"""
    res = pd.Series(False, index=streets.data.index)
    way = streets.backward if reverse else streets.forward
    for col in [
        streets.cyclable,
        f"{streets.cyclable}_gauche",
        f"{streets.cyclable}_droit",
    ]:
        if col not in streets.data.columns:
            continue
        lane = streets.data[col]
        usable = lane.notna()
        dtype = lane.dtype
        if (
            isinstance(dtype, pd.ArrowDtype)
            and pa.types.is_struct(dtype.pyarrow_dtype)
            and dtype.pyarrow_dtype.get_field_index("sens") >= 0
        ):
            sens = lane.struct.field("sens")
            usable &= sens.isna() | sens.eq(way)
        res |= usable.fillna(False).astype(bool)
    return res


def pedestrian_zones(streets, min_size: int) -> pd.Series:
    """Pedestrian zone of each street"""
    urban = streets.data[streets.urbain].eq(True).fillna(False).astype(bool)
    car = streets.data[streets.acces_vl]
    no_car = (car.eq(False).fillna(False) | car.isna()).astype(bool)
    lanes = streets.bike_lanes() | streets.bike_lanes(reverse=True)
    mask = (
        urban
        & no_car
        & streets.is_public_acces("walk")
        & streets.is_public_acces("velo")
        & ~lanes
    )

    res = pd.Series(pd.NA, index=streets.data.index, dtype="Int64", name="zone")
    df = streets.data.loc[mask.to_numpy()]
    if df.empty:
        return res
    comp = pg.components(df, streets.source, streets.target)
    counts = comp.value_counts()
    counts = counts[counts >= min_size]
    number = pd.Series(np.arange(len(counts)), index=counts.index)
    comp = comp[comp.isin(counts.index)]
    res.loc[comp.index] = comp.map(number).to_numpy()
    return res


def crossing_penalty(
    streets, penalty: float, mode: str, zone_size: int | None
) -> pd.Series:
    """Crossing penalty in seconds of each urban street"""
    src, tgt = streets.data[streets.source], streets.data[streets.target]
    degree = pd.concat([src, tgt]).value_counts()
    crossing = degree >= 3

    if zone_size is not None:
        urban = streets.data[streets.urbain].eq(True).fillna(False).astype(bool)
        car_closed = streets.data[streets.acces_vl].eq(False).fillna(False)
        zone = _zone_nodes(
            streets, car_closed & streets.is_full_acces("walk") & urban, zone_size
        )
        if mode in ("velo", "vae"):
            bike = _zone_nodes(
                streets, car_closed & streets.is_full_acces("velo") & urban, zone_size
            )
            nodes = zone.index.union(bike.index)
            zone = zone.reindex(nodes, fill_value=False) | bike.reindex(
                nodes, fill_value=False
            )
        # nodes where every street is closed to cars
        car_free = (
            pd.concat([car_closed, car_closed])
            .groupby(pd.concat([src, tgt]).to_numpy())
            .all()
        )
        crossing &= ~(zone.reindex(crossing.index, fill_value=False) & car_free)

    ends = src.map(crossing).astype(int) + tgt.map(crossing).astype(int)
    urban = streets.data[streets.urbain].eq(True).fillna(False).astype(bool)
    return (ends * penalty / 2).where(urban, 0.0).astype(float)


def _zone_nodes(streets, mask: pd.Series, size: int) -> pd.Series:
    """Boolean Series indexed by node, True for the nodes of the connected
    components of the masked streets with at least size streets"""
    df = streets.data.loc[mask.to_numpy()]
    if df.empty:
        return pd.Series(dtype=bool)
    comp = pg.components(df, streets.source, streets.target)
    big = comp.map(comp.value_counts()).ge(size).to_numpy()
    nodes = pd.concat([df[streets.source], df[streets.target]])
    return pd.Series(np.tile(big, 2), index=nodes.to_numpy()).groupby(level=0).any()


def slope_factor(streets, ratio, clip: float, reverse: bool) -> pd.Series:
    """Ratio of the travel time with the slope to the time on the flat"""
    geometry = streets.geometry.reset_index(drop=True)
    segments = gh.segment_slopes(geometry)
    line = segments.index.to_numpy()
    dx = segments["length"].to_numpy()
    # no Z or null length: flat
    slope = np.nan_to_num(segments["slope"].to_numpy())
    if reverse:
        slope = -slope
    slope = np.clip(slope, -clip, clip)

    n = len(geometry)
    time = np.bincount(line, dx / ratio(slope), minlength=n)
    flat = np.bincount(line, dx, minlength=n)
    factor = np.divide(time, flat, out=np.ones(n), where=flat > 0)
    return pd.Series(factor, index=streets.data.index)
