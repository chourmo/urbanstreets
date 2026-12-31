"""Street network written by BDTopoFilter, for routing and analysis by mode."""

import logging
from collections.abc import Collection
from dataclasses import fields
from pathlib import Path

import geometryhelpers as gh
import geopandas as gpd
import pandas as pd
import pandasgraph as pg

from urbanstreets.columns import COLUMNS
from urbanstreets.corrections import apply_corrections, limit_lines
from urbanstreets.facades import add_facades, facade_rays, service_roads
from urbanstreets.ground import Ground, Rays
from urbanstreets.islands import ISLAND_COLUMNS, LANE_COLUMN, add_islands
from urbanstreets.junctions import JunctionOptions
from urbanstreets.metrics import facade_lines, facade_metrics
from urbanstreets.rightofway import right_of_way
from urbanstreets.strokes import strokes
from urbanstreets.traveltimes import (
    OSLO_MAX_CURVATURE,
    bike_lanes,
    bike_time,
    crossing_penalty,
    pedestrian_zones,
    slope_factor,
    walk_time,
)
from urbanstreets.utils import (
    ROW_GROUP_SIZE,
    from_geoparquet_safe,
    to_geoparquet_safe,
)
from urbanstreets.widths import (
    add_right_of_way,
    has_widths,
    refine_right_of_way,
    stored_ground_area,
    stored_right_of_way,
)

# modes and their access and direction attributes, as named in the attrs
MODES = {
    "vl": ("acces_vl", "dir_vl"),
    "velo": ("acces_velo", "dir_velo"),
    # electric bike: the streets of bikes, with its own travel times
    "vae": ("acces_velo", "dir_velo"),
    "tc": ("acces_transit", "dir_transit"),
    "walk": ("acces_pieton", "dir_pieton"),
}

# attrs naming a column of the data, checked when they are set
COLUMN_ATTRS = (
    "source",
    "target",
    "acces_vl",
    "acces_velo",
    "acces_transit",
    "acces_pieton",
    "dir_vl",
    "dir_velo",
    "dir_transit",
    "dir_pieton",
    "vitesse_vl",
    "urbain",
)

# attrs of the direction values and of the bike lane column
VALUE_ATTRS = ("forward", "backward", "bidi", "amenagement_cyclable")


class _Column:
    """An attribute naming a column of Streets.data, checked when it is set"""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return obj.__dict__["_" + self.name]

    def __set__(self, obj, value):
        if value not in obj.data.columns:
            raise ValueError(f"{value} is not a column in street data")
        obj.__dict__["_" + self.name] = value


class Streets:
    """Street network written by BDTopoFilter, one row per arc.

    The column names and the direction values are read from the attrs of the
    GeoDataFrame, written by BDTopoFilter. Modes are ``"vl"`` (cars),
    ``"velo"`` (bikes), ``"vae"`` (electric bikes, on the streets of bikes),
    ``"tc"`` (transit) and ``"walk"``.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        Arcs written by BDTopoFilter, with their attrs. It is copied.

    Attributes
    ----------
    data : geopandas.GeoDataFrame
        The arcs.
    source, target : str
        Node id columns.
    acces_vl, acces_velo, acces_transit, acces_pieton : str
        Access columns: True if open, False if closed, NA if restricted.
    dir_vl, dir_velo, dir_transit, dir_pieton : str
        Direction columns: forward (along the geometry), backward (against it)
        or bidi (both ways).
    vitesse_vl, urbain : str
        Car speed and urban columns.
    forward, backward, bidi
        Direction values.
    length : str
        Length column (``longueur``), added from the geometry if missing.

    See Also
    --------
    BDTopoFilter : builds the network.

    Examples
    --------
    >>> streets = Streets.from_parquet("streets.parquet")  # doctest: +SKIP
    >>> graph = streets.graph_for_mode("velo")  # doctest: +SKIP
    """

    source = _Column()
    target = _Column()
    acces_vl = _Column()
    acces_velo = _Column()
    acces_transit = _Column()
    acces_pieton = _Column()
    dir_vl = _Column()
    dir_velo = _Column()
    dir_transit = _Column()
    dir_pieton = _Column()
    vitesse_vl = _Column()
    urbain = _Column()

    def __init__(self, df: gpd.GeoDataFrame):
        self.data = df.copy()
        self.parse_attrs(df.attrs)

        # cache length column
        self.length = None
        self.cache_lengths()

    def parse_attrs(self, attrs: dict) -> None:
        """Set the column names and the direction values from attrs.

        Parameters
        ----------
        attrs : dict
            Attrs of a GeoDataFrame written by BDTopoFilter.

        Raises
        ------
        ValueError
            If attrs miss a column name or a direction value.
        """
        missing = [k for k in COLUMN_ATTRS + VALUE_ATTRS if k not in (attrs or {})]
        if missing:
            raise ValueError(
                f"attrs of the GeoDataFrame miss {missing}: read a file written by "
                "BDTopoFilter"
            )
        # kept to write them again, as some operations such as merge lose
        # data.attrs
        self.attrs = dict(attrs)
        for k, v in attrs.items():
            setattr(self, k, v)

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> "Streets":
        """Read a file written by BDTopoFilter or Streets.

        Parameters
        ----------
        path : str or pathlib.Path
            The GeoParquet file.
        bbox : tuple of float, optional
            ``(xmin, ymin, xmax, ymax)`` in the CRS of the file: only the arcs
            that intersect it are read, with the row groups that cover it.

        Returns
        -------
        Streets
        """
        return cls(from_geoparquet_safe(path, bbox=bbox))

    def to_parquet(
        self,
        path: str | Path,
        compression: str = "zstd",
        row_group_size: int = ROW_GROUP_SIZE,
    ) -> None:
        """Save to a GeoParquet file with the attrs, as BDTopoFilter.to_parquet.

        Rows are sorted by the Hilbert distance of their geometry, with a
        covering bbox, for fast reads of an area. The folder is created if
        needed.

        Parameters
        ----------
        path : str or pathlib.Path
            The file.
        compression : str, default "zstd"
            Parquet compression.
        row_group_size : int, default 50000
            Rows in each row group.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.data.attrs = dict(self.attrs)
        to_geoparquet_safe(
            self.data,
            path,
            compression=compression,
            hilbert=True,
            covering_bbox=True,
            row_group_size=row_group_size,
            columns=COLUMNS,
        )

    def cache_lengths(self) -> None:
        """Add the length column from the geometry, if missing."""
        column = self.attrs.get("length", "longueur")
        if column not in self.data.columns:
            self.data[column] = self.geometry.length
        self.length = column

    @property
    def geometry(self) -> gpd.GeoSeries:
        """The geometry column."""
        return self.data[self.geometry_name]

    @property
    def geometry_name(self) -> str:
        """Name of the geometry column."""
        return self.data.geometry.name

    @property
    def cyclable(self) -> str:
        """Name of the bike lane column, read from the attrs."""
        return self.amenagement_cyclable

    # ----------------------------------------------------------------------------------
    # direction and access columns of a mode

    @staticmethod
    def validate_mode(mode: str) -> bool:
        """Check that a mode is supported.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.

        Returns
        -------
        bool
            True.

        Raises
        ------
        ValueError
            If the mode is not supported.
        """
        if mode not in MODES:
            raise ValueError(f"mode {mode} not supported, use one of {list(MODES)}")
        return True

    def modal_direction(self, mode: str) -> str:
        """Name of the direction column of a mode.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.

        Returns
        -------
        str
        """
        self.validate_mode(mode)
        return getattr(self, MODES[mode][1])

    def modal_access(self, mode: str) -> str:
        """Name of the access column of a mode.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.

        Returns
        -------
        str
        """
        self.validate_mode(mode)
        return getattr(self, MODES[mode][0])

    def _direction_mask(
        self, mode: str, value, mask: pd.Series | pd.Index | None = None
    ) -> pd.Series:
        """Boolean Series, True if the street has the direction value or is
        bidirectional. A bidi value of None means bidirectional streets are NA"""
        direction = self.data[self.modal_direction(mode)]
        dir_mask = direction.eq(value).fillna(False)
        if self.bidi is None:
            dir_mask |= direction.isna()
        else:
            dir_mask |= direction.eq(self.bidi).fillna(False)
        dir_mask = dir_mask.astype(bool)
        if mask is None:
            return dir_mask
        return dir_mask.loc[mask]

    def is_forward(
        self, mode: str, mask: pd.Series | pd.Index | None = None
    ) -> pd.Series:
        """True for the streets the mode can use along the geometry.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        mask : pandas.Series or pandas.Index, optional
            Rows to return, all if None.

        Returns
        -------
        pandas.Series
            Booleans, one way along the geometry or both ways.
        """
        return self._direction_mask(mode, self.forward, mask)

    def is_backward(
        self, mode: str, mask: pd.Series | pd.Index | None = None
    ) -> pd.Series:
        """True for the streets the mode can use against the geometry.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        mask : pandas.Series or pandas.Index, optional
            Rows to return, all if None.

        Returns
        -------
        pandas.Series
            Booleans, one way against the geometry or both ways.
        """
        return self._direction_mask(mode, self.backward, mask)

    def is_full_acces(self, mode: str, mask: pd.Series | None = None) -> pd.Series:
        """True for the streets open to the mode, even with a restricted access.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        mask : pandas.Series, optional
            Rows to return, all if None.

        Returns
        -------
        pandas.Series
            Booleans: access True or NA.
        """
        acces = self.data[self.modal_access(mode)]
        acces_mask = (acces.eq(True) | acces.isna()).fillna(False).astype(bool)
        if mask is None:
            return acces_mask
        return acces_mask[mask]

    def is_public_acces(self, mode: str, mask: pd.Series | None = None) -> pd.Series:
        """True for the streets open to the mode without restriction.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        mask : pandas.Series, optional
            Rows to return, all if None.

        Returns
        -------
        pandas.Series
            Booleans: access True.
        """
        acces = self.data[self.modal_access(mode)]
        acces_mask = acces.eq(True).fillna(False).astype(bool)
        if mask is None:
            return acces_mask
        return acces_mask[mask]

    def df_for_mode(
        self,
        mode: str,
        restricted: bool = False,
        travel_time: bool = False,
    ) -> gpd.GeoDataFrame:
        """The streets open to a mode.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        restricted : bool, default False
            Keep the streets with a restricted access (NA) too.
        travel_time : bool, default False
            Add ``travel_time`` and ``reverse_travel_time`` columns, in seconds,
            along and against the geometry.

        Returns
        -------
        geopandas.GeoDataFrame
            Source, target, direction and geometry columns, with attrs naming
            these columns and giving the direction values.
        """
        dir_col = self.modal_direction(mode)

        if restricted:
            mask = self.is_full_acces(mode)
        else:
            mask = self.is_public_acces(mode)

        cols = [self.source, self.target, dir_col, self.geometry_name]

        df = self.data.loc[mask, cols].copy()
        df.attrs = {
            "source": self.source,
            "target": self.target,
            "direction": dir_col,
            "forward": self.forward,
            "backward": self.backward,
            "bidi": self.bidi,
        }
        if travel_time:
            df["travel_time"] = self.time_for_mode(mode).loc[df.index]
            df["reverse_travel_time"] = self.time_for_mode(mode, reverse=True).loc[
                df.index
            ]
            df.attrs["travel_time"] = "travel_time"
            df.attrs["reverse_travel_time"] = "reverse_travel_time"

        return df

    # ----------------------------------------------------------------------------------
    # graph based functions

    def graph_for_mode(self, mode: str, restricted: bool = False) -> pg.GeoPandasGraph:
        """Directed graph of the streets open to a mode, weighted by travel time.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        restricted : bool, default False
            Keep the streets with a restricted access (NA) too.

        Returns
        -------
        pandasgraph.GeoPandasGraph
            Arcs weighted by the travel time in seconds, along and against the
            geometry; points can be snapped to its nodes.
        """
        df = self.df_for_mode(mode, restricted=restricted, travel_time=True)
        return pg.GeoPandasGraph.from_lines(
            df,
            df.attrs["source"],
            df.attrs["target"],
            weights=df.attrs["travel_time"],
            reverse_weights=df.attrs["reverse_travel_time"],
            forward=self.is_forward(mode, df.index),
            backward=self.is_backward(mode, df.index),
        )

    def undirected_graph(self, mask: pd.Series | None = None) -> pg.PandasGraph:
        """Undirected graph weighted by length.

        Parameters
        ----------
        mask : pandas.Series, optional
            Streets to use, all if None.

        Returns
        -------
        pandasgraph.PandasGraph
        """
        if self.length is None:
            self.cache_lengths()
        _df = self.data if mask is None else self.data.loc[mask]

        return pg.PandasGraph.from_frame(
            _df, self.source, self.target, weights=self.length
        )

    def undirected_degrees(self, suffix: str = "_degrees") -> pd.DataFrame:
        """Degrees of the source and target nodes of each street.

        Parameters
        ----------
        suffix : str, default "_degrees"
            Suffix of the two columns, after the source and target names.

        Returns
        -------
        pandas.DataFrame
            Two columns, with the index of the data.
        """
        return pg.undirected_degrees(self.data, self.source, self.target, suffix=suffix)

    # ----------------------------------------------------------------------------------
    # graph simplification

    def _ordered_topology(self, ordered_source: str, ordered_target: str):
        """Add columns for source and target such as ordered_source <=
        ordered_target"""
        df = self.data.copy()
        df[ordered_source] = df[[self.source, self.target]].min(axis=1)
        df[ordered_target] = df[[self.source, self.target]].max(axis=1)
        return df

    def drop_self_loops(self) -> None:
        """Drop the loops, streets whose source is their target."""
        df = self.data
        self.data = df.loc[df[self.source] != df[self.target]]

    def drop_deadend_loops(self) -> None:
        """Drop parallel streets (same or reversed ends) with an end of degree 2."""

        df = self._ordered_topology("_min", "_max")
        dup_mask = df[["_min", "_max"]].duplicated(keep=False)

        # degree for each node, as undirected graph
        deg = pd.concat([df["_min"], df["_max"]], ignore_index=True)
        deg = deg.value_counts(sort=False)
        deg_mask = df["_min"].map(deg).eq(2) | df["_max"].map(deg).eq(2)

        self.data = self.data.loc[~(dup_mask & deg_mask)]

    def components(self) -> pd.Series:
        """Connected component of each street.

        Returns
        -------
        pandas.Series
            Component id, with the index of the data.
        """
        return pg.components(
            self.data, self.source, self.target, graph=self.undirected_graph()
        )

    def filter_components(self, threshold: int = 0) -> None:
        """Keep the large connected components.

        Parameters
        ----------
        threshold : int, default 0
            Minimum number of nodes of a component, 0 to keep the largest one
            only.
        """
        self.data = pg.filter_components(
            self.data,
            self.source,
            self.target,
            min_size=threshold or None,
        )

    # ----------------------------------------------------------------------------------
    # continuity

    def strokes(
        self,
        angle_threshold: float = 160.0,
        mask: pd.Series | None = None,
        roundabouts: bool = True,
        roundabout_threshold: float = 140.0,
    ) -> pd.Series:
        """Stroke of each street, as in COINS (Tripathy et al., 2021).

        Streets that continue each other at the nodes share the same stroke id;
        they are not merged. Strokes are geographic: they use all the streets,
        whatever their modes.

        At each node, the angle between two streets is measured between their
        end segments, 180 for a straight continuation. Each street end chooses
        the other street of the node with the largest angle; two streets are
        linked if they choose each other and their angle is larger than
        ``angle_threshold``. On equal angles (the two one way arcs of a dual
        carriageway share their geometry), a street prefers the one that keeps
        the direction of cars: one way into the node, the other one out of it.

        Parameters
        ----------
        angle_threshold : float, default 160.0
            Angle in degrees under which two streets are never linked.
        mask : pandas.Series, optional
            Streets to use, such as an area, all if None.
        roundabouts : bool, default True
            Strokes go through roundabouts: the streets that meet a roundabout
            meet at one node, their angle measured from the centre of the
            roundabout; the arcs of a roundabout are a stroke of their own.
        roundabout_threshold : float, default 140.0
            Replaces angle_threshold at the roundabouts, where the streets are
            seldom in line with the centre. Not used without roundabouts.

        Returns
        -------
        pandas.Series
            Stroke ids, numbered from 0 in the order of the streets, with the
            index of the streets used.

        Raises
        ------
        ValueError
            If a line is empty or has a single distinct vertex.
        """
        return strokes(self, angle_threshold, mask, roundabouts, roundabout_threshold)

    # ----------------------------------------------------------------------------------
    # modal times

    def time_for_mode(
        self, mode: str, default_speed: float | None = None, reverse: bool = False
    ) -> pd.Series:
        """Travel time in seconds of each street for a mode.

        Car and transit times are the same in both directions.

        Parameters
        ----------
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        default_speed : float, optional
            Speed in km/h replacing the default speed of the walk, bike and
            transit times; ignored for cars, that use the car speed column.
        reverse : bool, default False
            Time against the geometry.

        Returns
        -------
        pandas.Series

        See Also
        --------
        car_time, transit_time, walk_time, bike_time
        """
        self.validate_mode(mode)

        # None keeps the default speed of each mode
        speed = {} if default_speed is None else {"default_speed": default_speed}

        if mode == "vl":
            return self.car_time()
        elif mode == "velo":
            return self.bike_time(**speed, reverse=reverse)
        elif mode == "vae":
            return self.bike_time(**speed, reverse=reverse, electric=True)
        elif mode == "tc":
            return self.transit_time(**speed)
        return self.walk_time(**speed, reverse=reverse)

    @staticmethod
    def travel_time(length, speed_kmh):
        """Travel time in seconds.

        Parameters
        ----------
        length : float or array-like
            Length in meters.
        speed_kmh : float or array-like
            Speed in km/h.

        Returns
        -------
        float or array-like
        """
        return length * 3.6 / speed_kmh

    def car_time(self) -> pd.Series:
        """Travel time of a car in seconds, from the car speed and the length.

        Returns
        -------
        pandas.Series
        """
        if self.length is None:
            self.cache_lengths()
        return self.travel_time(self.data[self.length], self.data[self.vitesse_vl])

    def transit_time(self, default_speed: float = 20) -> pd.Series:
        """Travel time of a bus in seconds, from the car speed.

        Parameters
        ----------
        default_speed : float, default 20
            Speed in km/h of the streets without car speed.

        Returns
        -------
        pandas.Series
        """
        if self.length is None:
            self.cache_lengths()
        speed = self.data[self.vitesse_vl].fillna(default_speed)
        return self.travel_time(self.data[self.length], speed)

    def walk_time(
        self,
        default_speed: float = 5,
        urban_penalty: float = 2.0,
        reverse: bool = False,
        zone_size: int | None = 10,
    ) -> pd.Series:
        """Travel time of a pedestrian in seconds.

        The speed is ``default_speed`` on the flat, changed by the slope as in
        the hiking function of Tobler, 6 * exp(-3.5 * abs(slope + 0.05)) km/h,
        relative to its flat speed; slopes are clipped to 25 %. Urban streets
        get a crossing penalty, except in pedestrian zones.

        Parameters
        ----------
        default_speed : float, default 5
            Speed in km/h on the flat.
        urban_penalty : float, default 2.0
            Crossing penalty in seconds, see crossing_penalty.
        reverse : bool, default False
            Time against the geometry.
        zone_size : int or None, default 10
            Minimum number of streets of a pedestrian zone without crossing
            penalty, None for no zone.

        Returns
        -------
        pandas.Series
        """
        return walk_time(self, default_speed, urban_penalty, reverse, zone_size)

    def bike_time(
        self,
        default_speed: float = 15,
        bike_lane_bonus: float = 0.1,
        urban_penalty: float = 2.0,
        reverse: bool = False,
        electric: bool = False,
        zone_size: int | None = 10,
        pedestrian_speed: float | None = 5,
    ) -> pd.Series:
        """Travel time of a bike in seconds.

        The speed is ``default_speed`` on the flat and straight streets, changed
        by the slope and the curvature as in the speed models of Flügel et al.
        (TØI, Oslo), for the bicycle or the electric bike: slopes are clipped to
        10 %, the curvature index (length / air distance - 1) to 1.5. In
        pedestrian zones, bikes ride at walking pace. Urban streets get a
        crossing penalty, except in pedestrian or bike zones, and the time is
        reduced on the streets with a bike lane in the direction of travel.

        Parameters
        ----------
        default_speed : float, default 15
            Speed in km/h on the flat and straight streets.
        bike_lane_bonus : float, default 0.1
            Ratio of time saved on a bike lane, see bike_lanes.
        urban_penalty : float, default 2.0
            Crossing penalty in seconds, see crossing_penalty.
        reverse : bool, default False
            Time against the geometry.
        electric : bool, default False
            Speed model of the electric bike.
        zone_size : int or None, default 10
            Minimum number of streets of a pedestrian or bike zone without
            crossing penalty, None for no zone.
        pedestrian_speed : float or None, default 5
            Maximum speed in km/h in the pedestrian zones (see
            pedestrian_zones), None for no limit.

        Returns
        -------
        pandas.Series
        """
        return bike_time(
            self,
            default_speed,
            bike_lane_bonus,
            urban_penalty,
            reverse,
            electric,
            zone_size,
            pedestrian_speed,
        )

    def bike_lanes(self, reverse: bool = False) -> pd.Series:
        """True for the streets with a bike lane usable in a direction.

        Bike lanes are a struct column ``{type, sens}`` for each side (sens:
        forward along the geometry, backward against it, NA both ways). Files
        written before urbanstreets 0.4.0 have no direction: any lane is usable
        both ways.

        Parameters
        ----------
        reverse : bool, default False
            Lanes usable against the geometry, else along it.

        Returns
        -------
        pandas.Series
            Booleans.
        """
        return bike_lanes(self, reverse)

    def pedestrian_zones(self, min_size: int = 1) -> pd.Series:
        """Pedestrian zone of each street.

        A pedestrian street is urban, open to walk and bikes without
        restriction, closed to cars or with a restricted car access (NA), and
        has no bike lane: bikes ride there at walking pace, see bike_time.
        Zones are the connected components of the pedestrian streets. The zones
        of the crossing penalty are another definition, see crossing_penalty.

        Parameters
        ----------
        min_size : int, default 1
            Minimum number of streets of a zone.

        Returns
        -------
        pandas.Series
            Zone numbered from 0 by decreasing number of streets, NA outside a
            zone.
        """
        return pedestrian_zones(self, min_size)

    def curvature(self, clip: float = OSLO_MAX_CURVATURE) -> pd.Series:
        """Horizontal curvature index of each street.

        2D length / distance between its ends - 1: 0 for a straight street. See
        geometryhelpers.curvature.

        Parameters
        ----------
        clip : float, default 1.5
            Maximum value; loops get it.

        Returns
        -------
        pandas.Series
        """
        return gh.curvature(self.geometry, clip=clip)

    def crossing_penalty(
        self, penalty: float = 2.0, mode: str = "walk", zone_size: int | None = 10
    ) -> pd.Series:
        """Crossing penalty in seconds of each urban street.

        Half the penalty for each end at a crossing, a node of degree 3 or more
        on the whole network: a street between two crossings gets the penalty,
        a dead end half of it. Crossings inside a zone free of cars get no
        penalty: a node of a connected component of urban streets dedicated to
        pedestrians (closed to cars, open to walk), or to bikes for the
        ``"velo"`` and ``"vae"`` modes too, where every street is closed to cars.

        Parameters
        ----------
        penalty : float, default 2.0
            Penalty in seconds of a street between two crossings.
        mode : str, default "walk"
            The mode, ``"velo"`` and ``"vae"`` add the bike zones.
        zone_size : int or None, default 10
            Minimum number of streets of a zone, None for no zone.

        Returns
        -------
        pandas.Series
            Penalty in seconds, 0 for the streets that are not urban.
        """
        return crossing_penalty(self, penalty, mode, zone_size)

    def slope_factor(self, ratio, clip: float, reverse: bool = False) -> pd.Series:
        """Ratio of the travel time with the slope to the time on the flat.

        The slope of each segment is its height difference over its 2D length;
        streets without Z coordinates are flat.

        Parameters
        ----------
        ratio : callable
            Speed relative to the flat speed, from a numpy array of slopes (0.05
            for 5 %).
        clip : float
            Slopes are clipped to +/- clip.
        reverse : bool, default False
            Slopes against the geometry.

        Returns
        -------
        pandas.Series
        """
        return slope_factor(self, ratio, clip, reverse)

    # ----------------------------------------------------------------------------------
    # geometry metrics

    def add_azimuth(self, column: str = "azimuth") -> None:
        """Add the average azimuth, in degrees from source to target, in [0, 360].

        Parameters
        ----------
        column : str, default "azimuth"
            The new column.
        """
        self.data[column] = gh.azimuth_average(self.geometry)

    def add_slope(
        self, column: tuple[str, str] = ("pente_positive", "pente_negative")
    ) -> None:
        """Add the cumulative positive and negative slopes, in % of the length.

        The geometry must have Z coordinates.

        Parameters
        ----------
        column : tuple of str, default ("pente_positive", "pente_negative")
            The two new columns.
        """
        _pos, _neg = gh.slope_average(self.geometry)
        self.data[column[0]] = _pos
        self.data[column[1]] = _neg

    def add_sinuosity(self, column: str = "sinuosity") -> None:
        """Add the sinuosity, the straight length in % of the length.

        Parameters
        ----------
        column : str, default "sinuosity"
            The new column.
        """
        self.data[column] = gh.sinuosity(self.geometry)

    # ----------------------------------------------------------------------------------
    # right-of-way

    def service_roads(self) -> pd.Series:
        """Flag the ways that only serve what is inside: parkings, private
        accesses, inner ways.

        Among the urban streets open to cars, the candidates have no name nor
        address and an importance of 5 or 6. A cluster of candidates joining the
        other streets at less than two nodes is a service road; the others link
        streets. Compute it on data larger than the studied area: at the edge of
        the data, a cluster may miss the streets it joins.

        Returns
        -------
        pandas.Series
            Boolean, False for all streets without nom_voie or importance.
        """
        return service_roads(self)

    def facade_rays(
        self,
        obstacles: gpd.GeoDataFrame,
        step: float = 5.0,
        length: float = 30.0,
        places: gpd.GeoDataFrame | None = None,
        margin: float = 5.0,
        service_roads: bool = False,
    ) -> pd.DataFrame:
        """Distance from the street axis to the first obstacle, on both sides,
        every step along the urban streets.

        These are the streets open to cars, even restricted, the roads closed to
        cars with a name, and the others of 40 m or less that join two streets
        open to cars. Tunnels and bridges are left out, the buildings around them
        do not bound them.

        Parameters
        ----------
        obstacles : geopandas.GeoDataFrame
            Obstacles in the CRS of the streets, see BDTopoParser.obstacles.
        step : float, default 5
            Distance between two rays along a street, in metres.
        length : float, default 30
            Length of the rays on each side, in metres.
        places : geopandas.GeoDataFrame, optional
            Squares in the CRS of the streets, see BDTopoParser.public_spaces.
        margin : float, default 5
            Distance to a square under which the axis is in it, in metres.
        service_roads : bool, default False
            Measure the service roads too, see Streets.service_roads.

        Returns
        -------
        pandas.DataFrame
            One row per ray: ``arc`` (index label of the street), ``position``
            (along the geometry, in metres), ``side`` (1 left, -1 right),
            ``distance`` (NaN when nothing is touched), ``obstacle`` (index label
            in obstacles) and ``covered`` (the axis is inside a polygon, ignored
            for this ray). ``place`` flags the rays of a square, where the distance
            is the one of the square and not of a street: ``"nom"`` if the street
            is named as a square (``nom_voie``), else ``"polygone"`` if the axis
            is in one of the places, else NA.
        """
        return facade_rays(self, obstacles, step, length, places, margin, service_roads)

    def _level(self) -> pd.Series:
        """Position relative to the ground, 0 when unknown"""
        if "position_par_rapport_au_sol" not in self.data:
            return pd.Series(0, index=self.data.index)
        level = self.data["position_par_rapport_au_sol"]
        return level.fillna(0).astype("int64")

    def add_facades(
        self,
        obstacles: gpd.GeoDataFrame,
        places: gpd.GeoDataFrame | None = None,
        step: float = 5.0,
        length: float = 30.0,
        window: int = 5,
        resolution: float = 1.0,
        margin: float = 5.0,
        setback_margin: float = 5.0,
        service_roads: bool = False,
    ) -> None:
        """Add the distance from the axis to the facades on both sides, and the
        square flag.

        The distances of facade_rays are smoothed along each street by a running
        median, which does not cross the limits of a square, then rounded.
        Three columns are added: ``facade_gauche`` and ``facade_droite`` (left
        and right of the geometry, in metres, NA when nothing is touched) and
        ``place`` (see facade_rays). Each one holds the value of the longest
        part of the street; where it changes along the street, the details are
        in the ``lineaire`` column.

        Near a junction, rays go down the crossing street: at each end of a
        street on a node of at least three streets, they are ignored over the
        half carriageway of the widest other street plus setback_margin, at most
        40 % of the street. The next values extend to the end, and a street left
        without any ray gets one in its middle. These setbacks,
        in metres, are the ``recul_debut`` and ``recul_fin`` columns.

        The quality of the measure is given by ``part_ouverte_gauche`` and
        ``part_ouverte_droite`` (share of the rays of the side touching
        nothing), ``part_couverte`` (share of the rays starting under a building
        or on water) and, for each side, the most frequent obstacle
        (``obstacle_gauche``, ``obstacle_droite``: the origin of a building, else
        the layer) with its ``precision_gauche`` and ``precision_droite``, in
        metres.

        The bridges only get their setbacks: they have no facade, but they have a
        right-of-way.

        Parameters
        ----------
        obstacles : geopandas.GeoDataFrame
            Obstacles in the CRS of the streets, see BDTopoParser.obstacles.
        places : geopandas.GeoDataFrame, optional
            Squares in the CRS of the streets, see BDTopoParser.public_spaces.
        step : float, default 5
            Distance between two rays along a street, in metres.
        length : float, default 30
            Length of the rays on each side, in metres.
        window : int, default 5
            Number of rays of the running median.
        resolution : float, default 1
            Rounding of the distances, in metres.
        margin : float, default 5
            Distance to a square under which the axis is in it, in metres.
        setback_margin : float, default 5
            Added to the half carriageway of the crossing street, in metres.
        service_roads : bool, default False
            Measure the service roads too, see Streets.service_roads. Left out,
            they have no facade, no right-of-way and make no junction.
        """
        add_facades(
            self,
            obstacles,
            places,
            step,
            length,
            window,
            resolution,
            margin,
            setback_margin,
            service_roads,
        )

    def add_islands(self, obstacles: gpd.GeoDataFrame) -> None:
        """Add the islands on the left and on the right of the streets.

        An island is an area enclosed by streets on the ground, open to cars or
        named, without any obstacle. Two columns are added, ``ilot_gauche`` and
        ``ilot_droit`` (left and right of the geometry), each {id, type, ecart},
        NA without island. id is the same on the streets around one island. type
        is:

        - ``"Place"``: a compact island of 500 to 5,000 m², at least half of its
          outline along named streets open to all; on all the streets around it.
        - ``"Contre-allée"``: the island between a street (importance 1 to 4) and
          a lane of importance 5 running beside it, less than 40 m apart; on the
          two sides only. ecart is the median gap between them, in metres. The
          lane has the name of the street, or no name: it is then beside the
          street for 60 m or more, and may be a lay-by or the lane of a car park.

        A third column, ``contre_allee``, marks the service lanes and their links
        to the main street, {role, principale, cote, ecart}, NA for the other
        streets. role is ``"Contre-allée"``, or ``"Raccord"`` for a street of
        40 m or less between the lane and the main street, without another name.
        principale is the cleabs of the main street, if known, cote its side where
        the lane is (``"gauche"`` or ``"droite"``) and ecart the gap between them.
        The main street itself is NA: it is found by its cleabs.

        The streets are not changed, the lanes stay in the routes. right_of_way
        draws the squares from the first two columns.

        Parameters
        ----------
        obstacles : geopandas.GeoDataFrame
            Obstacles in the CRS of the streets, see BDTopoParser.obstacles.
        """
        if obstacles.crs != self.data.crs:
            raise ValueError("obstacles and streets must have the same CRS")
        add_islands(self, obstacles.geometry.to_numpy())
        count = pd.concat(
            [self.data[name].struct.field("type") for name in ISLAND_COLUMNS]
        )
        logging.getLogger(__name__).info(
            "add_islands: sides of streets %s, service lanes and links %s",
            dict(count.value_counts()),
            dict(self.data[LANE_COLUMN].struct.field("role").value_counts()),
        )

    def _column(self, name: str) -> pd.Series:
        """A column as text, missing values when it is not there"""
        empty = pd.Series(pd.NA, index=self.data.index, dtype="string")
        return self.data.get(name, empty).astype("string")

    def right_of_way(
        self,
        places: gpd.GeoDataFrame | None = None,
        overlap: bool = True,
        obstacles: gpd.GeoDataFrame | None = None,
        gap: float = 10.0,
        opening: float = 50.0,
        junctions: JunctionOptions | None = None,
        ground: Ground | None = None,
        **widths,
    ) -> gpd.GeoDataFrame:
        """Polygons of the minimum and maximum right-of-way of the streets
        measured by add_facades.

        The minimum is the carriageway with the known bike and bus lanes beside
        it (up to 5 m beyond it, see rightofway.side_widths), without
        sidewalks. The maximum goes to the facades; on long open sides, in
        squares and on bridges it is the minimum.

        Without obstacles, the maximum is made of rectangles, from the distances
        of add_facades, and places are the squares drawn.

        With them, the maximum is cut in three kinds of polygons which do not
        overlap:

        - ``"maxi"``, the streets between the junctions, following the facades:
          they are found every metre and joined in their order along the street,
          a recess shorter than gap is closed, a lone facade shorter than gap is
          ignored, a part of less than 2 m of width is removed. Streets only
          following each other are measured as one, then cut back into their arcs.
        - ``"carrefour"``, the junctions, cut at the facades of the crossing
          streets. Close junctions are grouped, see JunctionOptions.
        - ``"place"``, the squares: roundabouts, streets named as a square and
          islands that are a square (see add_islands, called here when its columns
          are missing), up to the buildings around them, and the other squares
          drawn.

        Side by side streets share the space between their carriageways. A bridge
        may cover the polygons of the streets under it.

        These polygons do not enter the obstacles, except the ones over a street.
        Away from dense areas, the line of the facades includes private gardens
        and car parks.

        With ground, the images of the land cover bound the sides of the streets
        whose facades are missing, irregular or set back: the polygons are the
        ``"reelle"`` right-of-way, sidewalks included, instead of the
        ``"maxi"``. They also bound the roundabouts that are not squares, then
        ``"carrefour"``. The squares do not use them.

        After add_right_of_way, and without obstacles, the polygons are drawn from
        its columns: the streets (``"reelle"``), with steps at right angles, the
        junctions between them and the squares. They cover the buildings that enter
        the right-of-way, and the other arguments but junctions are not used. The
        minimum is not drawn.

        Parameters
        ----------
        places : geopandas.GeoDataFrame, optional
            Squares and parks drawn, see BDTopoParser.public_spaces. The squares
            stop at the parks.
        overlap : bool, default True
            False to share the areas of the junctions between the rectangles, the
            largest first, so that the areas can be summed by emprise.
        obstacles : geopandas.GeoDataFrame, optional
            The obstacles given to add_facades, to follow the facades.
        gap : float, default 10
            Length under which a recess is closed and a lone facade ignored, in
            metres. Only used with obstacles.
        opening : float, default 50
            Length under which a part without facade is closed, in metres: by a
            straight line between two facades of the street, or by the last
            facade kept to the end of the street, over half this length. 0 to
            keep the carriageway there. Only used with obstacles.
        junctions : JunctionOptions, optional
            Thresholds of the junctions. Only used with obstacles.
        ground : Ground, optional
            Images of the land cover, and thresholds. Needs obstacles.
        **widths
            lane_width, bike_widths and bus_width, see rightofway.side_widths.

        Returns
        -------
        geopandas.GeoDataFrame
            ``emprise`` (``"mini"``, ``"maxi"`` or ``"reelle"``, ``"carrefour"`` or
            ``"place"``)
            and the geometry. The streets also have ``arc`` (index label),
            ``cleabs``, ``nom_voie``, the quality columns of add_facades and,
            with obstacles, ``troncons`` (number of arcs measured together, or
            meeting in a junction). With ground, ``part_image_gauche`` and
            ``part_image_droite`` are the share of each side bounded by the
            images, ``part_defaut_gauche`` and ``part_defaut_droite`` the share
            bounded by nothing, left at the minimum.
        """
        if obstacles is None and ground is None and has_widths(self):
            return stored_right_of_way(self, junctions, **widths)
        return right_of_way(
            self, places, overlap, obstacles, gap, opening, junctions, ground, **widths
        )

    def add_right_of_way(
        self,
        obstacles: gpd.GeoDataFrame,
        places: gpd.GeoDataFrame | None = None,
        ground: Ground | None = None,
        gap: float = 10.0,
        opening: float = 50.0,
        junctions: JunctionOptions | None = None,
        **widths,
    ) -> None:
        """Add the widths of the right-of-way on both sides of the axis, and the
        squares, to the columns of the streets.

        The limits are those of right_of_way with the same arguments, as steps
        parallel to the street: they are joined by redents of 90 degrees, at least 1 m
        deep, and a step is at least 3 m long. Of two widths as good as each other,
        the closest to the axis is kept. The columns are:

        - ``emprise_gauche`` and ``emprise_droite``: distance from the axis to the
          limit on the left and on the right of the geometry, in decimetres, for the
          longest part of the street. The details along the street are in the
          ``lineaire`` column: they stop at the junctions. NA for a street inside a
          junction, without right-of-way, and on the other side of a dual
          carriageway. In a square, it is the minimum of right_of_way. A roundabout
          bounded by ground has the width of its outer side.
        - ``place_id``: on the streets with most of their length in a square, the
          smallest ``cleabs`` of the streets of the square open to cars.
        - ``emprise_place``: polygon of the square, on the street which gives its id
          only. A square without a street is on the closest street, which has no
          ``place_id``.

        right_of_way then draws the polygons again without the obstacles, as after
        reading a file, and refine_right_of_way improves the widths with images. The
        columns of add_facades are used when they are there. If not, the facades
        are measured, but not kept.

        Parameters
        ----------
        obstacles, places : geopandas.GeoDataFrame
            Obstacles and squares in the CRS of the streets, see
            BDTopoParser.obstacles and BDTopoParser.public_spaces.
        ground : Ground, optional
            Images of the land cover, and thresholds. Given here, they are a little
            more accurate than with refine_right_of_way.
        gap, opening, junctions, **widths
            See right_of_way.

        Examples
        --------
        >>> streets.add_right_of_way(obstacles, places)  # doctest: +SKIP
        >>> streets.to_parquet("streets.parquet")  # doctest: +SKIP
        >>> polygons = streets.right_of_way()  # doctest: +SKIP
        """
        add_right_of_way(
            *(self, obstacles, places, ground, gap, opening, junctions), **widths
        )

    def refine_right_of_way(
        self,
        ground: Ground,
        junctions: JunctionOptions | None = None,
        *,
        previous: tuple["Streets", "Streets"] | None = None,
        changed: gpd.GeoSeries | gpd.GeoDataFrame | None = None,
        **widths,
    ) -> None:
        """Replace the widths of add_right_of_way by the end of the ground in images,
        where the facades are missing, irregular or set back, see Ground.

        The widths stay between the minimum of the street and their former values.
        The squares do not change. The same call with other images starts from the new
        widths, which can only be reduced: call add_right_of_way again before.

        Parameters
        ----------
        ground : Ground
            Images of the land cover, and thresholds. With several images, the first
            one that has data is read: the most accurate one comes first.
        junctions : JunctionOptions, optional
            The ones of add_right_of_way.
        previous : tuple of two Streets, optional
            The streets of the edition before, after add_right_of_way and after
            refine_right_of_way. The images are only read for the streets that changed:
            their axis, their facades, their width or the streets at their ends. The
            others keep their limits. The images, the thresholds of ground, the
            arguments and the version of urbanstreets must be the same.
        changed : geopandas.GeoSeries or geopandas.GeoDataFrame, optional
            With previous, where the images or the private land of ground changed: the
            streets closer than ``ground.reach`` are read too.
        **widths
            The ones of add_right_of_way.

        Examples
        --------
        >>> streets.add_right_of_way(obstacles, places)  # doctest: +SKIP
        >>> streets.to_parquet("facades.parquet")  # doctest: +SKIP
        >>> names = ["old/facades.parquet", "old/streets.parquet"]  # doctest: +SKIP
        >>> old = tuple(Streets.from_parquet(x) for x in names)  # doctest: +SKIP
        >>> streets.refine_right_of_way(ground, previous=old)  # doctest: +SKIP
        """
        refine_right_of_way(self, ground, junctions, previous, changed, **widths)

    def limit_lines(self) -> gpd.GeoDataFrame:
        """Limits of the right-of-way as lines, from the columns of
        add_right_of_way: what is shown to correct them, see apply_corrections.

        Returns
        -------
        geopandas.GeoDataFrame
            One line by side of a street and state: ``arc`` (label of the street),
            ``cote`` (gauche or droite), ``etat``, ``cleabs``, ``nom_voie`` and
            ``geometry``, in the direction of the street. They stop at the junctions.
        """
        return limit_lines(self)

    def apply_corrections(
        self,
        drawn: gpd.GeoDataFrame,
        obstacles: gpd.GeoDataFrame | None = None,
        snap: float = 1.0,
        accepted: Collection[str] = (),
    ) -> gpd.GeoDataFrame:
        """Replace the widths of add_right_of_way by limits drawn by hand.

        A line belongs to the closest street, on the side where it is: it does not
        have to follow one street only, nor to stop at the junctions. The distance
        from the axis is read every metre, then written as the steps of
        add_right_of_way. The columns ``etat_emprise_gauche`` and
        ``etat_emprise_droite`` tell where the widths come from: ``estimée``,
        ``corrigée`` or ``validée`` (details in ``lineaire``). The squares and the
        junctions do not change.

        The lines are the reference, not the widths: keep the result in a file, and
        give it again to the network of the next edition of the BD TOPO. The lines
        that do not fit it any more are not applied, and tell why.

        Parameters
        ----------
        drawn : geopandas.GeoDataFrame
            Lines in the CRS of the streets. ``etat`` is optional: corrigée (default),
            or validée for an estimate that is right. The other columns are kept.
        obstacles : geopandas.GeoDataFrame, optional
            Obstacles of the same edition as the streets, see BDTopoParser.obstacles.
        snap : float, default 1
            Largest distance between a line and a building that bounds it, in
            metres: the line goes to the building.
        accepted : collection of str, optional
            Problems that do not stop a line from being applied, among
            ``obstacle traversé`` (more than a tenth of the line goes behind a
            building), ``chaussée rognée`` (inside the carriageway), ``axe traversé``
            and ``autre tronçon`` (no BD TOPO arc in common with ``cleabs``).

        Returns
        -------
        geopandas.GeoDataFrame
            All the lines, with ``statut`` (appliquée, à revoir, perdue when their
            street is gone, or hors secteur more than 200 m away from any street, when
            the network only covers a part of the lines), ``problemes`` (the ones
            above, ``sans rue``, or ``loin de l'estimation``, which only asks for a
            look), ``cleabs`` (the BD TOPO arcs along the line, separated by spaces),
            ``longueur_lue`` (metres
            of street read) and ``ecart_estimation`` (median distance to the width
            before, in metres, positive when the line is farther).

        Examples
        --------
        >>> lines = gpd.read_file("drawn.gpkg")  # doctest: +SKIP
        >>> lines = streets.apply_corrections(lines, obstacles)  # doctest: +SKIP
        >>> lines.to_parquet("corrections.parquet")  # doctest: +SKIP
        """
        return apply_corrections(self, drawn, obstacles, snap, accepted)

    def ground_area(
        self,
        obstacles: gpd.GeoDataFrame | None = None,
        places: gpd.GeoDataFrame | None = None,
        margin: float = 1.0,
        **options,
    ) -> gpd.GeoSeries:
        """Where right_of_way reads the images of its ground, to make the images
        only there.

        The sides with regular facades close to the street are left out, as well as
        what is behind the first facade.

        Parameters
        ----------
        obstacles, places : geopandas.GeoDataFrame
            As in right_of_way. Without obstacles, the area is the one of
            refine_right_of_way, after add_right_of_way.
        margin : float, default 1
            Distance added around, in metres: more than the size of the pixels.
        **options
            The other arguments of right_of_way and those of Ground, without the
            images and the classes: the same as for the right-of-way.

        Returns
        -------
        geopandas.GeoSeries
            Polygons, one by continuous part of a side, which may overlap. Empty when
            no image is needed.

        Examples
        --------
        >>> area = streets.ground_area(obstacles)  # doctest: +SKIP
        >>> photo.segment_to_folder(
        ...     model, "land_cover/", area, layout="bands"
        ... )  # doctest: +SKIP
        """
        if not margin >= 0:
            raise ValueError(f"margin cannot be negative, not {margin}")
        names = {x.name for x in fields(Ground)} - {"images", "classes"}
        rules = {x: options.pop(x) for x in names & set(options)}
        rays = Rays(**rules)
        if obstacles is None and has_widths(self):
            stored_ground_area(self, rays, **options)
        else:
            self.right_of_way(places, obstacles=obstacles, ground=rays, **options)
        area = gpd.GeoSeries(rays.polygons(), crs=self.data.crs)
        return area.buffer(margin)

    def facade_lines(
        self,
        obstacles: gpd.GeoDataFrame,
        emprise: gpd.GeoDataFrame,
        step: float = 1.0,
        length: float = 30.0,
        tolerance: float = 2.0,
    ) -> gpd.GeoDataFrame:
        """Lines of the building facades on both sides of the measured streets,
        outside the junctions and squares.

        Parameters
        ----------
        obstacles : geopandas.GeoDataFrame
            The obstacles given to add_facades; only the buildings are used.
        emprise : geopandas.GeoDataFrame
            Result of right_of_way with these obstacles.
        step : float, default 1
            Distance between two measures along a street, in metres.
        length : float, default 30
            Farthest facade from the axis, in metres.
        tolerance : float, default 2
            Longest opening kept inside a segment, in metres.

        Returns
        -------
        geopandas.GeoDataFrame
            One LineString by continuous part of facade: ``arc``, ``cote``
            (``"gauche"`` or ``"droite"``), ``debut`` and ``fin`` (positions along
            the street), ``longueur``, ``longueur_facade`` (without the
            openings), ``distance`` (mean from the axis), ``hauteur`` and
            ``rapport_hauteur`` (mean of height over distance). Lengths are in
            metres. Parts without facade have no line, as well as those of a
            single measure.
        """
        return facade_lines(self, obstacles, emprise, step, length, tolerance)

    def facade_metrics(
        self, lines: gpd.GeoDataFrame, emprise: gpd.GeoDataFrame
    ) -> pd.DataFrame:
        """Measures of the facades of the measured streets, by side.

        Parameters
        ----------
        lines : geopandas.GeoDataFrame
            Result of facade_lines.
        emprise : geopandas.GeoDataFrame
            The right-of-way given to facade_lines.

        Returns
        -------
        pandas.DataFrame
            One row by street and side: ``arc``, ``cote``, ``longueur`` (outside
            the junctions and squares), ``longueur_facade``, ``part_facade``,
            ``distance``, ``hauteur`` and ``rapport_hauteur`` (means weighted by
            the length of facade, NaN without any), ``nb_segments``,
            ``plus_long_segment`` and ``continuite`` (longest segment over
            longueur).
        """
        return facade_metrics(self, lines, emprise)

    # ----------------------------------------------------------------------------------
    # match another geodataframe

    def match(
        self,
        other: gpd.GeoDataFrame,
        mode: str,
        restricted: bool = False,
        interval: float = 5,
        distance: float = 30,
        angle: float = 30,
        match_geometry: bool = False,
    ) -> gpd.GeoDataFrame:
        """Match the lines of another GeoDataFrame to the streets of a mode.

        Parameters
        ----------
        other : geopandas.GeoDataFrame
            Lines to match, with attrs as returned by df_for_mode.
        mode : str
            One of ``"vl"``, ``"velo"``, ``"vae"``, ``"tc"``, ``"walk"``.
        restricted : bool, default False
            Keep the streets with a restricted access (NA) too.
        interval : float, default 5
            Interval of the points along the lines, in meters.
        distance : float, default 30
            Maximum distance of a match, in meters.
        angle : float, default 30
            Maximum angle of a match, in degrees.
        match_geometry : bool, default False
            Add the lines joining the matched points, to view them.

        Returns
        -------
        geopandas.GeoDataFrame
            Matched pairs, see geometryhelpers.match_linestrings.
        """
        df_mode = self.df_for_mode(mode, restricted=restricted)
        return gh.match_linestrings(
            df_mode,
            other,
            interval=interval,
            distance=distance,
            angle=angle,
            geometry=match_geometry,
        )
