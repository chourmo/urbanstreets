"""Street network written by BDTopoFilter, for routing and analysis by mode."""

import logging
from collections.abc import Callable
from pathlib import Path

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets.columns import COLUMNS
from urbanstreets.geometry import components
from urbanstreets.islands import (
    ISLAND_COLUMNS,
    ISLAND_TYPE,
    LANE_COLUMN,
    find_islands,
    service_lanes,
)
from urbanstreets.junctions import JunctionOptions
from urbanstreets.metrics import facade_lines, facade_metrics
from urbanstreets.rightofway import right_of_way
from urbanstreets.utils import (
    ESTATE_NAME,
    PLACE_NAME,
    ROW_GROUP_SIZE,
    SYMBOL,
    align_arrow,
    from_geoparquet_safe,
    linear_rules,
    longest_value,
    split_places,
    street_names,
    to_geoparquet_safe,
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


def _walk_ratio(slope: np.ndarray) -> np.ndarray:
    """Walking speed relative to the flat, Tobler's hiking function"""
    return np.exp(-3.5 * (np.abs(slope + 0.05) - 0.05))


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
# streets whose facade rays are cast at once
RAY_BLOCK = 10000


def _bike_ratio(slope: np.ndarray, electric: bool = False) -> np.ndarray:
    """Cycling speed relative to the flat, from the Oslo gradient classes linearly
    interpolated, 1 for a slope of 0"""
    coef = OSLO_BIKE[electric]
    flat = np.interp(0, OSLO_GRADIENTS, coef)
    return np.exp(np.interp(slope * 100, OSLO_GRADIENTS, coef) - flat)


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

    @staticmethod
    def _end_vectors(geometry: gpd.GeoSeries) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors of the first and last segments of each line, pointing away
        from its source and from its target, in 2D; repeated vertices are skipped"""
        xy = geometry.reset_index(drop=True).get_coordinates()
        coords, line = xy[["x", "y"]].to_numpy(), xy.index.to_numpy()

        # drop a vertex equal to the previous one of the same line
        same = (line[1:] == line[:-1]) & (coords[1:] == coords[:-1]).all(axis=1)
        keep = np.concatenate([[True], ~same])
        coords, line = coords[keep], line[keep]

        first = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
        last = np.r_[first[1:], len(line)] - 1
        if len(first) != len(geometry) or (first == last).any():
            raise ValueError("a line is empty or has a single distinct vertex")

        def unit(v):
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        return (
            unit(coords[first + 1] - coords[first]),
            unit(coords[last - 1] - coords[last]),
        )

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
        df = self.data if mask is None else self.data.loc[mask]
        n = len(df)
        from_vec, to_vec = self._end_vectors(df.geometry)
        # car traffic at each end: 1 out of the node, -1 into it, 0 both ways
        dv = df[self.dir_vl].astype("boolean")
        along = np.where(dv.isna(), 0, np.where(dv.fillna(False), 1, -1))

        nodes_from = df[self.source].to_numpy(dtype="int64").copy()
        nodes_to = df[self.target].to_numpy(dtype="int64").copy()
        ring = np.zeros(n, dtype=bool)
        ring_of = np.full(n, -1)
        if roundabouts and "nature_detaillee" in df:
            ring = (
                df["nature_detaillee"]
                .eq("Rond-point")
                .fillna(False)
                .to_numpy(dtype=bool)
            )
        if ring.any():
            ring_of = self._through_rings(
                df, ring, nodes_from, nodes_to, from_vec, to_vec
            )

        # one row per arc end: arc position, node and unit vector leaving the node
        ends = pd.DataFrame(
            {
                "arc": np.tile(np.arange(n), 2),
                "node": np.concatenate([nodes_from, nodes_to]),
                "x": np.concatenate([from_vec[:, 0], to_vec[:, 0]]),
                "y": np.concatenate([from_vec[:, 1], to_vec[:, 1]]),
                "flow": np.concatenate([along, -along]),
            }
        )
        ends["end"] = np.arange(len(ends))
        ends = ends.loc[~ring[ends["arc"].to_numpy()]]

        # pairs of ends of two different arcs at the same node
        pairs = ends.merge(ends, on="node", suffixes=("", "_other"))
        pairs = pairs.loc[pairs["arc"] != pairs["arc_other"]]
        cos = pairs["x"] * pairs["x_other"] + pairs["y"] * pairs["y_other"]
        pairs["angle"] = np.degrees(np.arccos(cos.clip(-1, 1)))
        # ranked by the cosine, rounded: the same geometry cut at other points
        # gives the same direction up to the precision of the coordinates
        pairs["rank"] = cos.round(9)
        # -1 when cars go in by one arc and out by the other, 1 against them
        pairs["against"] = pairs["flow"] * pairs["flow_other"]

        # best pair of each end: largest angle, then along the cars, then the
        # smallest other end
        best = pairs.sort_values(
            ["end", "rank", "against", "end_other"],
            ascending=[True, True, True, True],
        ).drop_duplicates("end")

        # links: mutual best pairs above the threshold, each pair once
        best_of = pd.Series(best["end_other"].to_numpy(), index=best["end"].to_numpy())
        mutual = best_of.reindex(best["end_other"]).to_numpy() == best["end"].to_numpy()
        # the nodes made by _through_rings are negative
        at_ring = ring.any() & (best["node"] < 0)
        threshold = np.where(at_ring, roundabout_threshold, angle_threshold)
        links = best.loc[
            mutual
            & (best["angle"] > threshold).to_numpy()
            & (best["end"] < best["end_other"]).to_numpy()
        ]

        # strokes: components of the graph of the links, with every arc as a node
        arcs = np.arange(n)
        link_a, link_b = links["arc"].to_numpy(), links["arc_other"].to_numpy()
        if ring.any():
            # the arcs of a roundabout make one stroke
            ring_arcs = np.flatnonzero(ring)
            first = pd.Series(ring_arcs).groupby(ring_of[ring_arcs]).transform("first")
            link_a = np.concatenate([link_a, ring_arcs])
            link_b = np.concatenate([link_b, first.to_numpy()])
        graph = pg.PandasGraph(
            np.concatenate([arcs, link_a]),
            np.concatenate([arcs, link_b]),
        )
        components = graph.components().reindex(arcs).to_numpy()
        return pd.Series(pd.factorize(components)[0], index=df.index, name="stroke")

    def _through_rings(
        self,
        df: gpd.GeoDataFrame,
        ring: np.ndarray,
        nodes_from: np.ndarray,
        nodes_to: np.ndarray,
        from_vec: np.ndarray,
        to_vec: np.ndarray,
    ) -> np.ndarray:
        """Make one node of each roundabout for the strokes: the ends of the
        other arcs on its nodes get this node and the direction from the centre
        of the roundabout to a point of the arc (nodes and vectors changed in
        place). Returns the roundabout of each arc of the rings, -1 else."""
        ra = np.flatnonzero(ring)
        comp = pg.PandasGraph(
            pd.Series(nodes_from[ra]), pd.Series(nodes_to[ra]), directed=False
        ).components()
        ring_of = np.full(len(df), -1)
        ring_of[ra] = comp.reindex(nodes_from[ra]).to_numpy()
        geo = np.asarray(df.geometry.array)
        ends = shapely.get_coordinates(
            np.concatenate(
                [shapely.get_point(geo[ra], 0), shapely.get_point(geo[ra], -1)]
            )
        )
        centre = (
            pd.DataFrame(ends)
            .groupby(np.concatenate([ring_of[ra], ring_of[ra]]))
            .mean()
        )
        length = shapely.length(geo)
        for nodes, vec, at_start in (
            (nodes_from, from_vec, True),
            (nodes_to, to_vec, False),
        ):
            hit = np.flatnonzero(~ring & np.isin(nodes, comp.index))
            if not len(hit):
                continue
            k = comp.reindex(nodes[hit]).to_numpy()
            dist = np.minimum(length[hit], 30.0)
            if not at_start:
                dist = length[hit] - dist
            point = shapely.get_coordinates(
                shapely.line_interpolate_point(geo[hit], dist)
            )
            v = point - centre.loc[k].to_numpy()
            norm = np.linalg.norm(v, axis=1, keepdims=True)
            vec[hit] = np.where(norm > 0, v / np.maximum(norm, 1e-12), vec[hit])
            # one node per roundabout, apart from the node ids of the network
            nodes[hit] = -1 - k
        return ring_of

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
        if self.length is None:
            self.cache_lengths()
        factor = self.slope_factor(_walk_ratio, clip=0.25, reverse=reverse)
        time = self.travel_time(self.data[self.length], default_speed) * factor
        return time + self.crossing_penalty(urban_penalty, "walk", zone_size)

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
        if self.length is None:
            self.cache_lengths()
        factor = self.slope_factor(
            lambda slope: _bike_ratio(slope, electric), clip=0.10, reverse=reverse
        )
        factor = factor * np.exp(-OSLO_CURVATURE[electric] * self.curvature())
        time = self.travel_time(self.data[self.length], default_speed) * factor

        # walking pace in pedestrian zones
        if pedestrian_speed is not None:
            slow = self.pedestrian_zones().notna().to_numpy()
            values = time.to_numpy(dtype=float, na_value=np.nan)
            length = self.data[self.length].to_numpy(dtype=float, na_value=np.nan)
            walking = self.travel_time(length, pedestrian_speed)
            values = np.where(slow, np.fmax(values, walking), values)
            time = pd.Series(values, index=time.index, name=time.name)

        mode = "vae" if electric else "velo"
        time = time + self.crossing_penalty(urban_penalty, mode, zone_size)

        # bonus for the bike lanes usable in the direction of travel
        time.loc[self.bike_lanes(reverse).to_numpy()] *= 1 - bike_lane_bonus

        return time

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
        res = pd.Series(False, index=self.data.index)
        way = self.backward if reverse else self.forward
        for col in [
            self.cyclable,
            f"{self.cyclable}_gauche",
            f"{self.cyclable}_droit",
        ]:
            if col not in self.data.columns:
                continue
            lane = self.data[col]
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
        urban = self.data[self.urbain].eq(True).fillna(False).astype(bool)
        car = self.data[self.acces_vl]
        no_car = (car.eq(False).fillna(False) | car.isna()).astype(bool)
        lanes = self.bike_lanes() | self.bike_lanes(reverse=True)
        mask = (
            urban
            & no_car
            & self.is_public_acces("walk")
            & self.is_public_acces("velo")
            & ~lanes
        )

        res = pd.Series(pd.NA, index=self.data.index, dtype="Int64", name="zone")
        df = self.data.loc[mask.to_numpy()]
        if df.empty:
            return res
        comp = pg.components(df, self.source, self.target)
        counts = comp.value_counts()
        counts = counts[counts >= min_size]
        number = pd.Series(np.arange(len(counts)), index=counts.index)
        comp = comp[comp.isin(counts.index)]
        res.loc[comp.index] = comp.map(number).to_numpy()
        return res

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
        src, tgt = self.data[self.source], self.data[self.target]
        degree = pd.concat([src, tgt]).value_counts()
        crossing = degree >= 3

        if zone_size is not None:
            urban = self.data[self.urbain].eq(True).fillna(False).astype(bool)
            car_closed = self.data[self.acces_vl].eq(False).fillna(False)
            zone = self._zone_nodes(
                car_closed & self.is_full_acces("walk") & urban, zone_size
            )
            if mode in ("velo", "vae"):
                bike = self._zone_nodes(
                    car_closed & self.is_full_acces("velo") & urban, zone_size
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
        urban = self.data[self.urbain].eq(True).fillna(False).astype(bool)
        return (ends * penalty / 2).where(urban, 0.0).astype(float)

    def _zone_nodes(self, mask: pd.Series, size: int) -> pd.Series:
        """Boolean Series indexed by node, True for the nodes of the connected
        components of the masked streets with at least size streets"""
        df = self.data.loc[mask.to_numpy()]
        if df.empty:
            return pd.Series(dtype=bool)
        comp = pg.components(df, self.source, self.target)
        big = comp.map(comp.value_counts()).ge(size).to_numpy()
        nodes = pd.concat([df[self.source], df[self.target]])
        return pd.Series(np.tile(big, 2), index=nodes.to_numpy()).groupby(level=0).any()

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
        geometry = self.geometry.reset_index(drop=True)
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
        return pd.Series(factor, index=self.data.index)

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
        res = pd.Series(False, index=self.data.index)
        if "nom_voie" not in self.data or "importance" not in self.data:
            return res
        keep = self.data[self.urbain].eq(True).fillna(False).astype(bool)
        keep &= self.is_full_acces("vl")
        data = self.data[keep]
        if not len(data):
            return res
        candidate = data["importance"].astype("string").isin(["5", "6"])
        for name in ("nom_voie", "adresse_gauche", "adresse_droite"):
            if name in data:
                candidate &= data[name].isna()
        candidate = candidate.fillna(False).to_numpy(bool)
        codes = pd.factorize(
            np.r_[data[self.source].to_numpy(), data[self.target].to_numpy()]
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

    def _links(self, keep: pd.Series, longest: float = 40.0) -> pd.Series:
        """Short roads closed to cars (tramway or pedestrian sections) joining two
        streets of keep: they are part of their junctions"""
        if "nature" not in self.data:
            return pd.Series(False, index=self.data.index)
        nodes = np.r_[
            self.data[self.source][keep].to_numpy(),
            self.data[self.target][keep].to_numpy(),
        ]
        res = ~keep & self.data["nature"].astype("string").str.startswith("Route")
        res &= self.data[self.urbain].eq(True).fillna(False).astype(bool)
        res &= self.data[self.source].isin(nodes) & self.data[self.target].isin(nodes)
        res &= self.geometry.length <= longest
        return res.fillna(False).astype(bool)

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
        cast = self._ray_caster(obstacles, places, margin, length)
        rows = np.flatnonzero(self._facade_streets(service_roads))
        blocks = [
            cast(rows[first : first + RAY_BLOCK], step)
            for first in range(0, max(len(rows), 1), RAY_BLOCK)
        ]
        return pd.concat(blocks, ignore_index=True)

    def _level(self) -> pd.Series:
        """Position relative to the ground, 0 when unknown"""
        if "position_par_rapport_au_sol" not in self.data:
            return pd.Series(0, index=self.data.index)
        level = self.data["position_par_rapport_au_sol"]
        return level.fillna(0).astype("int64")

    def _built_streets(self, service_roads: bool) -> pd.Series:
        """Flag of the urban streets with a right-of-way, at any level: open to
        cars, or closed to them with a name"""
        urban = self.data[self.urbain].eq(True).fillna(False).astype(bool)
        cars = self.is_full_acces("vl")
        keep = urban & cars
        if not service_roads:
            keep &= ~self.service_roads()
        if "nature" in self.data and "nom_voie" in self.data:
            road = self.data["nature"].astype("string").str.startswith("Route")
            road = road.fillna(False).astype(bool)
            keep |= urban & ~cars & road & self.data["nom_voie"].notna()
        return keep

    def _facade_streets(self, service_roads: bool) -> np.ndarray:
        """Flag of the streets measured by facade_rays"""
        ground = self._level().eq(0)
        keep = self._built_streets(service_roads) & ground
        keep |= self._links(keep & self.is_full_acces("vl")) & ground
        return keep.to_numpy(bool)

    def _ray_caster(
        self,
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
            if places.crs != self.data.crs:
                raise ValueError("places and streets must have the same CRS")
            drawn = places.geometry.to_numpy()
            drawn = drawn[shapely.area(drawn) >= SYMBOL]
            areas = shapely.STRtree(shapely.buffer(drawn, margin))
        named = street_names(
            self.data, self.is_public_acces("vl").to_numpy(bool)
        ).str.match(PLACE_NAME, case=False)
        named = named.fillna(False).to_numpy(bool)
        geometry = self.geometry
        shapes = obstacles.geometry
        tree = shapely.STRtree(shapes.to_numpy())

        def cast(rows: np.ndarray, step: float, start=0.0) -> pd.DataFrame:
            part = geometry.iloc[rows]
            # only the obstacles that a ray of these streets may reach
            x0, y0, x1, y1 = shapely.bounds(part.to_numpy()).T
            reach = shapely.box(x0 - length, y0 - length, x1 + length, y1 + length)
            near = np.unique(tree.query(reach)[1])
            rays = gh.perpendicular_rays(part, step, length, start)
            hits = gh.ray_distances(rays.geometry, shapes.iloc[near])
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
        cast = self._ray_caster(obstacles, places, margin, length)
        rows = np.flatnonzero(self._facade_streets(service_roads))
        size = self.geometry.length
        excluded = None if service_roads else self.service_roads()
        setbacks = self._junction_setbacks(size, setback_margin, excluded)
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

        measured = np.zeros(len(self.data), dtype=bool)
        qualities, values, rules = [], [], []
        # by blocks of streets, close to each other in a sorted file, to bound the
        # memory on large networks; only the setbacks need the whole network
        for first in range(0, max(len(rows), 1), RAY_BLOCK):
            block = rows[first : first + RAY_BLOCK]
            arcs = self.data.index[block]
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
            part, part_rules = _facade_values(
                rays, size, step, length, window, resolution
            )
            values.append(part)
            rules.append(part_rules)

        bridges = self._built_streets(service_roads) & self._level().gt(0)
        measured |= bridges.to_numpy(bool)

        def column(series, dtype):
            series = series.reindex(self.data.index)
            array = pa.array(series.to_numpy(), type=dtype, from_pandas=True)
            return pd.arrays.ArrowExtensionArray(array)

        for name in setbacks:
            self.data[name] = column(setbacks[name].where(measured), pa.float32())
        quality = pd.concat(qualities)
        for name in quality:
            dtype = pa.string() if name.startswith("obstacle") else pa.float32()
            self.data[name] = column(quality[name], dtype)
        joined = pd.concat(values)
        for name in ("facade_gauche", "facade_droite"):
            self.data[name] = joined[name].reindex(self.data.index)
        place = joined["place"].reindex(self.data.index)
        self.data["place"] = place.mask(place.eq(""))
        names = rules[0].keys()
        self._set_linear({x: pd.concat([part[x] for part in rules]) for x in names})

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
        columns = self._island_columns(obstacles.geometry.to_numpy())
        for name, column in zip(ISLAND_COLUMNS, columns, strict=True):
            self.data[name] = column
        self.data[LANE_COLUMN] = service_lanes(
            self.geometry.to_numpy(),
            self.data[self.source].to_numpy("int64"),
            self.data[self.target].to_numpy("int64"),
            self._column("nom_voie"),
            self._importance(),
            self.is_full_acces("vl").to_numpy(bool),
            self.data.get("cleabs"),
            *(self.data[name] for name in ISLAND_COLUMNS),
        )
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

    def _importance(self) -> np.ndarray:
        """Importance of the streets, 1 the highest, 6 when unknown: a service lane
        is found only with it"""
        values = pd.to_numeric(self._column("importance"), errors="coerce")
        return values.fillna(6).to_numpy(float)

    def _island_columns(self, obstacles: np.ndarray) -> list:
        """The columns of add_islands, in the order of the rows"""
        names = self._column("nom_voie")
        streets = self.is_full_acces("vl").to_numpy(bool) | names.notna().to_numpy()
        rows = np.flatnonzero(streets)
        direction = self.data[self.dir_vl]
        oneway = direction.notna()
        if self.bidi is not None:
            oneway &= direction.ne(self.bidi).fillna(False)
        # the streets of a housing estate do not make a square
        estate = names.str.match(ESTATE_NAME, case=False).fillna(False)
        public = self.is_public_acces("vl").to_numpy(bool) & ~estate.to_numpy(bool)
        found = find_islands(
            self.geometry.to_numpy()[rows],
            names.iloc[rows],
            self._importance()[rows],
            oneway.to_numpy(bool)[rows],
            public[rows],
            self._level().eq(0).to_numpy(bool)[rows],
            obstacles,
        )
        # back to all the rows, NA for the other ways
        at = np.full(len(self.data), -1)
        at[rows] = np.arange(len(rows))
        indices = pa.array(at, mask=at < 0)
        return [
            pd.arrays.ArrowExtensionArray(pa.array(column, ISLAND_TYPE).take(indices))
            for column in found
        ]

    def right_of_way(
        self,
        places: gpd.GeoDataFrame | None = None,
        overlap: bool = True,
        obstacles: gpd.GeoDataFrame | None = None,
        gap: float = 10.0,
        opening: float = 50.0,
        junctions: JunctionOptions | None = None,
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
          ignored. Streets only following each other are measured as one, then
          cut back into their arcs.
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
        **widths
            lane_width, bike_widths and bus_width, see rightofway.side_widths.

        Returns
        -------
        geopandas.GeoDataFrame
            ``emprise`` (``"mini"``, ``"maxi"``, ``"carrefour"`` or ``"place"``)
            and the geometry. The streets also have ``arc`` (index label),
            ``cleabs``, ``nom_voie``, the quality columns of add_facades and,
            with obstacles, ``troncons`` (number of arcs measured together, or
            meeting in a junction).
        """
        return right_of_way(
            self, places, overlap, obstacles, gap, opening, junctions, **widths
        )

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

    def _junction_setbacks(
        self, size: pd.Series, margin: float, excluded: pd.Series | None = None
    ) -> pd.DataFrame:
        """Length without facade measure at each end of the streets, see
        add_facades"""
        width = self.data.get("largeur_de_chaussee")
        half = np.zeros(len(self.data))
        if width is not None:
            half = width.astype("float64").fillna(0).to_numpy() / 2
        n = len(self.data)
        node = np.r_[
            self.data[self.source].to_numpy(dtype="int64"),
            self.data[self.target].to_numpy(dtype="int64"),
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
            index=self.data.index,
        )

    def _set_linear(self, rules: dict[str, pd.Series]) -> None:
        """Set the fields of rules in the lineaire column, keeping the others"""
        arrays = {}
        if "lineaire" in self.data:
            old = pa.array(self.data["lineaire"])
            if isinstance(old, pa.ChunkedArray):
                old = old.combine_chunks()
            for field in old.type:
                arrays[field.name] = pc.struct_field(old, field.name)
        for name, values in rules.items():
            array = align_arrow(values, self.data.index)
            if isinstance(array, pa.ChunkedArray):
                array = array.combine_chunks()
            arrays[name] = array
        mask = np.logical_and.reduce(
            [x.is_null().to_numpy(zero_copy_only=False) for x in arrays.values()]
        )
        struct = pa.StructArray.from_arrays(
            list(arrays.values()), names=list(arrays), mask=pa.array(mask)
        )
        self.data["lineaire"] = pd.Series(
            pd.arrays.ArrowExtensionArray(struct), index=self.data.index
        )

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
