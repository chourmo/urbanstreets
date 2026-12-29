import copy
import logging
import time
from pathlib import Path

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import pyarrow.compute as pc

from urbanstreets import inspection
from urbanstreets.base import BDTopoData
from urbanstreets.bikepaths import BikePathOptions, transfer_bike_paths
from urbanstreets.columns import COLUMNS
from urbanstreets.dualcarriageways import (
    DUAL_COLUMN,
    DUAL_TYPE,
    DualCarriagewayOptions,
    empty_dual_column,
    merge_dual_carriageways,
)
from urbanstreets.parser import BDTopoParser
from urbanstreets.provenance import filter_provenance
from urbanstreets.roundabouts import RoundaboutOptions, merge_roundabout_branches
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import (
    ROW_GROUP_SIZE,
    align_arrow,
    any_true,
    changed,
    column_subset,
    from_geoparquet_safe,
    linear_rules,
    longest_rows,
    longest_value,
    map_dict,
    merge_aggregate,
    row_lists,
    subset_mergeid,
    to_arrow,
    to_geoparquet_safe,
)

# rural natures, as given by the BD TOPO
RURAL = ["Chemin", "Sentier", "Route empierrée"]

# raw car speeds of the BDTopo rules, in km/h, before the penalties of BDTopo (BDTopo
# content description 3.3, October 2023, "Vitesse moyenne VL"): BDTopo gives a speed
# of 0 to restricted streets, they get these speeds instead.
# Type autoroutier, by importance: (rural, urban); the speeds of the roads that are
# not Autoroute are used, the administrative class is not read
RAW_SPEED_MOTORWAY = {1: (105, 95), 2: (100, 90), 3: (95, 85), 4: (90, 67), 5: (90, 67)}
# other roads, by importance: (rural, urban)
RAW_SPEED_ROAD = {1: (80, 50), 2: (80, 50), 3: (75, 50), 4: (70, 45), 5: (55, 40)}


class BDTopoFilter(BDTopoData):
    """Filter the parsed roads into a street network, the second step.

    Small components and unusable arcs are dropped, access and direction are set
    for each mode, and continuous arcs with the same attributes are merged, with
    linear positions for the values that change along a merged arc.

    Parameters
    ----------
    path : BDTopoParser, str or pathlib.Path
        The parser, or the folder where BDTopoParser.to_parquet saved its cache:
        the cache is only needed to filter without reading the geopackage again.
        The parser is not modified.
    schema : BDTopoRouteSchema
        Names and values of the columns.
    components : int or None, default 0
        Minimum number of nodes of a connected component to keep, 0 to keep the
        largest one only, None for no filter.
    length : int or None, default 1000
        Unnamed rural dead ends (Chemin, Sentier, Route empierrée) shorter than
        this length, in meters, are dropped; None for no filter.
    merge_arcs : bool, default True
        Merge continuous arcs with the same attributes.
    bike_paths : bool or dict, default True
        Transfer the dedicated bike paths that run along a road to the road, as
        bike lanes, see transfer_bike_paths; a dict sets the thresholds, as
        the fields of BikePathOptions, such as ``{"max_ratio": 1.5}``.
    bus_ways : bool or dict, default True
        Transfer the roads reserved to buses (closed to cars) that run along a
        road to the road, as bus lanes, with the same rules as the bike paths;
        a dict sets the thresholds, as the fields of BikePathOptions.
    roundabouts : bool or dict, default True
        Merge the two one way branches between a road and a roundabout into a
        two way arc, see merge_roundabout_branches; a dict sets the thresholds,
        as the fields of RoundaboutOptions, such as ``{"max_length": 50}``.
    dual_carriageways : bool or dict, default True
        Move the two one way carriageways of dual carriageway roads to their
        middle line, as two one way arcs, see merge_dual_carriageways; a dict
        sets the thresholds, as the fields of DualCarriagewayOptions, such as
        ``{"max_distance": 30}``. With roundabouts, the branches left at the ends
        of the carriageways are merged by a second pass (step roundabouts_2).
    inspect : bool, default False
        Keep a table of each merging step in ``inspection``: its candidates,
        merged or refused with the reason, and the arcs it dropped and added,
        with their geometry, see urbanstreets.inspection. Does not change the
        network.

    Attributes
    ----------
    data : geopandas.GeoDataFrame
        The network, one row per arc, with the column names and direction
        values in its attrs.
    provenance : dict
        Source, and the parameters of the parser and of the filter.
    inspection : dict of geopandas.GeoDataFrame or None
        With inspect, the table of each merging step that ran, by step name;
        None without inspect.

    Raises
    ------
    TypeError
        If path is not a BDTopoParser, a str or a Path.
    FileNotFoundError
        If the folder has no parser cache.
    ValueError
        If the cache was written before urbanstreets 0.4.

    See Also
    --------
    BDTopoParser : the first step.
    Streets : uses the network.

    Notes
    -----
    The steps are described in :doc:`/steps`. Each step logs the arcs it drops
    and the values it changes to the ``urbanstreets.filter`` logger, at the INFO
    level, see report.
    """

    logger = logging.getLogger(__name__)

    def __init__(
        self,
        path: str | Path | BDTopoParser,
        schema: BDTopoRouteSchema,
        components: int | None = 0,
        length: int | None = 1000,
        merge_arcs: bool = True,
        bike_paths: bool | dict = True,
        bus_ways: bool | dict = True,
        roundabouts: bool | dict = True,
        dual_carriageways: bool | dict = True,
        inspect: bool = False,
    ):
        start = time.perf_counter()
        self.inspection = {} if inspect else None
        self.parser = None
        self.cache_path = None
        if isinstance(path, BDTopoParser):
            self.parser = path
        elif isinstance(path, str):
            self.cache_path = Path(path)
        elif isinstance(path, Path):
            self.cache_path = path
        else:
            raise TypeError("path must be a BDTopoParser, a str or a Path")

        # data of the parser, or of its cache
        self.schema = schema
        self.crs = None
        if self.parser is not None:
            self.data = self._data_from_parser()
        else:
            self.data = self._geoparquet_from_cache("parser_file")
            self._check_cache_columns()
        self.crs = self.data.crs
        self.logger.info(
            "BDTopoFilter: %d arcs from %s",
            len(self.data),
            "the parser" if self.parser is not None else self.cache_path.name,
        )

        # provenance: the source and parser of the cache, and this filter
        self.provenance = filter_provenance(
            self.data.attrs.get("provenance"),
            schema,
            {
                "components": components,
                "length": length,
                "merge_arcs": merge_arcs,
                "bike_paths": bike_paths,
                "bus_ways": bus_ways,
                "roundabouts": roundabouts,
                "dual_carriageways": dual_carriageways,
            },
        )

        # graph based filtering
        self.drop_unnamed_loops()
        self.filter_components(components)
        self.drop_unnamed_deadends(length)

        # Reorganize data
        self.fix_nature_velo()
        self.fix_nature_accesvl()
        self.split_nature_detaillee()
        self.normalize_velo()

        # Change semantics of matières dangereuses to True if forbidden else None to
        # match other restrictions
        col = "matieres_dangereuses_interdites"
        self.data.loc[~self.data[col], col] = pd.NA
        self.logger.info(
            "matieres_dangereuses_interdites: %d arcs", int(self.data[col].sum())
        )

        # Access columns
        self.set_vl_acces()
        self.fix_speed()
        self.fix_lanes()
        self.set_transit_acces()

        # restriction geometries for walk and bike access
        if self.parser is not None:
            restricted = self.parser.restricted_geoms()
            no_access = self.parser.no_access_geoms()
        else:
            restricted = self._geoparquet_from_cache("restricted_file")["geometry"]
            no_access = self._geoparquet_from_cache("no_acces_file")["geometry"]

        self.set_walk_acces(restricted, no_access)
        self.set_bike_acces()

        # Direction columns
        self.set_vl_direction()
        self.set_bus_direction()
        self.set_bike_direction()
        self.set_walk_direction()

        # Set direction to bidirectional (Na) if acces is False
        self.unique_dir_for_no_acces()

        # Rename columns, values and finalize data
        # Rename values
        self.rename_values()
        self.data = self.data.rename(columns=self.schema.rename)
        self.data = self.data.drop(columns=self.schema.drop_columns)

        # lane columns of each side: offsets of the bike lanes, bus lanes
        self.add_lane_columns()
        self.add_bus_lanes_on_roads()

        # dedicated bike paths along a road become bike lanes of the road
        if bike_paths:
            options = bike_paths if isinstance(bike_paths, dict) else {}
            self.transfer_bike_paths(BikePathOptions(**options))

        # roads reserved to buses along a road become bus lanes of the road
        if bus_ways:
            options = bus_ways if isinstance(bus_ways, dict) else {}
            self.transfer_bus_ways(BikePathOptions(**options))

        # the two one way branches between a road and a roundabout become one arc
        if roundabouts:
            options = roundabouts if isinstance(roundabouts, dict) else {}
            self.merge_roundabout_branches(RoundaboutOptions(**options))

        # the two carriageways of a dual carriageway road move to their middle line
        if dual_carriageways:
            options = dual_carriageways if isinstance(dual_carriageways, dict) else {}
            self.merge_dual_carriageways(DualCarriagewayOptions(**options))
            if roundabouts:
                options = roundabouts if isinstance(roundabouts, dict) else {}
                self.merge_roundabout_branches(
                    RoundaboutOptions(**options), step="roundabouts_2"
                )
        if DUAL_COLUMN not in self.data:
            self.data[DUAL_COLUMN] = empty_dual_column(len(self.data), self.data.index)

        # merge continuous arcs
        if merge_arcs:
            before = len(self.data)
            self.data = self.merge_arcs()
            self.logger.info(
                "merge_arcs: %d arcs merged into %d", before, len(self.data)
            )
        else:
            self.data = self.bike_lanes(self.data)
            self.data[self.schema.troncons] = self.single_troncons(self.data)

        self.data[self.schema.troncons] = self.compact_troncons(self.data)

        # merging makes new loops, and access is now known: drop again the
        # unnamed loops that cars cannot use
        self.drop_unnamed_loops(self.data[self.schema.acces_vl].eq(False))

        # add attributes to dataframe
        self.update_dataframe_attrs()
        self.logger.info(
            "BDTopoFilter: %d arcs in %.1f s",
            len(self.data),
            time.perf_counter() - start,
        )

    def _data_from_parser(self) -> gpd.GeoDataFrame:
        """The data of the parser, as read from its cache: geometry last, attrs
        copied. A copy: with the copy-on-write of pandas 3, the filter does not
        change the parser data, and copies only the columns it changes."""
        data = self.parser.data
        geom = data.geometry.name
        res = data[[c for c in data.columns if c != geom] + [geom]]
        res.attrs = copy.deepcopy(data.attrs)
        return res

    def _geoparquet_from_cache(self, file: str) -> gpd.GeoDataFrame:
        """Read a parquet file and return a GeoDataFrame"""

        _file = self.schema.__getattribute__(file)
        _path = self.cache_path / _file
        if not _path.exists():
            raise FileNotFoundError(
                f"No parser cache file {_file} in {self.cache_path}: give the "
                "BDTopoParser itself, or write the cache with "
                "BDTopoParser(...).to_parquet(folder) first"
            )

        return from_geoparquet_safe(_path, crs=self.crs)

    def _check_cache_columns(self) -> None:
        """Raise a ValueError if the parser cache misses columns of the current
        parser, as a cache written before urbanstreets 0.4 (from and to instead of
        source and target, BDTopo names of the car access and communes)"""
        required = [
            self.schema.source,
            self.schema.target,
            *self.schema.parser_rename.values(),
        ]
        missing = [c for c in required if c not in self.data.columns]
        if missing:
            raise ValueError(
                f"The parser cache in {self.cache_path} was written by an older "
                f"version of urbanstreets (before urbanstreets 0.4), columns "
                f"{missing} are missing: parse the BD TOPO geopackage again with "
                "BDTopoParser(...).to_parquet(folder)"
            )

    def to_parquet(
        self,
        path: str | Path,
        compression: str = "zstd",
        row_group_size: int = ROW_GROUP_SIZE,
    ) -> None:
        """Save the network to a GeoParquet file.

        Rows are sorted by the Hilbert distance of their geometry, with a
        covering bbox, for fast reads of an area; the columns are documented in
        the file. The folder is created if needed.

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
        to_geoparquet_safe(
            self.data,
            path,
            compression=compression,
            hilbert=True,
            covering_bbox=True,
            row_group_size=row_group_size,
            columns=COLUMNS,
        )

    # ----------------------------------------------------------------------------------
    # data functions

    def fix_nature_velo(self) -> None:
        """Convert non vl_accessible routes with amenagement_velo to
        nature_restriction vélo"""
        mask_vl = self.data[self.schema.acces_vl] == self.schema.noacces
        rest_col = "nature_de_la_restriction"
        before = self.data[rest_col].copy()
        for col in self.schema.amgt_velo:
            self.data.loc[(mask_vl) & (self.data[col].notna()), rest_col] = self.data[
                col
            ]
        self.logger.info(
            "fix_nature_velo: %d restrictions from the bike lane of arcs without "
            "car access",
            changed(before, self.data[rest_col]),
        )

    def fix_nature_accesvl(self) -> None:
        """Non VL accessible Chemin and Route_Empierrée and nature_detaille velo are
        converted to Sentier"""
        # convert route type to sentier if nature_detaille velo and acces Physiquement
        # impossible
        mask_velo = self.schema_mask("nature_rest_velo")
        mask_route = self.data["nature"].isin(["Route empierrée", "Chemin"])
        mask_imp = self.data[self.schema.acces_vl] == self.schema.noacces
        before = self.data["nature"].copy()
        self.data.loc[(mask_velo | mask_route) & mask_imp, "nature"] = "Sentier"
        self.logger.info(
            "fix_nature_accesvl: %d arcs without car access become Sentier",
            changed(before, self.data["nature"]),
        )

    def split_nature_detaillee(self) -> None:
        """Simplify nature and convert some values to nature_detaillee"""

        # extract detailed nature column
        for col, values in self.schema.to_nature_detaillee.items():
            self.data.loc[self.data[col].isin(values), self.schema.nature_detaillee] = (
                self.data[col]
            )
        self.logger.info(
            "split_nature_detaillee: %d arcs with a detailed nature",
            int(self.data[self.schema.nature_detaillee].notna().sum()),
        )

    def normalize_velo(self) -> None:
        """Normalize velo columns"""

        bike_cols = [
            self.schema.nature_detaillee,
            "amenagement_cyclable_gauche",
            "sens_amenagement_cyclable_gauche",
            "amenagement_cyclable_droit",
            "sens_amenagement_cyclable_droit",
        ]
        res = self.data[bike_cols].copy()
        pairs = [
            (
                "amenagement_cyclable_gauche",
                "sens_amenagement_cyclable_gauche",
            ),
            (
                "amenagement_cyclable_droit",
                "sens_amenagement_cyclable_droit",
            ),
        ]

        mask_nat_det = self.schema_mask("nature_rest_velo")
        counts = {}

        # set sens_amenagement to None if amenagement is None
        for amgt, dir in pairs:
            mask = res[amgt].isna()
            res.loc[mask, dir] = pd.NA

        # direction coherency, only on streets that are not one way for cars: with
        # traffic on the right, the left lane goes against the geometry and the
        # right lane along it. On one way streets, lanes on both sides may go the
        # same way, or one of them against the traffic
        one_way = self.data[self.schema.sens_circulation].isin(
            ["Sens direct", "Sens inverse"]
        )
        two_way = ~one_way.fillna(False).astype(bool)
        mask = (
            two_way
            & res["sens_amenagement_cyclable_gauche"].isin(
                ["Sens direct", "Double sens"]
            )
            & (res["sens_amenagement_cyclable_droit"] == "Sens direct")
        )
        counts["left lanes set against the geometry"] = int(mask.fillna(False).sum())
        res.loc[mask, "sens_amenagement_cyclable_gauche"] = "Sens inverse"

        mask = (
            two_way
            & (res["sens_amenagement_cyclable_gauche"] == "Sens inverse")
            & res["sens_amenagement_cyclable_droit"].isin(
                ["Sens inverse", "Double sens"]
            )
        )
        counts["right lanes set along the geometry"] = int(mask.fillna(False).sum())
        res.loc[mask, "sens_amenagement_cyclable_droit"] = "Sens direct"

        # set amenagement and sens to nature detaille cyclable
        counts["lanes from the detailed nature"] = int(mask_nat_det.sum())
        res.loc[mask_nat_det, "amenagement_cyclable_droit"] = res[
            self.schema.nature_detaillee
        ]
        res.loc[mask_nat_det, "sens_amenagement_cyclable_droit"] = "Double sens"

        # set sens columns as boolean
        for col in [
            "sens_amenagement_cyclable_gauche",
            "sens_amenagement_cyclable_droit",
        ]:
            res[col] = map_dict(res[col], self.schema.direction_map)

        # switch directions if right direction is False and left direction is True,
        # on streets that are not one way for cars
        mask = ~res["sens_amenagement_cyclable_droit"]
        mask &= res["sens_amenagement_cyclable_gauche"]
        mask = mask.fillna(False).astype(bool) & two_way
        counts["sides swapped"] = int(mask.sum())
        res.loc[mask, "sens_amenagement_cyclable_droit"] = True
        res.loc[mask, "sens_amenagement_cyclable_gauche"] = False
        self.logger.info(
            "normalize_velo: %s", ", ".join(f"{v} {k}" for k, v in counts.items())
        )

        # sens columns stay booleans relative to the geometry (True along it, False
        # against it, Na both ways), as in BDTopo
        bike_cols.remove(self.schema.nature_detaillee)
        self.data[bike_cols] = res[bike_cols]

    def set_vl_direction(self) -> None:
        """Add a boolean direction column for cars"""

        col = self.schema.dir_vl
        dir_col = self.schema.sens_circulation
        df = map_dict(self.data[dir_col], self.schema.direction_map)
        self.data[col] = df.astype("bool[pyarrow]")

    def set_bus_direction(self) -> None:
        """Add a boolean direction column for bus, combining car direction and bus
        lanes"""

        col = self.schema.dir_transit
        dir_col = self.schema.reserve_bus

        df = self.data[self.schema.dir_vl].copy()
        bus_lane = map_dict(self.data[dir_col], self.schema.direction_map)

        df.loc[(self.data[dir_col].notna()) & (bus_lane.isna())] = self.schema.bidi
        df.loc[(df == self.schema.forward) & (bus_lane == self.schema.backward)] = (
            self.schema.bidi
        )
        df.loc[(df == self.schema.backward) & (bus_lane == self.schema.forward)] = (
            self.schema.bidi
        )

        self.data[col] = df.astype("bool[pyarrow]")

    def set_bike_direction(self) -> None:
        """Add a boolean direction column for bikes"""

        df = self.data[self.schema.dir_vl].copy()

        # modify direction if
        amgt_col, dir_col = (
            "amenagement_cyclable",
            "sens_amenagement_cyclable",
        )
        for dir in ["_gauche", "_droit"]:
            mask = self.data[amgt_col + dir].notna()
            df.loc[mask] = self.merge_directions(
                df.loc[mask], self.data.loc[mask, dir_col + dir]
            )

        # contraflow without marking: both ways
        df.loc[self.schema_mask("bike_contraflow")] = self.schema.bidi

        self.data[self.schema.dir_velo] = df.astype("bool[pyarrow]")

    def set_walk_direction(self) -> None:
        """Add a boolean direction column for walk"""

        col = self.schema.dir_pieton
        self.data[col] = pd.Series(
            self.schema.bidi,
            index=self.data.index,
            dtype="boolean[pyarrow]",
        )

    @staticmethod
    def merge_directions(forward: pd.Series, reverse: pd.Series) -> pd.Series:
        """Combine two boolean direction series into one"""

        res = forward & reverse

        # if one direction is False and the other is True or one is NA, set
        # bidirectional : pd.NA
        mask = (forward & ~reverse) | (~forward & reverse)
        mask |= (forward.isna()) | (reverse.isna())
        res.loc[mask] = pd.NA

        return res.astype("bool[pyarrow]")

    # ----------------------------------------------------------------------------------
    # access functions

    def set_vl_acces(self):
        """Simplify acces_vehicule_leger column to nullable boolean, enforce coherence
        on connected_components on restricted acces.

        BDTopo gives a car speed of 0 to the streets that cars cannot use (barrier,
        private road...): open streets with a speed of 0 are restricted. Walk and bike
        access copy the restricted car access without these streets.
        """

        col = self.schema.acces_vl
        res = self.data[col].copy()
        res = map_dict(res, self.schema.access_map)

        # enforce other cases
        # no access on reserve_aux bus or nature in chemin, sentier, escalier or
        # maritime; a street open to cars with a bus reservation stays open: its
        # reservation is a bus lane, set by add_bus_lanes_on_roads
        reserved = self.data.reserve_aux_bus.notna()
        open_road = reserved & res.eq(True).fillna(False)
        self.bus_on_road = map_dict(
            self.data.loc[open_road, self.schema.reserve_bus],
            self.schema.direction_map,
        )
        mask = reserved & ~open_road
        mask |= self.schema_mask("no_access_vl")
        mask |= self.schema_mask("nature_rest_velo")
        res.loc[mask] = False

        # restricted access without the speed rule, copied by walk and bike access
        self.restricted_vl = self._restrict_components(res).isna()

        zero_speed = self.data[self.schema.vitesse_vl].eq(0).fillna(False)
        zero_speed &= res.eq(True).fillna(False)
        res.loc[zero_speed] = pd.NA
        restricted = res.isna().sum()
        self.data[col] = self._restrict_components(res)
        self.logger.info(
            "set_vl_acces: %d open streets restricted for a car speed of 0, %d "
            "outside the largest component of the open streets; %s",
            int(zero_speed.sum()),
            int(self.data[col].isna().sum() - restricted),
            self._access_counts(col),
        )

    def _access_counts(self, col: str) -> str:
        """The open, closed and restricted arcs of an access column, for logs"""
        values = self.data[col]
        return (
            f"{col}: {int(values.eq(True).sum())} open, "
            f"{int(values.eq(False).sum())} closed, "
            f"{int(values.isna().sum())} restricted"
        )

    def _restrict_components(self, access: pd.Series) -> pd.Series:
        """Restrict the access of the open streets outside the largest connected
        component of the open streets"""
        mask = access.eq(True).fillna(False)
        comp = self.graph(mask).components()
        comp = comp.loc[comp != comp.value_counts().index[0]]
        mask &= self.data[self.schema.source].isin(comp.index)

        access = access.copy()
        access.loc[mask] = pd.NA
        return access

    def set_transit_acces(self):
        """Transit access: the car access, and open on the streets reserved to
        buses"""
        col = self.schema.acces_transit
        reserv_col = self.schema.reserve_bus

        self.data[col] = self.data[self.schema.acces_vl]
        mask = self.data[reserv_col].notna()
        opened = int((mask & self.data[col].ne(True).fillna(True)).sum())
        self.data.loc[mask, col] = True
        self.logger.info(
            "set_transit_acces: %d streets reserved to buses opened; %s",
            opened,
            self._access_counts(col),
        )

    def fix_speed(self, min_speed=10):
        """Fix vitesse_moyenne_vl column to be consistent with acces_vehicule_leger:
        NA without car or bus access, the raw speed of the BDTopo rules for the
        streets with a speed of 0 (restricted access, bus only), and at least
        min_speed"""

        col = self.schema.vitesse_vl

        # if non accessible, set speed to NA; restricted access (Na) is accessible,
        # and streets reserved to buses keep a speed for transit
        mask = self.data[self.schema.acces_vl].ne(False).fillna(True)
        mask |= self.data[self.schema.reserve_bus].notna()
        to_na = int((~mask & self.data[col].notna()).sum())
        self.data.loc[~mask, col] = pd.NA

        # BDTopo gives a speed of 0 to restricted and bus only streets
        zero = mask & self.data[col].eq(0).fillna(False)
        self.data.loc[zero, col] = self.raw_speed(self.data.loc[zero])

        # if accessible, set minimum speed
        slow = mask & (self.data[col] < min_speed).fillna(False)
        self.data.loc[slow, col] = min_speed
        self.logger.info(
            "fix_speed: %d speeds set to NA without car or bus access, %d speeds of "
            "0 set to the raw speed of the BDTopo rules, %d speeds raised to %s km/h",
            to_na,
            int(zero.sum()),
            int(slow.sum()),
            min_speed,
        )

    @staticmethod
    def raw_speed(df: pd.DataFrame) -> np.ndarray:
        """Raw car speed in km/h of the BDTopo rules, before the BDTopo penalties,
        from the nature, importance, urbain and largeur_de_chaussee columns; 0 if no
        rule applies. The rules for tolls and level crossings (50 km/h) are not
        applied, they need other layers"""

        nature = df["nature"]
        importance = df["importance"].astype("Int64").fillna(0).to_numpy()
        urban = df["urbain"].eq(True).fillna(False).to_numpy(dtype=bool)
        width = df["largeur_de_chaussee"].astype("Float64")

        def by_importance(speeds: dict) -> np.ndarray:
            rural = pd.Series(importance).map({k: v[0] for k, v in speeds.items()})
            town = pd.Series(importance).map({k: v[1] for k, v in speeds.items()})
            return np.where(urban, town, rural).astype(float)

        # rules in the order of BDTopo, the first one that applies is used
        rules = [
            (nature.eq("Route empierrée"), 10),
            (nature.eq("Chemin"), 1),
            (importance == 6, 10),
            (width.gt(0) & width.lt(2.9), 10),
            (nature.eq("Type autoroutier"), by_importance(RAW_SPEED_MOTORWAY)),
            (nature.eq("Rond-point"), 25),
            (nature.eq("Bretelle") & (importance <= 4), 60),
            (nature.eq("Bretelle"), 55),
            (np.ones(len(df), dtype=bool), by_importance(RAW_SPEED_ROAD)),
        ]
        conditions = [
            np.asarray(pd.Series(c).fillna(False), dtype=bool) for c, _ in rules
        ]
        speeds = np.select(conditions, [v for _, v in rules], default=np.nan)
        return np.nan_to_num(speeds, nan=0.0).astype(np.int64)

    def fix_lanes(self):
        """Fix nombre_de_voies column to be consistent with acces_vehicule_leger,
        and update largeur_chausse to a minimum width per lane"""

        col = "nombre_de_voies"

        # if non accessible, set to NA. Restricted access (NA) counts as
        # accessible, as in fix_speed
        mask = self.data[self.schema.acces_vl].eq(False).fillna(False)
        to_na = int((mask & self.data[col].notna()).sum())
        self.data.loc[mask, col] = pd.NA

        # if accessible, set minimum to 1
        width_mask = (self.data[col] == 0).fillna(False) | self.data[col].isna()
        self.data.loc[(~mask) & (width_mask), col] = 1

        # fix largeur_chaussee
        width_col = "largeur_de_chaussee"
        min_width = self.schema.largeur_chaussee_mini
        narrow = self.data[col].notna()
        narrow &= (self.data[width_col] < self.data[col] * min_width).fillna(False)
        self.data.loc[narrow, width_col] = self.data[col] * min_width
        self.logger.info(
            "fix_lanes: %d lane numbers set to NA without car access, %d set to 1, "
            "%d widths raised to %s m a lane",
            to_na,
            int(((~mask) & width_mask).sum()),
            int(narrow.sum()),
            min_width,
        )

    def set_walk_acces(
        self,
        restricted: gpd.GeoSeries = None,
        no_access: gpd.GeoSeries = None,
    ):
        """Simplify acces_pieton column to nullable boolean, set to restricted or
        no_access within geometries.

        Closed: type autoroutier, piste cyclable, schema.no_access_pieton natures
        (bretelles, ferries) and car speeds above schema.walk_max_speed. Restricted:
        the restricted car access, without the speed 0 rule, and sentiers in
        restricted zones.
        """

        col = self.schema.acces_pieton

        res = self.data[[col, "geometry"]].copy()
        res[col] = map_dict(res[col], self.schema.access_map)

        # default value True
        res[col] = res[col].fillna(True)

        # no walk access cases
        speed = self.data[self.schema.vitesse_vl]
        mask = self.data["type_autoroutier"].eq(True)
        mask |= self.data[self.schema.nature_detaillee] == "Piste cyclable"
        mask |= self.schema_mask("no_access_pieton")
        mask |= speed > self.schema.walk_max_speed
        mask = mask.fillna(False)
        counts = {"closed by nature or speed": int(mask.sum())}
        res.loc[mask, col] = False

        # copy access restrictions from vl_access, without the streets restricted
        # for a car speed of 0 (barrier, private road...)
        mask = getattr(self, "restricted_vl", None)
        if mask is None:
            mask = self.data[self.schema.acces_vl].isna()
        counts["restricted as cars"] = int(mask.sum())
        res.loc[mask, col] = pd.NA

        # spatial selection on restricted and no_access
        mask_sentier = self.data["nature"] == "Sentier"
        if restricted is not None:
            mask = self.within_zones(res, restricted) & mask_sentier
            counts["sentiers restricted in a zone"] = int(mask.sum())
            res.loc[mask, col] = pd.NA

        if no_access is not None:
            mask = self.within_zones(res, no_access) & mask_sentier
            counts["sentiers closed in a zone"] = int(mask.sum())
            res.loc[mask, col] = False

        self.data[col] = res[col]
        self.logger.info(
            "set_walk_acces: %s; %s",
            ", ".join(f"{v} {k}" for k, v in counts.items()),
            self._access_counts(col),
        )

    @staticmethod
    def within_zones(df: gpd.GeoDataFrame, zones: gpd.GeoSeries) -> pd.Series:
        """Boolean mask of the rows of df whose geometry is contained in one of the
        zones"""
        # the query returns pairs of (zone, row) positions
        _, rows = df.sindex.query(zones, predicate="contains")
        mask = pd.Series(False, index=df.index)
        mask.iloc[rows] = True
        return mask

    def set_bike_acces(self):
        """Add a new acces_velo column, True if access, False if no access, Na if
        restricted: the walk access, closed on schema.no_access_velo natures (stairs),
        open with a bike lane"""

        col = self.schema.acces_velo
        # copy walk_acces column
        self.data[col] = self.data[self.schema.acces_pieton]

        # no bike access (stairs)
        stairs = self.schema_mask("no_access_velo").fillna(False)
        stairs &= self.data[col].ne(False).fillna(True)
        self.data.loc[stairs, col] = False

        # set acces True to bike lanes
        mask = self.data[self.schema.amgt_velo].notna().any(axis=1)
        opened = int((mask & self.data[col].ne(True).fillna(True)).sum())
        self.data.loc[mask, col] = True
        self.logger.info(
            "set_bike_acces: walk access, %d stairs closed, %d streets with a bike "
            "lane opened; %s",
            int(stairs.sum()),
            opened,
            self._access_counts(col),
        )

    def unique_dir_for_no_acces(self):
        """If no access, then direction is set to bidirectional"""

        pairs = [
            (self.schema.acces_vl, self.schema.dir_vl),
            (self.schema.acces_velo, self.schema.dir_velo),
            (self.schema.acces_transit, self.schema.dir_transit),
            (self.schema.acces_pieton, self.schema.dir_pieton),
        ]

        counts = {}
        for acces, dir in pairs:
            mask = self.data[acces].eq(False).fillna(False)
            counts[dir] = int((mask & self.data[dir].notna()).sum())
            self.data.loc[mask, dir] = pd.NA
        self.logger.info(
            "unique_dir_for_no_acces: one way directions set to both ways without "
            "access, %s",
            ", ".join(f"{k} {v}" for k, v in counts.items()),
        )

    def add_lane_columns(self) -> None:
        """Empty columns of the lanes of each side that BD TOPO does not give: the
        offset of the bike lanes, and the bus lanes"""
        # pd.ArrowDtype(pa.string()) as the BD TOPO columns: "string[pyarrow]" is
        # stored as large_string
        dtypes = {"type": pd.ArrowDtype(pa.string()), "sens": "bool[pyarrow]"}
        for cols in self.schema.side_lanes().values():
            for field_, col in cols.items():
                if col not in self.data:
                    dtype = dtypes.get(field_, "double[pyarrow]")
                    self.data[col] = pd.Series(
                        pd.NA, index=self.data.index, dtype=dtype
                    )

    def add_bus_lanes_on_roads(self) -> None:
        """Bus lanes of the streets open to cars with a bus reservation
        (reserve_aux_bus): on the side of the buses, the right side along the
        geometry, the left side against it, both sides both ways"""
        direction = self.bus_on_road.reindex(
            self.bus_on_road.index.intersection(self.data.index)
        )
        both = direction.isna()
        sides = (
            ("voie_bus_droit", True, direction.eq(True)),
            ("voie_bus_gauche", False, direction.eq(False)),
        )
        for side, along, one_way in sides:
            cols = self.schema.voie_bus[side]
            rows = direction.index[(one_way.fillna(False) | both).to_numpy(bool)]
            self.data.loc[rows, cols["type"]] = "Bus"
            self.data.loc[rows, cols["sens"]] = along
        self.logger.info(
            "add_bus_lanes_on_roads: %d streets open to cars with a bus lane",
            len(direction),
        )

    def transfer_bike_paths(self, options: BikePathOptions) -> None:
        """Dedicated bike paths along a road become bike lanes of the road, see
        urbanstreets.bikepaths.transfer_bike_paths"""
        before = len(self.data)
        arcs = self.data
        self.data, c = transfer_bike_paths(
            self.data, self.schema, options, inspect=self.inspection is not None
        )
        self._inspect("bike_paths", arcs, c)
        self.logger.info(
            "bike_paths: %d sentiers along a road flagged as bike paths, %d roads "
            "opened to walk",
            c["sentiers"],
            c["walk_opened"],
        )
        self.logger.info(
            "bike_paths: %d arcs dropped (%d bike paths, %.1f km, and %d connectors), "
            "on %d of %d paths between road nodes, and %d of %d paths past "
            "entries (skip %d); refused on the first pass: %d without a road path "
            "shorter than %g times on the roads near the bike paths, %d farther "
            "than %g m, %d on another level over more than %g m, %d closed to "
            "walk, %d with a lane on less than %g of the road path; %d lanes set "
            "(%d sides with a lane kept), %d one way streets opened both ways to "
            "bikes; %d of %d bike paths (%.1f km) left",
            c["arcs_dropped"],
            c["arcs_dropped"] - c["connectors_dropped"],
            c["km_dropped"],
            c["connectors_dropped"],
            c["accepted"],
            c["paths"],
            c["skip_accepted"],
            c["skip_paths"],
            options.skip,
            c["no_road"],
            options.max_ratio,
            c["too_far"],
            options.max_distance,
            c["other_level"],
            options.level_length,
            c["walk"],
            c["few_lanes"],
            options.path_cover,
            c["lanes"],
            c["lanes_kept"],
            c["two_way"],
            c["bike_paths"] - c["arcs_dropped"] + c["connectors_dropped"],
            c["bike_paths"],
            c["bike_paths_km"] - c["km_dropped"],
        )
        self.logger.info(
            "bike_paths: %d arcs added (%d by splitting %d roads, %d by cutting bike "
            "paths where they leave a road, of %d departures), %d nodes of paths "
            "reconnected to a road; %d short bike paths left dropped (shorter than "
            "%g m: %d dead ends, %d links between roads with a bike route at most "
            "%g m longer), %d arcs left",
            c["arcs_added"] + c["departure_cuts"],
            c["arcs_added"],
            c["split"],
            c["departure_cuts"],
            c["departures"],
            c["reconnected"],
            c["short_links"] + c["short_dead_ends"],
            options.short_length,
            c["short_dead_ends"],
            c["short_links"],
            options.short_detour,
            len(self.data),
        )
        self.logger.info(
            "bike_paths: %d of %d paths between the points of the roads facing the "
            "bike paths left, %d roads cut; %d sentiers left not bike paths",
            c["facing_accepted"],
            c["facing_paths"],
            c["road_cuts"],
            c.get("sentiers_left", 0),
        )
        if c["dropped_cleabs"]:
            self.logger.debug(
                "bike_paths: dropped cleabs %s",
                ", ".join(str(x) for x in c["dropped_cleabs"]),
            )
        if c["short_cleabs"]:
            self.logger.debug(
                "bike_paths: short bike paths dropped, cleabs %s",
                ", ".join(str(x) for x in c["short_cleabs"]),
            )
        short = c["short_links"] + c["short_dead_ends"]
        added = c["arcs_added"] + c["departure_cuts"] + c["road_cuts"]
        assert len(self.data) == before - c["arcs_dropped"] + added - short

    def transfer_bus_ways(self, options: BikePathOptions) -> None:
        """Roads reserved to buses along a road become bus lanes of the road, see
        urbanstreets.bikepaths.transfer_bike_paths with the kind bus"""
        before = len(self.data)
        arcs = self.data
        self.data, c = transfer_bike_paths(
            self.data,
            self.schema,
            options,
            "bus",
            inspect=self.inspection is not None,
        )
        self._inspect("bus_ways", arcs, c)
        self.logger.info(
            "bus_ways: %d arcs dropped (%d bus ways, %.1f km, and %d connectors), "
            "on %d of %d paths between road nodes, and %d of %d paths past "
            "entries; refused on the first pass: %d without a road path, %d "
            "farther than %g m, %d on another level, %d with a lane on less than "
            "%g of the road path; %d bus lanes set (%d sides with a lane kept), %d "
            "roads opened both ways to buses",
            c["arcs_dropped"],
            c["arcs_dropped"] - c["connectors_dropped"],
            c["km_dropped"],
            c["connectors_dropped"],
            c["accepted"],
            c["paths"],
            c["skip_accepted"],
            c["skip_paths"],
            c["no_road"],
            c["too_far"],
            options.max_distance,
            c["other_level"],
            c["few_lanes"],
            options.path_cover,
            c["lanes"],
            c["lanes_kept"],
            c["two_way"],
        )
        self.logger.info(
            "bus_ways: %d arcs added (%d by splitting %d roads, %d by cutting bus "
            "ways where they leave a road, of %d departures), %d nodes of paths "
            "reconnected to a road, %d arcs left",
            c["arcs_added"] + c["departure_cuts"],
            c["arcs_added"],
            c["split"],
            c["departure_cuts"],
            c["departures"],
            c["reconnected"],
            len(self.data),
        )
        if c["dropped_cleabs"]:
            self.logger.debug(
                "bus_ways: dropped cleabs %s",
                ", ".join(str(x) for x in c["dropped_cleabs"]),
            )
        added = c["arcs_added"] + c["departure_cuts"]
        assert len(self.data) == before - c["arcs_dropped"] + added

    def merge_roundabout_branches(
        self, options: RoundaboutOptions, step: str = "roundabouts"
    ) -> None:
        """The two one way branches between a road and a roundabout become a two
        way arc, see urbanstreets.roundabouts.merge_roundabout_branches; step is
        the name of the step in the log"""
        before = len(self.data)
        arcs = self.data
        self.data, c = merge_roundabout_branches(
            self.data, self.schema, options, inspect=self.inspection is not None
        )
        self._inspect(step, arcs, c)
        self.logger.info(
            "%s: %d pairs of one way branches merged into a two way arc, "
            "of %d found on %d rings (%d triangles, %d junctions); refused: %d "
            "with a one way approach, %d with another road on the ring between "
            "the branches, %d with a branch longer than %g m, %d on another "
            "level, %d with different access, %d farther than %g m apart",
            step,
            c["merged"],
            c["pairs"],
            c["rings"],
            c["triangles"],
            c["junctions"],
            c["refused_approach"],
            c["refused_ring"],
            c["refused_length"],
            options.max_length,
            c["refused_level"],
            c["refused_access"],
            c["refused_gap"],
            options.max_distance,
        )
        self.logger.info(
            "%s: %d arcs dropped, %d added (%d ring arcs split, %d new "
            "arcs on a ring node), %d paths reconnected to a new arc, %d paths "
            "between two branches dropped, %d arcs left",
            step,
            c["arcs_dropped"],
            c["arcs_added"],
            c["ring_split"],
            c["ring_nodes"],
            c["paths_reconnected"],
            c["path_loops"],
            len(self.data),
        )
        if c["dropped_cleabs"]:
            self.logger.debug(
                "%s: dropped branches, cleabs %s",
                step,
                ", ".join(str(x) for x in c["dropped_cleabs"]),
            )
        if c["loop_cleabs"]:
            self.logger.debug(
                "%s: paths between two branches dropped, cleabs %s",
                step,
                ", ".join(str(x) for x in c["loop_cleabs"]),
            )
        assert len(self.data) == before - c["arcs_dropped"] + c["arcs_added"]

    def merge_dual_carriageways(self, options: DualCarriagewayOptions) -> None:
        """The two carriageways of dual carriageway roads move to their middle line,
        see urbanstreets.dualcarriageways.merge_dual_carriageways"""
        before = len(self.data)
        arcs = self.data
        self.data, c = merge_dual_carriageways(
            self.data, self.schema, options, inspect=self.inspection is not None
        )
        self._inspect("dual_carriageways", arcs, c)
        self.logger.info(
            "dual_carriageways: %d sections of dual carriageways moved to their "
            "middle line, of %d runs of %d chains of carriageways within %g m; "
            "refused: %d with lengths more than %g times different, %d on a "
            "chain section already paired, %d too short; %d ends moved to the "
            "node before a ring, %d arcs split at the ends",
            c["merged"],
            c["pairs"],
            c["chains"],
            options.max_distance,
            c["refused_ratio"],
            options.max_ratio,
            c["refused_overlap"],
            c["refused_short"],
            c["ends_moved"],
            c["arcs_split"],
        )
        self.logger.info(
            "dual_carriageways: %d arcs dropped, %d added (%d one way arcs on "
            "the middle lines, %d parts of split arcs), %d side roads extended, %d "
            "junctions merged, %d loops dropped, %d arcs left",
            c["arcs_dropped"],
            c["arcs_added"] + c["split_added"],
            c["arcs_added"],
            c["split_added"],
            c["extended"],
            c["junctions"],
            c["loops"],
            len(self.data),
        )
        if options.eyes:
            self.logger.info(
                "dual_carriageways: %d eyes (one way branches between the same "
                "nodes, at most %g m) moved to their middle line, of %d found; "
                "refused: %d farther than %g m apart, with lengths more than %g "
                "times different, two names or a node inside, %d on a branch "
                "already paired, %d too short; %d arcs dropped, %d added, %d side "
                "roads extended, %d junctions merged, %d loops dropped",
                c["eyes_merged"],
                options.eye_length,
                c["eyes_eye_candidates"],
                c["eyes_eye_refused"],
                options.max_distance,
                options.max_ratio,
                c["eyes_refused_overlap"],
                c["eyes_refused_short"],
                c["eyes_arcs_dropped"],
                c["eyes_arcs_added"] + c["eyes_split_added"],
                c["eyes_extended"],
                c["eyes_junctions"],
                c["eyes_loops"],
            )
        if options.rings:
            self.logger.info(
                "dual_carriageways: %d pairs of one way roads of opposite directions "
                "between two roundabouts moved to their middle line, of %d found; "
                "%d arcs dropped, %d added, %d side roads extended",
                c["rings_merged"],
                c["rings_pairs"],
                c["rings_arcs_dropped"],
                c["rings_arcs_added"] + c["rings_split_added"],
                c["rings_extended"],
            )
        added, dropped = 0, 0
        for prefix in ("", "eyes_", "rings_"):
            added += c.get(f"{prefix}split_added", 0) + c.get(f"{prefix}arcs_added", 0)
            dropped += c.get(f"{prefix}arcs_dropped", 0)
        assert len(self.data) == before + added - dropped

    # ----------------------------------------------------------------------------------
    # graph based functions

    def _inspect(self, step: str, before: gpd.GeoDataFrame, counts: dict) -> None:
        """With inspect, the table of a step: its candidates (taken out of the
        counts) and the arcs it dropped and added"""
        found = counts.pop("candidates", None)
        if self.inspection is None:
            return
        self.inspection[step], self.inspection[step + inspection.NEW] = (
            inspection.table(step, found, before, self.data)
        )
        self.logger.info(
            "%s: inspection table of %d rows", step, len(self.inspection[step])
        )

    def filter_components(self, comp_size: int | None):
        """Filter components by minimum number of nodes, 0 to keep only the largest
        component"""
        if comp_size is not None:
            before = len(self.data)
            graph = self.graph()
            self.data = pg.filter_components(
                self.data,
                self.schema.source,
                self.schema.target,
                graph=graph,
                # 0 keeps the largest component only
                min_size=comp_size or None,
            )
            self._log_dropped(
                "filter_components",
                before,
                " outside the largest component"
                if not comp_size
                else f" in components of less than {comp_size} nodes",
            )

    def drop_unnamed_loops(self, no_car: pd.Series | None = None):
        """Drop unnamed loops (same source and target) that cars cannot use, and
        the unnamed rural loops (Chemin, Sentier, Route empierrée).

        An unnamed loop at the end of a road, such as a turning loop, often
        serves buildings: it is kept if cars can use it, even restricted to
        residents, and it is attached to another arc.

        Arguments:
            - no_car : boolean mask of arcs that cars cannot use. By default,
              BDTopo access value "Physiquement impossible", as in the
              parsed data
        """
        source = self.data[self.schema.source].to_numpy()
        target = self.data[self.schema.target].to_numpy()

        loop = source == target
        if no_car is None:
            no_car = self.data[self.schema.acces_vl] == self.schema.noacces
        # a loop is attached if its node is an end of an arc that is not a loop
        others = np.concatenate([source[~loop], target[~loop]])
        attached = np.isin(source, others)
        # rural by nature, or by detailed nature once split
        rural = np.zeros(len(loop), dtype=bool)
        for col in ("nature", "nature_detaillee"):
            if col in self.data:
                rural |= self.data[col].isin(RURAL).to_numpy(dtype=bool, na_value=False)

        mask = loop & self.is_unnamed().to_numpy(dtype=bool, na_value=False)
        mask &= no_car.to_numpy(dtype=bool, na_value=False) | ~attached | rural
        before = len(self.data)
        self.data = self.data.loc[~mask]
        self._log_dropped("drop_unnamed_loops", before, " (unnamed loops)")

    def drop_unnamed_deadends(self, threshold: float | None):
        """Drop dead-end branches of unnamed rural arcs (Chemin, Sentier, Route
        empierrée) whose total length is at most threshold.

        A branch starts at a dead end (node of degree 1) and follows unnamed rural arcs
        through nodes of degree 2. It stops at a junction, at another dead end, or
        before an arc that is named or not rural. A long track split in short arcs is
        kept, as its branch is longer than threshold.
        """
        if threshold is None:
            return

        n_arcs = len(self.data)
        length = self.data.geometry.length.to_numpy()
        rural = self.data["nature"].isin(RURAL)
        candidate = (self.is_unnamed() & rural).to_numpy(dtype=bool, na_value=False)

        # node numbers from 0, for the ends of the arcs: sources then targets
        ends, _ = pd.factorize(
            np.concatenate(
                [
                    self.data[self.schema.source].to_numpy(),
                    self.data[self.schema.target].to_numpy(),
                ]
            )
        )
        source, target = ends[:n_arcs], ends[n_arcs:]
        # a loop counts twice
        degree = np.bincount(ends)

        # the first two arcs at each node, -1 if none: enough for nodes of degree 1
        # or 2, the only ones a branch goes through
        order = np.argsort(ends, kind="stable")
        arcs = order % n_arcs
        start = np.flatnonzero(np.r_[True, np.diff(ends[order]) != 0])
        first = arcs[start]
        second = np.where(degree >= 2, arcs[np.minimum(start + 1, len(arcs) - 1)], -1)

        to_drop = []
        branches = 0
        for tip in np.flatnonzero(degree == 1):
            arc, node = first[tip], tip
            branch, total = [], 0.0
            while candidate[arc] and arc not in branch:
                branch.append(arc)
                total += length[arc]
                if total > threshold:
                    break
                node = target[arc] if source[arc] == node else source[arc]
                if degree[node] != 2:
                    break
                # the other arc at the node, none for a loop
                arc = first[node] if first[node] != arc else second[node]
                if arc == branch[-1] or arc < 0:
                    break
            if branch and total <= threshold:
                to_drop.extend(branch)
                branches += 1

        keep = np.ones(n_arcs, dtype=bool)
        keep[to_drop] = False
        self.data = self.data.loc[keep]
        self._log_dropped(
            "drop_unnamed_deadends",
            n_arcs,
            f" in {branches} unnamed rural dead ends of at most {threshold} m",
        )

    # ----------------------------------------------------------------------------------
    # merge linear arcs (no crossing, similar attributes, same direction)

    def merge_arcs(self) -> gpd.GeoDataFrame:

        df = self.data.reset_index(drop=True)
        sc = self.schema
        length = sc.longueur

        # dual carriageways: never merged across sections or sides, positions
        # along the middle line from the first to the last arc
        dual = [f"_dc_{x}" for x in ("id", "debut", "fin", "cote", "decalage")]
        if DUAL_COLUMN not in df:
            df[DUAL_COLUMN] = empty_dual_column(len(df))
        df[dual] = df[DUAL_COLUMN].struct.explode().set_axis(dual, axis=1)

        # time_vehicule_leger to group vitesse_moyenne_vl
        vitess_col = sc.vitesse_vl
        df[length] = df.geometry.length
        df["time_vl"] = df[length] / df[vitess_col]

        cols = ["id", "pos", "reversed"]
        # every arc gets an id, an arc out of any chain being its own chain
        df[cols] = pg.merge_chains(df, sc.source, sc.target)

        # reverse content
        df = self.reverse(df, "reversed")

        # sort and update id with masks
        df = df.sort_values(["id", "pos"]).reset_index(drop=True)
        unique_cols = sc.merge_unique_cols() + ["_dc_id", "_dc_cote"]
        unique_cols_no_na = sc.merge_unique_cols_no_na()
        df = subset_mergeid(df, unique_cols, unique_cols_no_na, "id", "pos")

        # linear positions, from 0 to 1 along the merged arc
        df["_debut"], df["_fin"] = self.linear_positions(df, "id", length)

        # convert to pyarrow table, as pandas groupby on pyarrow is very slow
        # merge_aggregation
        agg = sc.merge_aggregation()
        agg.extend([(length, "sum"), ("time_vl", "sum")])
        agg.extend([(x, "min") for x in sc.restriction_fields])
        agg.extend(
            [
                ("_dc_id", "first"),
                ("_dc_cote", "first"),
                ("_dc_debut", "min"),
                ("_dc_fin", "max"),
                ("_dc_decalage", "first"),
            ]
        )
        merged = merge_aggregate(df, "id", agg, skip_nulls=True)
        merged[DUAL_COLUMN] = pd.arrays.ArrowExtensionArray(
            pa.StructArray.from_arrays(
                [to_arrow(merged[x]) for x in dual],
                names=[x[4:] for x in dual],
                mask=to_arrow(merged["_dc_id"].isna()),
            ).cast(DUAL_TYPE)
        )
        merged = merged.drop(columns=dual)

        # update speed
        merged[vitess_col] = merged[length].div(merged["time_vl"]).round(0)
        merged[vitess_col] = merged[vitess_col].astype("int16[pyarrow]")
        del merged["time_vl"]

        # merge geometries
        geoms = gh.merge(df["geometry"], df["id"])
        merged = merged.set_geometry(geoms, crs=df.crs)

        # linear columns: one value for the arc, the details in the lineaire column
        rules = {}
        for col in sc.merge_linear:
            if df[col].dtype == "bool[pyarrow]" or df[col].dtype == "boolean":
                value = any_true(df, "id", col)
            else:
                value = longest_value(df, "id", col, length)
            merged[col] = value.reindex(merged.index)
            rules[col] = linear_rules(
                df,
                "id",
                [col],
                "_debut",
                "_fin",
                value_key=sc.rule_value,
                between_key=sc.rule_between,
            )

        # restrictions, the smallest value of each one
        fields = sc.restriction_fields
        restriction = pa.StructArray.from_arrays(
            [to_arrow(merged[x]) for x in fields],
            names=list(fields.values()),
            mask=to_arrow(merged[list(fields)].isna().all(axis=1)),
        )
        merged = merged.drop(columns=list(fields))
        merged[sc.restriction] = pd.arrays.ArrowExtensionArray(restriction)
        rules[sc.restriction] = linear_rules(
            df,
            "id",
            list(fields),
            "_debut",
            "_fin",
            names=list(fields.values()),
            value_key=sc.rule_value,
            between_key=sc.rule_between,
        )

        # bike lanes of each side, {type, sens}: the longest one
        for name, cols in sc.side_lanes().items():
            fields = list(cols.values())
            rows = longest_rows(df, "id", fields, length)
            lanes = df[fields].iloc[rows.to_numpy()].set_axis(rows.index)
            lanes = lanes.reindex(merged.index)
            merged = merged.drop(columns=[x for x in fields if x in merged.columns])
            merged[name] = self.lane_struct(lanes, cols)
            rules[name] = linear_rules(
                df,
                "id",
                fields,
                "_debut",
                "_fin",
                names=list(cols),
                value_key=sc.rule_value,
                between_key=sc.rule_between,
            )

        lineaire = [align_arrow(x, merged.index) for x in rules.values()]
        mask = np.logical_and.reduce([x.is_null().to_numpy(False) for x in lineaire])
        merged[sc.lineaire] = pd.arrays.ArrowExtensionArray(
            pa.StructArray.from_arrays(lineaire, names=list(rules), mask=pa.array(mask))
        )

        # BDTopo arcs of each arc, with their positions
        troncons = row_lists(
            df, "id", {"cleabs": "cleabs"}, "_debut", "_fin", sc.rule_between
        )
        merged[sc.troncons] = pd.arrays.ArrowExtensionArray(
            align_arrow(troncons, merged.index)
        )

        # addresses of each side: BAN street id and numbers of the numbered arcs
        for name, cols in sc.adresse.items():
            ban, debut, fin = cols["identifiant_voie_ban"], cols["debut"], cols["fin"]
            numbered = df[[debut, fin]].notna().any(axis=1).to_numpy()
            numbers = row_lists(
                df.loc[numbered],
                "id",
                {"debut": debut, "fin": fin},
                "_debut",
                "_fin",
                between_key=sc.rule_between,
            )
            numbers = align_arrow(numbers, merged.index)
            adresse = pa.StructArray.from_arrays(
                [to_arrow(merged[ban]), numbers],
                names=["identifiant_voie_ban", sc.adresse_numbers],
                mask=pa.array(merged[ban].isna().to_numpy() & numbers.is_null()),
            )
            merged = merged.drop(columns=[ban])
            merged[name] = pd.arrays.ArrowExtensionArray(adresse)

        return merged

    @staticmethod
    def linear_positions(
        df: pd.DataFrame, id: str, length: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Start and end positions of the rows along their arc, from 0 to 1, rows
        sorted by id and position. The first row starts at 0 and the last ends at 1
        exactly; the rows of an arc without length are on the whole arc"""
        groups = df.groupby(id, sort=False)[length]
        total = groups.transform("sum").to_numpy(dtype="float64")
        cum = groups.cumsum().to_numpy(dtype="float64")
        ids = df[id].to_numpy()
        first = np.append(True, ids[1:] != ids[:-1])
        last = np.append(ids[1:] != ids[:-1], True)
        with np.errstate(divide="ignore", invalid="ignore"):
            fin = np.where(total > 0, cum / total, 1.0)
        fin[last] = 1.0
        # a row starts exactly where the previous one ends
        debut = np.roll(fin, 1)
        debut[first] = 0.0
        # an arc without length: every row on the whole arc
        debut[total <= 0] = 0.0
        return debut, fin

    @staticmethod
    def lane_struct(
        df: pd.DataFrame, cols: dict[str, str]
    ) -> pd.arrays.ArrowExtensionArray:
        """Struct array of the bike lanes of a side, from its columns {field: column},
        Na without lane type"""
        first = next(iter(cols.values()))
        return pd.arrays.ArrowExtensionArray(
            pa.StructArray.from_arrays(
                [to_arrow(df[x]) for x in cols.values()],
                names=list(cols),
                mask=to_arrow(df[first].isna()),
            )
        )

    def single_troncons(self, df: pd.DataFrame) -> pd.arrays.ArrowExtensionArray:
        """The troncons column of arcs that are not merged: their own cleabs on
        the whole arc"""
        data = pd.DataFrame(
            {
                "id": np.arange(len(df)),
                "cleabs": df["cleabs"].to_numpy(),
                "debut": 0.0,
                "fin": 1.0,
            }
        )
        res = row_lists(
            data, "id", {"cleabs": "cleabs"}, "debut", "fin", self.schema.rule_between
        )
        return pd.arrays.ArrowExtensionArray(to_arrow(res))

    def compact_troncons(self, df: pd.DataFrame) -> pd.arrays.ArrowExtensionArray:
        """The troncons column, NA for the arcs made of their own cleabs on the
        whole arc: only the arcs of several or partial BD TOPO arcs keep it"""
        troncons = to_arrow(df[self.schema.troncons].array)
        if isinstance(troncons, pa.ChunkedArray):
            troncons = troncons.combine_chunks()
        one = pc.equal(pc.list_value_length(troncons), 1)
        first = pc.list_element(pc.list_slice(troncons, 0, 1), 0)
        entre = pc.struct_field(first, "entre")
        whole = pc.and_(
            pc.less_equal(pc.list_element(entre, 0), 1e-9),
            pc.greater_equal(pc.list_element(entre, 1), 1 - 1e-9),
        )
        cleabs = to_arrow(df["cleabs"].array)
        if isinstance(cleabs, pa.ChunkedArray):
            cleabs = cleabs.combine_chunks()
        own = pc.equal(pc.struct_field(first, "cleabs"), cleabs)
        single = pc.fill_null(pc.and_(one, pc.and_(whole, own)), False)
        return pd.arrays.ArrowExtensionArray(
            pc.if_else(single, pa.scalar(None, troncons.type), troncons)
        )

    def bike_lanes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace the bike lane columns of each side by a struct column {type,
        sens}"""
        df = df.copy()
        for name, cols in self.schema.side_lanes().items():
            struct = self.lane_struct(df, cols)
            df = df.drop(columns=list(cols.values()))
            df[name] = struct
        return df

    def reverse(self, df: pd.DataFrame, reverse_col: str) -> pd.DataFrame:
        """Reverse a dataframe with geometry and direction columns"""

        dir_cols = [c for c in self.schema.reverse_booleans() if c in df]
        # copy, to leave the schema's dict unchanged
        mapper = dict(self.schema.reverse_gauche_droite)
        mapper[self.schema.source] = self.schema.target
        mapper[self.schema.target] = self.schema.source

        rev = df.loc[df[reverse_col]].copy()

        # reverse geometry
        rev[df.geometry.name] = rev[df.geometry.name].reverse()

        # reverse direction columns
        for col in dir_cols:
            rev[col] = ~rev[col]

        # reverse by remapping column names
        rev = rev.rename(columns=mapper)

        df.loc[df[reverse_col], :] = rev
        return df

    # ----------------------------------------------------------------------------------
    # finalize values

    def rename_values(self) -> None:
        """Rename values in columns based on schema"""
        rename = self.schema.rename_values
        for col, mapper in column_subset(self.data.columns, rename):
            self.data[col] = map_dict(self.data[col], mapper)
