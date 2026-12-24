import logging
import time
from pathlib import Path

import geopandas as gpd
import listandstruct as las
import pandas as pd
import pandasgraph as pg
import pyogrio
import stringhelpers as sh
from pandas.api.types import is_string_dtype

from urbanstreets.base import BDTopoData
from urbanstreets.provenance import parser_provenance
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import column_subset, to_geoparquet_safe


class BDTopoParser(BDTopoData):
    """
    Parse a bdtopo Geopackage file based on a BDTopoRouteSchema into a dataframe.

    Filters :
        - keep only roads in service, drop dfci tracks
        - if rural is False : drop chemins, sentiers and escaliers that are not urban
          and have no address name
        - if metadata is True, add columns :
            - dates
            - methode_d_acquisition and precision
            - fictif
            - source

    Transformations :
        - convert cleabs to integers by removing the prefix
        - convert lists in text (such as itineraire_autre) to lists of integers
        - single street name, from address names or collaborative names
        - speed from vitesse_moyenne_vl, or vitesse_collaborative if missing
        - commune of the arcs without one on either side, from the commune layer
        - empty strings and schema empty values to Na
        - boolean columns based on schema values
        - rename some BDTopo columns (schema.parser_rename): acces_vehicule_leger to
          acces_vl, insee_commune_gauche and droite to commune_gauche and droite
        - add topology with source and target columns, based on a tolerance distance

    Each step logs the arcs it reads and the values it changes to the
    urbanstreets.parser logger, at the INFO level (see urbanstreets.report).
    """

    logger = logging.getLogger(__name__)

    def __init__(
        self,
        path: str,
        schema: BDTopoRouteSchema,
        tolerance: int = 0,
        rural: bool = False,
        metadata: bool = False,
    ):
        """Init from a path and a schema object

        Arguments :
            - path : path to file of geopackage
            - schema : a BDTopoRouteSchema object
            - tolerance : max distance between two linestring ends for topology
            - rural : keep the non urban chemins, sentiers and escaliers without
              address name, default False
            - metadata : add metadata columns, default False

        Results :
            - self.data : a GeoDataFrame with the parsed data with some differences
              from bdtopo :
                - single street name, integrating collaborative name if needed and
                  concatenating both sides if different
                - boolean columns for road types and amenities
                - vehicle speed from vitesse_moyenne_vl, or vitesse_collaborative if
                  missing
                - topology with source and target columns
                - empty strings and schema empty values replaced by pd.NA
        """

        start = time.perf_counter()
        self.path = path
        self.schema = schema
        self.provenance = parser_provenance(
            path,
            schema,
            {"tolerance": tolerance, "rural": rural, "metadata": metadata},
        )

        # Load routes from bdtopo
        self.data = self._roads_from_gpkg(rural, metadata)

        # Convert values
        self.fill_communes()
        self.copy_vitesse()
        self.fix_names()

        self.empty_strings_to_na()
        self.convert_string_list()
        self.set_booleans()
        self.map_to_na()
        self.recast()
        self.data = self.data.rename(columns=self.schema.parser_rename)

        # Topology
        self.set_topology(tolerance)

        self.data = self.data.reset_index(drop=True)
        self.update_dataframe_attrs()
        self.logger.info(
            "BDTopoParser: %d arcs in %.1f s",
            len(self.data),
            time.perf_counter() - start,
        )

    def _read_gpkg(self, layer, columns, where, use_arrow=False):
        if use_arrow:
            return gpd.read_file(
                self.path,
                layer=layer,
                engine="pyogrio",
                use_arrow=True,
                arrow_to_pandas_kwargs={
                    "types_mapper": pd.ArrowDtype,
                    "date_as_object": False,
                },
                columns=columns,
                where=self.schema.shared_query + where,
                datetime_as_string=True,
            )

        return gpd.read_file(
            self.path,
            layer=layer,
            engine="pyogrio",
            columns=columns,
            where=self.schema.shared_query + where,
            datetime_as_string=True,
        )

    def _roads_from_gpkg(
        self, rural: bool, metadata: bool, prefix: str = "TRONROUT"
    ) -> gpd.GeoDataFrame:
        """Parse Geopackage into streets"""

        # new list: += would extend the schema's own list
        cols = list(self.schema.columns)
        if metadata:
            cols += self.schema.metadata_columns

        filter = self.schema.route_dfci_query

        if not rural:
            filter += self.schema.route_rural_query

        gdf = self._read_gpkg(
            layer=self.schema.route_layer,
            columns=cols,
            where=filter,
            use_arrow=True,
        )

        if self.logger.isEnabledFor(logging.INFO):
            # counting the arcs of the layer takes about a second on a region
            total = pyogrio.read_info(self.path, layer=self.schema.route_layer)
            kept = "in service, without DFCI tracks"
            if not rural:
                kept += ", without the non urban paths without address name"
            self.logger.info(
                "read: %d arcs of the %d of the layer %s (%s)",
                len(gdf),
                total["features"],
                self.schema.route_layer,
                kept,
            )

        # remove pref from cleabs
        gdf["cleabs"] = (
            gdf["cleabs"].str.slice(start=len(prefix)).astype("int64[pyarrow]")
        )

        return gdf

    def restricted_geoms(self, min_area: int = 10000) -> gpd.GeoSeries:
        """Return geometries within which access is restricted"""

        res = [
            self._read_gpkg(layer, ["geometry"], where)
            for layer, where in self.schema.restricted_query.items()
        ]

        res = pd.concat(res, ignore_index=True)["geometry"]
        return res.loc[res.area >= min_area]

    def no_access_geoms(self, min_area: int = 10000) -> gpd.GeoSeries:
        """Return geometries within which walk is forbidden"""

        res = [
            self._read_gpkg(layer, ["geometry"], where)
            for layer, where in self.schema.acces_query.items()
        ]

        res = pd.concat(res, ignore_index=True)["geometry"]
        return res.loc[res.area >= min_area]

    # ----------------------------------------------------------------------------------
    # Save files to parquet
    def to_parquet(self, path: str | Path, compression: str = "snappy") -> None:
        """Save to parquet files in the path folder, created if needed : routes,
        restricted, no_access"""

        if isinstance(path, str):
            _path = Path(path)
        elif isinstance(path, Path):
            _path = path
        else:
            raise TypeError("path must be a str or Path")
        _path.mkdir(parents=True, exist_ok=True)

        _filepath = _path / self.schema.parser_file
        to_geoparquet_safe(self.data, _filepath, compression)

        restricted = self.restricted_geoms().to_frame("geometry")
        _filepath = _path / self.schema.restricted_file
        to_geoparquet_safe(restricted, _filepath, compression)

        no_access = self.no_access_geoms().to_frame("geometry")
        _filepath = _path / self.schema.no_acces_file
        to_geoparquet_safe(no_access, _filepath, compression)

    # ----------------------------------------------------------------------------------
    # Data cleaning functions

    def recast(self) -> None:
        """Recast a column to a new type"""
        recast_dict = self.schema.recast

        for col, newtype in column_subset(self.data.columns, recast_dict):
            if newtype != "date":
                self.data[col] = self.data[col].astype(newtype)
            else:
                self.data[col] = self.parse_dates(self.data[col])

    def parse_dates(self, df: pd.Series, format="%Y-%m-%d") -> pd.Series:
        """Dates without time, as pyarrow timestamps in microseconds, the type read
        from the cache. The geopackage gives text for the date and time fields
        (datetime_as_string), and dates for the date fields"""
        if is_string_dtype(df):
            df = pd.to_datetime(df.str.slice(0, 10), format=format, errors="coerce")
        return df.astype("timestamp[us][pyarrow]")

    def convert_string_list(self) -> None:
        """Convert a large string with separator to a list of ints by removing prefix"""

        str_dict = self.schema.str_list
        for col, value in column_subset(self.data.columns, str_dict):
            prefix = value["prefix"]
            dtype = value["dtype"]
            sep = value["sep"]

            res = self.data[col].copy()

            # work on non empty rows
            text = res.loc[res.notna()].copy()
            index = text.index

            # split and explode lists
            text = text.str.split(sep).explode()
            text = text.str.slice(start=len(prefix)).astype(dtype)

            # pack in lists
            text = las.list_array(text, ids=text.index)
            text.index = index
            self.data[col] = text.reindex_like(res)

    def empty_strings_to_na(self) -> None:
        """Replace empty or space filled string by na"""
        cols = self.data.columns
        total = 0
        for col in (x for x in cols if is_string_dtype(self.data[x])):
            mask = self.is_empty_string(self.data[col]).fillna(False)
            n = int(mask.sum())
            if n:
                self.logger.debug("empty_strings_to_na: %s, %d values", col, n)
                total += n
            self.data.loc[mask, col] = pd.NA
        self.logger.info("empty_strings_to_na: %d empty strings set to NA", total)

    @staticmethod
    def is_empty_string(df: pd.Series) -> pd.Series:
        """Returns a boolean string for Na, 0 length or purely space values"""
        is_empty = df == ""
        is_space = df.str.isspace()
        return is_empty | is_space

    def fill_communes(self) -> None:
        """Set the commune of the arcs without one on either side to the commune
        that contains the middle of the arc, from the commune layer. Arcs whose
        middle is in no commune (sea, out of France) keep no commune. Arcs with a
        commune on one side only are unchanged."""

        cols = ["insee_commune_gauche", "insee_commune_droite"]
        missing = pd.Series(True, index=self.data.index)
        for col in cols:
            missing &= self.data[col].isna() | self.data[col].eq("").fillna(False)
        if not missing.any():
            self.logger.info("fill_communes: no arc without commune")
            return

        middle = self.data.geometry[missing].interpolate(0.5, normalized=True)
        communes = gpd.read_file(
            self.path,
            layer=self.schema.commune_layer,
            columns=[self.schema.commune_code],
            bbox=tuple(middle.total_bounds),
            engine="pyogrio",
        )
        found = gpd.sjoin(
            middle.to_frame("geometry"), communes, predicate="within", how="inner"
        )
        # a point on the border of two communes: the first one
        code = found.loc[~found.index.duplicated(), self.schema.commune_code]
        for col in cols:
            self.data.loc[code.index, col] = code
        self.logger.info(
            "fill_communes: %d arcs without commune on either side, %d get the "
            "commune of their middle",
            int(missing.sum()),
            len(code),
        )

    def copy_vitesse(self) -> None:
        """Copy vitesse collaborative to vitesse_moyenne_vl if na"""
        speed_col = self.schema.vitesse_vl
        colab_col = "vitesse_collaborative"
        mask = self.data[speed_col].isna()
        self.data.loc[mask, speed_col] = self.data[colab_col]
        self.logger.info(
            "copy_vitesse: %d car speeds from vitesse_collaborative",
            int((mask & self.data[colab_col].notna()).sum()),
        )

    def fix_names(
        self, concatenate: str | None = " / ", threshold: float = 0.75
    ) -> None:
        """Make left and right ban_names consistent, copy collaborative names if
        missing"""

        col_nom_g = "nom_voie_ban_gauche"
        col_nom_d = "nom_voie_ban_droite"
        col_id_g = "identifiant_voie_ban_gauche"
        col_id_d = "identifiant_voie_ban_droite"
        col_coll_g = "nom_collaboratif_gauche"
        col_coll_d = "nom_collaboratif_droite"

        mask_commune = (
            self.data["insee_commune_droite"] == self.data["insee_commune_gauche"]
        )
        counts = {}

        # left names exist, no right names and same commune
        mask = mask_commune & self.data[col_nom_d].isna()
        mask &= self.data[col_nom_g].notna()
        counts["right names from the left"] = int(mask.fillna(False).sum())
        self.data.loc[mask, col_nom_d] = self.data[col_nom_g]
        self.data.loc[mask, col_id_d] = self.data[col_id_g]

        # same in other direction
        mask = mask_commune & self.data[col_nom_g].isna()
        mask &= self.data[col_nom_d].notna()
        counts["left names from the right"] = int(mask.fillna(False).sum())
        self.data.loc[mask, col_nom_g] = self.data[col_nom_d]
        self.data.loc[mask, col_id_g] = self.data[col_id_d]

        # pick collaborative names if missing and if they are the same
        mask = self.data[col_nom_g].isna()
        mask &= self.data[col_nom_d].isna()
        mask &= self.data[col_coll_g] == self.data[col_coll_d]
        counts["collaborative names"] = int(mask.fillna(False).sum())
        self.data.loc[mask, col_nom_g] = self.data[col_coll_g]
        self.data.loc[mask, col_nom_d] = self.data[col_coll_d]

        # make name unique
        self.data[self.schema.nom_rue] = sh.concatenate_similar(
            self.data, col_nom_g, col_nom_d
        )
        counts["street names"] = int(self.data[self.schema.nom_rue].notna().sum())
        self.logger.info(
            "fix_names: %s", ", ".join(f"{v} {k}" for k, v in counts.items())
        )
        self.data = self.data.drop(
            columns=[
                col_nom_g,
                col_nom_d,
                "nom_collaboratif_gauche",
                "nom_collaboratif_droite",
            ]
        )

    def map_to_na(self):
        """Convert empty values of schema to pd.NA"""
        empty_dict = self.schema.map_na

        total = 0
        for col, value in column_subset(self.data.columns, empty_dict):
            if isinstance(value, list | set):
                mask = self.data[col].isin(value)
            else:
                mask = self.data[col] == value
            mask = mask.fillna(False)
            n = int(mask.sum())
            if n:
                self.logger.debug("map_to_na: %s, %d values", col, n)
                total += n

            self.data.loc[mask, col] = pd.NA
        self.logger.info("map_to_na: %d empty values of the schema set to NA", total)

    def set_booleans(self) -> None:
        """Create boolean columns based on schema, replace values by Na"""
        for bool_col, subset in self.schema.bool_columns.items():
            self.data[bool_col] = self.schema_mask(subset)

    # ----------------------------------------------------------------------------------
    # graph based functions

    def set_topology(self, tolerance: float) -> None:
        """Set topology columns"""
        _s, _t = self.schema.source, self.schema.target
        geom = self.data.geometry.name
        _s_df, _t_df = pg.topology(self.data[geom], tolerance=tolerance)
        self.data.loc[:, _s] = _s_df.astype("int64[pyarrow]")
        self.data.loc[:, _t] = _t_df.astype("int64[pyarrow]")
        nodes = pd.concat([self.data[_s], self.data[_t]]).nunique()
        self.logger.info("set_topology: %d nodes, tolerance %s", nodes, tolerance)
