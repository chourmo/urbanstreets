from pathlib import Path

import geopandas as gpd
from pandas.api.types import is_string_dtype
import listandstruct as las
import pandas as pd
import pandasgraph as pg
import stringhelpers as sh

from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import column_subset, to_geoparquet_safe


class BDTopoParser:
    """
    Parse a bdtopo Geopackage file based on a BDTopoRouteSchema into a dataframe.

    Filters :
        - drop dfci and not in service
        - if rural is False : drop streets with route type chemin, not urban and without an adress
        - if metadata is True, add columns :
            - dates
            - methode_d_acquisition and precision
            - fictif
            - source

    Transformations :
        - convert cleabs, itineraire_autre and lien_route_nommee to integers by removing the prefix
        - rename columns :
            - restriction
            - liens vers
            - matières dangeureuses
        - convert non accessible for vl route_empierrée and chemin to sentier
        - add topology with source and target columns, based on a tolerance distance
    """

    def __init__(
        self,
        path: str,
        schema: BDTopoRouteSchema,
        tolerance: int = 0,
        rural: bool = False,
        metadata: bool = False,
    ):
        """Init from a path and a schema object

        Attributes :
            - path : path to file of geopackage
            - schema : a BDTopoRouteSchema object
            - tolerance : max distance between two linestring ends for topology
            - rural : drop non urban chemins and sentiers, keep only urban roads, default False
            - metadata : add metadata columns, default False

        Results :
            - self.data : a GeoDataFrame with the parsed data with some differences from bdtopo :
                - single street name, integrating collaborative name if needed and concatenating both sides if different
                - boolean columns for direction, access and amenities
                - vehicle speed integrated from vitesse_collaborative if available, otherwise from vitesse_moyenne_vl
                - topology with source and target columns
                - replace empry strings or "sans object" to pd.NA
        """

        self.path = path
        self.schema = schema

        # Load routes from bdtopo
        self.data = self._roads_from_gpkg(rural, metadata)

        # Convert values
        self.copy_vitesse()
        self.fix_names()

        self.empty_strings_to_na()
        self.convert_string_list()
        self.set_booleans()
        self.map_to_na()
        self.recast()

        # Topology
        self.set_topology(tolerance)

        self.data = self.data.reset_index(drop=True)
        self.update_dataframe_attrs()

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
                where='etat_de_l_objet="En service"' + where,
                datetime_as_string=True,
            )

        return gpd.read_file(
            self.path,
            layer=layer,
            engine="pyogrio",
            columns=columns,
            where='etat_de_l_objet="En service"' + where,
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

        # remove pref from cleabs
        gdf["cleabs"] = (
            gdf["cleabs"].str.slice(start=len(prefix)).astype("int64[pyarrow]")
        )

        return gdf

    def update_dataframe_attrs(self):
        """Add attributes to dataframe"""
        attrs = self.schema.attrs()
        # add crs to attrs
        attrs["crs"] = self.data.crs.to_string() if self.data.crs else None
        self.data.attrs.update(attrs)

    def restricted_geoms(self, min_area: int = 10000) -> gpd.GeoSeries:
        """Return geometries within which access is resticted"""

        res = [
            self._read_gpkg(layer, ["geometry"], where)
            for layer, where in self.schema.restricted_query.items()
        ]

        res = pd.concat(res, ignore_index=True)["geometry"]
        return res.loc[res.area >= min_area]

    def no_access_geoms(self, min_area: int = 10000) -> gpd.GeoSeries:
        """Return geometries within which wlak is forbidden"""

        res = [
            self._read_gpkg(layer, ["geometry"], where)
            for layer, where in self.schema.acces_query.items()
        ]

        res = pd.concat(res, ignore_index=True)["geometry"]
        return res.loc[res.area >= min_area]

    # --------------------------------------------------------------------------------------------------------------
    # Save files to parquet
    def to_parquet(self, path: str, compression: str = "snappy") -> None:
        """Save to parquet files : routes, restricted, no_access"""

        if isinstance(path, str):
            _path = Path(path)
        elif isinstance(path, Path):
            _path = path
        else:
            raise TypeError("path must be a str or Path")

        _filepath = _path / self.schema.parser_file
        to_geoparquet_safe(self.data, _filepath, compression)

        restricted = self.restricted_geoms().to_frame("geometry")
        _filepath = _path / self.schema.restricted_file
        to_geoparquet_safe(restricted, _filepath, compression)

        no_access = self.no_access_geoms().to_frame("geometry")
        _filepath = _path / self.schema.no_acces_file
        to_geoparquet_safe(no_access, _filepath, compression)

    # -------------------------------------------------------------------------------------------------------------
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
        dates = df.str.slice(0, 10)
        return pd.to_datetime(dates, format=format, errors="coerce")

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
        for col in (x for x in cols if is_string_dtype(self.data[x])):
            mask = self.is_empty_string(self.data[col])
            self.data.loc[mask, col] = pd.NA

    @staticmethod
    def is_empty_string(df: pd.Series) -> pd.Series:
        """Returns a boolean string for Na, 0 length or purely space values"""
        is_empty = df == ""
        is_space = df.str.isspace()
        return is_empty | is_space

    def copy_vitesse(self) -> None:
        """Copy vitesse collaborative to vitesse_moyenne_vl if na"""
        speed_col = self.schema.vitesse_vl
        colab_col = "vitesse_collaborative"
        mask = self.data[speed_col].isna()
        self.data.loc[mask, speed_col] = self.data[colab_col]

    def fix_names(
        self, concatenate: str | None = " / ", threshold: float = 0.75
    ) -> None:
        """Make left and right ban_names consistent, copy collaborative names if missing"""

        col_nom_g = "nom_voie_ban_gauche"
        col_nom_d = "nom_voie_ban_droite"
        col_id_g = "identifiant_voie_ban_gauche"
        col_id_d = "identifiant_voie_ban_droite"
        col_coll_g = "nom_collaboratif_gauche"
        col_coll_d = "nom_collaboratif_droite"

        mask_commune = (
            self.data["insee_commune_droite"] == self.data["insee_commune_gauche"]
        )

        # left names exist, no right names and same commune
        mask = mask_commune & self.data[col_nom_d].isna()
        mask &= self.data[col_nom_g].notna()
        self.data.loc[mask, col_nom_d] = self.data[col_nom_g]
        self.data.loc[mask, col_id_d] = self.data[col_id_g]

        # same in other direction
        mask = mask_commune & self.data[col_nom_g].isna()
        mask &= self.data[col_nom_d].notna()
        self.data.loc[mask, col_nom_g] = self.data[col_nom_d]
        self.data.loc[mask, col_id_g] = self.data[col_id_d]

        # pick collaborative names if missing and if they are the same
        mask = self.data[col_nom_g].isna()
        mask &= self.data[col_nom_d].isna()
        mask &= self.data[col_coll_g] == self.data[col_coll_d]
        self.data.loc[mask, col_nom_g] = self.data[col_coll_g]
        self.data.loc[mask, col_nom_d] = self.data[col_coll_d]

        # make name unique
        self.data[self.schema.nom_rue] = sh.concatenate_similar(
            self.data, col_nom_g, col_nom_d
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

        for col, value in column_subset(self.data.columns, empty_dict):
            if isinstance(value, list | set):
                mask = self.data[col].isin(value)
            else:
                mask = self.data[col] == value

            self.data.loc[mask, col] = pd.NA

    def set_booleans(self) -> None:
        """Create boolean columns based on schema, replace values by Na"""
        for bool_col, subset in self.schema.bool_columns.items():
            self.data[bool_col] = self.schema_mask(subset)

    def schema_mask(self, to_mask: dict | str) -> pd.Series:
        """Return a boolean mask based on schema dict"""
        if isinstance(to_mask, str):
            _d = getattr(self.schema, to_mask)
        elif isinstance(to_mask, dict):
            _d = to_mask
        else:
            raise TypeError("to_mask must be a string or a dict")

        mask = None
        for col, values in column_subset(self.data.columns, _d):
            if isinstance(values, str):
                new_mask = self.data[col] == values
            elif isinstance(values, list):
                new_mask = self.data[col].isin(values)
            if mask is None:
                mask = new_mask
            else:
                mask |= new_mask
        return mask.astype("boolean[pyarrow]")

    def is_unnamed(self):
        """Return a boolean mask if edge is unnamed (no name on left and right)"""
        return self.data[self.schema.nom_rue].isna()

    # -------------------------------------------------------------------------------------------------------------
    # graph based functions

    def graph(self, mask=None) -> pg.PandasGraph:
        """Create a graph, optionnaly on a a subset of data"""
        return pg.graph_with_mask(
            self.data, self.schema.source, self.schema.target, mask=mask
        )

    def set_topology(self, tolerance: float) -> None:
        """Set topology columns"""
        _s, _t = self.schema.source, self.schema.target
        geom = self.data.geometry.name
        _s_df, _t_df = pg.topology(self.data[geom], tolerance=tolerance)
        self.data.loc[:, _s] = _s_df.astype("int64[pyarrow]")
        self.data.loc[:, _t] = _t_df.astype("int64[pyarrow]")
