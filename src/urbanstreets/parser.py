import logging
import time
from pathlib import Path

import geopandas as gpd
import listandstruct as las
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyogrio
import shapely
import stringhelpers as sh
from pandas.api.types import is_string_dtype

from urbanstreets.base import BDTopoData
from urbanstreets.provenance import parser_provenance
from urbanstreets.railways import STATION_DISTANCE, TEXT, cut_at_stations, is_railway
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import (
    PARK,
    PARK_NAME,
    PLACE_NAME,
    SQUARE,
    SYMBOL,
    column_subset,
    to_geoparquet_safe,
)

# layers that bound a street, with their filter beyond the shared one; trams and
# metros on the ground run inside streets and are not obstacles
OBSTACLE_LAYERS = {
    "batiment": "construction_legere = 0",
    "troncon_de_voie_ferree": (
        "position_par_rapport_au_sol = '0' AND nature NOT IN ('Tramway', 'Métro')"
    ),
    "surface_hydrographique": "position_par_rapport_au_sol = '0'",
    "limite_terre_mer": None,
}
BUILDING_COLUMNS = ["origine_du_batiment", "precision_planimetrique", "hauteur"]


# BD TOPO writes -1000 where an altitude is unknown
NO_ALTITUDE = -999.0


class BDTopoParser(BDTopoData):
    """Read the roads of a BD TOPO geopackage, the first step of a network.

    The ``troncon_de_route`` and ``troncon_de_voie_ferree`` layers are read, their
    values are cleaned and the topology is built (``source`` and ``target`` node
    ids). The railways are cut at the stations, and never joined to the roads. The
    result stays in
    memory, for BDTopoFilter; to_parquet saves it to a cache folder.

    Parameters
    ----------
    path : str
        The BD TOPO geopackage.
    schema : BDTopoRouteSchema
        Names and values of the columns.
    tolerance : int, default 0
        Maximum distance between two line ends to join them in the topology.
    rural : bool, default False
        Keep the non urban chemins, sentiers and escaliers without an address
        name.
    metadata : bool, default False
        Add the metadata columns: dates, sources, acquisition methods and
        precisions, ``fictif``.
    station_distance : float, default 30
        Farthest station of the railways that it cuts, in metres.

    Attributes
    ----------
    data : geopandas.GeoDataFrame
        The parsed roads, one row per BD TOPO arc.
    provenance : dict
        Source and parameters, see provenancehelpers.

    See Also
    --------
    BDTopoFilter : the next step.

    Notes
    -----
    The steps are described in :doc:`/steps`. Each step logs the arcs it reads
    and the values it changes to the ``urbanstreets.parser`` logger, at the INFO
    level, see report.
    """

    logger = logging.getLogger(__name__)

    def __init__(
        self,
        path: str,
        schema: BDTopoRouteSchema,
        tolerance: int = 0,
        rural: bool = False,
        metadata: bool = False,
        station_distance: float = STATION_DISTANCE,
    ):
        start = time.perf_counter()
        self.path = path
        self.schema = schema
        self.provenance = parser_provenance(
            path,
            schema,
            {
                "tolerance": tolerance,
                "rural": rural,
                "metadata": metadata,
                "station_distance": station_distance,
            },
        )

        # Load routes from bdtopo
        self.data = self._roads_from_gpkg(rural, metadata)
        self.data = self._add_railways(self.data, station_distance)
        self.unknown_altitudes()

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

    def buildings(
        self,
        bbox: tuple | None = None,
        min_area: float = 20.0,
        columns: list[str] | None = None,
    ) -> gpd.GeoDataFrame:
        """Buildings of the geopackage, without the light constructions.

        Only the buildings, their geometry and a few columns are read, with the
        spatial index of the geopackage: the fastest way to the built layer of
        the facades (Streets.facade_lines, add_islands).

        Parameters
        ----------
        bbox : tuple, optional
            (xmin, ymin, xmax, ymax) in the CRS of the geopackage, to read a part
            of it only.
        min_area : float, default 20
            Smaller buildings (kiosks, shelters) belong to the public space and
            are left out, in m².
        columns : list of str, optional
            Columns of the layer to read, ``origine_du_batiment``,
            ``precision_planimetrique`` and ``hauteur`` by default. ``[]`` for
            the geometry alone, enough for add_islands.

        Returns
        -------
        geopandas.GeoDataFrame
            ``type_obstacle`` (``"batiment"``), the columns and the 2D
            ``geometry``.
        """
        columns = BUILDING_COLUMNS if columns is None else list(columns)
        data = self._read_layer("batiment", columns, bbox)
        data = data[shapely.area(data.geometry.to_numpy()) >= min_area]
        return data.reset_index(drop=True)

    def _read_layer(
        self, layer: str, columns: list[str], bbox: tuple | None
    ) -> gpd.GeoDataFrame:
        """Objects of an obstacle layer: type_obstacle, the columns and the 2D
        geometry"""
        where = OBSTACLE_LAYERS[layer]
        filters = [where] if where else []
        # the coast has no state
        if layer != "limite_terre_mer":
            filters.append(self.schema.shared_query)
        # raw arrays: no intermediate frame, 2D as soon as read
        meta, _, geometry, values = pyogrio.raw.read(
            self.path,
            layer=layer,
            columns=columns,
            where=" AND ".join(filters) or None,
            bbox=bbox,
            force_2d=True,
        )
        data = {"type_obstacle": pd.Series(layer, index=range(len(geometry)))}
        found = dict(zip(meta["fields"], values, strict=True))
        data |= {name: found[name] for name in columns}
        return gpd.GeoDataFrame(
            data, geometry=shapely.from_wkb(geometry), crs=meta["crs"]
        )

    def obstacles(
        self, bbox: tuple | None = None, min_building_area: float = 20.0
    ) -> gpd.GeoDataFrame:
        """Objects of the geopackage that bound the streets.

        Buildings (without light constructions), railways on the ground
        (without trams and metros), water surfaces on the ground and the coast.

        Parameters
        ----------
        bbox : tuple, optional
            (xmin, ymin, xmax, ymax) in the CRS of the geopackage, to read a part
            of it only.
        min_building_area : float, default 20
            Smaller buildings (kiosks, shelters) belong to the public space and
            are left out, in m².

        Returns
        -------
        geopandas.GeoDataFrame
            ``type_obstacle`` (the layer), ``origine_du_batiment``,
            ``precision_planimetrique``, ``hauteur`` (buildings) and the 2D
            ``geometry``.

        See Also
        --------
        buildings : the buildings alone.
        """
        start = time.perf_counter()
        frames = []
        for layer in OBSTACLE_LAYERS:
            if layer == "batiment":
                frame = self.buildings(bbox, min_building_area)
            else:
                frame = self._read_layer(layer, [], bbox)
            frames.append(frame)
            self.logger.info("obstacles: %d rows of %s", len(frame), layer)
        data = pd.concat(frames, ignore_index=True)
        self.logger.info("obstacles: read in %.1f s", time.perf_counter() - start)
        return data[["type_obstacle", *BUILDING_COLUMNS, "geometry"]]

    def public_spaces(
        self, bbox: tuple | None = None, min_area: float = 0.0
    ) -> gpd.GeoDataFrame:
        """Squares and parks drawn as polygons in the geopackage.

        The "Espace public" areas named as a square (place, square, esplanade,
        parvis, cours), and the gardens and parks, that stop the squares. Many
        squares are only drawn as a symbolic 25 m² polygon, or not at all: see
        also Streets.right_of_way, which uses the street names.

        Parameters
        ----------
        bbox : tuple, optional
            (xmin, ymin, xmax, ymax) in the CRS of the geopackage, to read a part
            of it only.
        min_area : float, default 0
            Smaller polygons are left out, in m². The symbolic ones, under 100 m²,
            are only starting points of the squares of Streets.right_of_way.

        Returns
        -------
        geopandas.GeoDataFrame
            ``toponyme``, ``type_espace`` (``"Place"`` or ``"Parc"``) and the 2D
            ``geometry``. The parks have a real outline, of 100 m² or more.
        """
        data = gpd.read_file(
            self.path,
            layer="zone_d_activite_ou_d_interet",
            engine="pyogrio",
            columns=["toponyme"],
            where=f"nature = 'Espace public' AND {self.schema.shared_query}",
            bbox=bbox,
        )
        names = data["toponyme"].astype("string")
        square, park = (
            names.str.match(x, case=False).fillna(False).to_numpy(bool)
            for x in (PLACE_NAME, PARK_NAME)
        )
        area = data.area.to_numpy()
        park &= area >= SYMBOL
        data["type_espace"] = pd.array(
            np.where(park, PARK, SQUARE), dtype="string[pyarrow]"
        )
        data = data[(square | park) & (area > min_area)].reset_index(drop=True)
        data = data.set_geometry(shapely.force_2d(data.geometry.array), crs=data.crs)
        count = data["type_espace"].eq(PARK).sum()
        self.logger.info(
            "public spaces: %d squares, %d parks", len(data) - count, count
        )
        return data[["toponyme", "type_espace", "geometry"]]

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

    def _add_railways(
        self, roads: gpd.GeoDataFrame, station_distance: float
    ) -> gpd.GeoDataFrame:
        """The roads, then the railways in service, cut at the stations, with the
        columns of the roads that exist for them"""
        sc = self.schema
        stations = list(sc.gare)
        try:
            fields = pyogrio.read_info(self.path, layer=sc.rail_layer)["fields"]
        except pyogrio.errors.DataLayerError:
            self.logger.info("railways: no layer %s", sc.rail_layer)
            return roads.assign(
                **{x: pd.array([pd.NA] * len(roads), TEXT) for x in stations}
            )

        def among(natures):
            return " AND nature IN ({})".format(", ".join(f"'{x}'" for x in natures))

        columns = [x for x in roads.columns if x in fields]
        rail = self._read_gpkg(
            layer=sc.rail_layer,
            columns=[*columns, "cpx_toponyme"],
            where=among(sc.rail_natures),
            use_arrow=True,
        )
        count = len(rail)
        # the numbers of cleabs are unique among all the layers
        rail["cleabs"] = rail["cleabs"].str.slice(start=len("TRONFERR"))
        # as the collaborative names of the roads, see fix_names
        name = rail.pop("cpx_toponyme")
        rail["nom_collaboratif_gauche"] = rail["nom_collaboratif_droite"] = name

        zones = self._read_gpkg(
            layer=sc.station_layer,
            columns=["nature", "toponyme"],
            where=among(sc.station_natures),
        )
        # a station without name is named by its nature
        zones["gare"] = zones["toponyme"].fillna(zones["nature"])
        zones["kind"] = zones["nature"].map(sc.station_natures)
        zones = zones.explode("kind", ignore_index=True)
        kinds = rail["nature"].to_numpy(object)
        rail = cut_at_stations(rail, kinds, zones, station_distance)
        ends = rail[stations].notna().to_numpy().sum()
        self.logger.info(
            "railways: %d arcs, cut into %d at the stations, %d ends at a station",
            count,
            len(rail),
            ends,
        )
        # the types of the roads
        types = {x: t for x, t in roads.dtypes.items() if t != "geometry"}
        rail = rail.reindex(columns=[*roads.columns, *stations]).astype(types)
        return pd.concat([roads, rail], ignore_index=True)

    def restricted_geoms(self, min_area: int = 10000) -> gpd.GeoSeries:
        """Zones where walk is restricted on the paths, read from the geopackage.

        Parameters
        ----------
        min_area : int, default 10000
            Minimum area of a zone, in square meters.

        Returns
        -------
        geopandas.GeoSeries
        """

        res = [
            self._read_gpkg(layer, ["geometry"], where)
            for layer, where in self.schema.restricted_query.items()
        ]

        res = pd.concat(res, ignore_index=True)["geometry"]
        return res.loc[res.area >= min_area]

    def no_access_geoms(self, min_area: int = 10000) -> gpd.GeoSeries:
        """Zones where walk is closed on the paths, read from the geopackage.

        Parameters
        ----------
        min_area : int, default 10000
            Minimum area of a zone, in square meters.

        Returns
        -------
        geopandas.GeoSeries
        """

        res = [
            self._read_gpkg(layer, ["geometry"], where)
            for layer, where in self.schema.acces_query.items()
        ]

        res = pd.concat(res, ignore_index=True)["geometry"]
        return res.loc[res.area >= min_area]

    # ----------------------------------------------------------------------------------
    # Save files to parquet
    def to_parquet(self, path: str | Path, compression: str = "snappy") -> None:
        """Save the parsed roads and the access zones to a cache folder.

        The cache is optional: BDTopoFilter also takes the parser itself. It
        serves to look at the parsed data, or to filter again without the
        geopackage.

        Parameters
        ----------
        path : str or pathlib.Path
            The folder, created if needed.
        compression : str, default "snappy"
            Parquet compression.

        Raises
        ------
        TypeError
            If path is not a str or a Path.
        """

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

    def unknown_altitudes(self) -> None:
        """Altitudes of -1000 are unknown ones ("Pas de Z"): made missing, so
        that the slopes and the merges do not read them as heights."""
        geoms = np.array(self.data.geometry.array, dtype=object)
        coords = shapely.get_coordinates(geoms, include_z=True)
        unknown = coords[:, 2] <= NO_ALTITUDE
        if unknown.any():
            coords[unknown, 2] = np.nan
            self.data[self.data.geometry.name] = gpd.GeoSeries(
                shapely.set_coordinates(geoms, coords),
                index=self.data.index,
                crs=self.data.crs,
            )
        self.logger.info("unknown_altitudes: %d vertices", int(unknown.sum()))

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
        """Set topology columns. The railways get nodes of their own: a tram that
        ends on a road is not joined to it"""
        _s, _t = self.schema.source, self.schema.target
        geom = self.data.geometry
        rail = is_railway(self.data, self.schema)
        _s_df, _t_df = pg.topology(geom[~rail], tolerance=tolerance)
        if rail.any():
            first = max(_s_df.max(), _t_df.max()) + 1 if (~rail).any() else 0
            ends = pg.topology(geom[rail], tolerance=tolerance)
            _s_df = pd.concat([_s_df, ends[0] + first]).reindex(self.data.index)
            _t_df = pd.concat([_t_df, ends[1] + first]).reindex(self.data.index)
        self.data.loc[:, _s] = _s_df.astype("int64[pyarrow]")
        self.data.loc[:, _t] = _t_df.astype("int64[pyarrow]")
        nodes = pd.concat([self.data[_s], self.data[_t]]).nunique()
        self.logger.info("set_topology: %d nodes, tolerance %s", nodes, tolerance)
