from pathlib import Path

import geometryhelpers as gh
import geopandas as gpd
import listandstruct as las
import pandas as pd
import pandasgraph as pg

from urbanstreets.base import BDTopoData
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import (
    column_subset,
    from_geoparquet_safe,
    map_dict,
    merge_aggregate,
    merge_linear_struct,
    merge_sided,
    subset_mergeid,
    to_geoparquet_safe,
)


class BDTopoFilter(BDTopoData):
    """
    Filter and simplify the streets parsed by BDTopoParser, read from its parquet cache.

    Filters, on the graph of streets :
        - drop unnamed loops that cars cannot use or that are not attached to another arc
        - keep only large enough connected components
        - drop short unnamed rural dead ends (Chemin, Sentier, Route empierrée)

    Transformations :
        - convert non accessible for vl route_empierrée and chemin to sentier
        - move some nature and restriction values to a nature_detaillee column
        - modify acces_vehicule_leger, acces_pieton to nullable boolean :
            - True if access, False if no access, Na restricted access
        - add acces_velo and acces_transit with same semantics as other acces
        - restrict walk access on sentiers within restricted and no-access zones
        - add boolean direction columns for cars, bus, bikes and walk :
            - True or False for one way along or against the geometry, Na if bidirectional
        - rename columns and values
        - merge continuous arcs with the same attributes, with linear positions
          for the values that change along a merged arc
    """

    def __init__(
        self,
        path: str,
        schema: BDTopoRouteSchema,
        components: int | None = 0,
        length: int | None = 1000,
        merge_arcs: bool = True,
    ):
        """Init from the cache folder of a BDTopoParser and a schema object

        Arguments :
            - path : folder where BDTopoParser.to_parquet saved its files
            - schema : a BDTopoRouteSchema object
            - components : minimum number of arcs in a connected component to keep,
              0 to keep only the largest component, None for no filter
            - length : unnamed rural dead ends shorter than length are dropped,
              None for no filter
            - merge_arcs : merge continuous arcs with the same attributes
        """

        if isinstance(path, str):
            self.cache_path = Path(path)
        elif isinstance(path, Path):
            self.cache_path = path
        else:
            raise TypeError("path must be a str or Path")

        # open file from from parser
        self.schema = schema
        self.crs = None
        self.data = self._geoparquet_from_cache("parser_file")
        self.crs = self.data.crs

        # graph based filtering
        self.drop_unnamed_loops()
        self.filter_components(components)
        self.drop_unnamed_deadends(length)

        # Reorganize data
        self.fix_nature_velo()
        self.fix_nature_accesvl()
        self.split_nature_detaillee()
        self.normalize_velo()

        # Change semantics of matières dangereuses to True if forbidden else None to match other restrictions
        col = "matieres_dangereuses_interdites"
        self.data.loc[~self.data[col], col] = pd.NA

        # Access columns
        self.set_vl_acces()
        self.fix_speed()
        self.fix_lanes()
        self.set_transit_acces()

        # restriction geometries for walk and bike access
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

        # merge continuous arcs
        if merge_arcs:
            self.data = self.merge_arcs()

        # merging makes new loops, and access is now known: drop again the
        # unnamed loops that cars cannot use
        self.drop_unnamed_loops(self.data[self.schema.acces_vl].eq(False))

        # add attributes to dataframe
        self.update_dataframe_attrs()

    def _geoparquet_from_cache(self, file: str) -> gpd.GeoDataFrame:
        """Read a parquet file and return a GeoDataFrame"""

        _file = self.schema.__getattribute__(file)
        _path = self.cache_path / _file

        return from_geoparquet_safe(_path, crs=self.crs)

    def to_parquet(self, path: str | Path, compression: str = "zstd") -> None:
        """Save the data to a parquet file, creating its folder if needed"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        to_geoparquet_safe(self.data, path, compression=compression)

    # -------------------------------------------------------------------------------------------------------------
    # data functions

    def fix_nature_velo(self) -> None:
        """Convert non vl_accessible routes with amenagement_velo to nature_restriction vélo"""
        mask_vl = self.data[self.schema.acces_vl] == self.schema.noacces
        rest_col = "nature_de_la_restriction"
        for col in self.schema.amgt_velo:
            self.data.loc[(mask_vl) & (self.data[col].notna()), rest_col] = self.data[
                col
            ]

    def fix_nature_accesvl(self) -> None:
        """Non VL accessible Chemin and Route_Empierrée and nature_detaille velo are converted to Sentier"""
        # convert route type to sentier if nature_detaille velo and acces Physiquement impossible
        mask_velo = self.schema_mask("nature_rest_velo")
        mask_route = self.data["nature"].isin(["Route empierrée", "Chemin"])
        mask_imp = self.data[self.schema.acces_vl] == self.schema.noacces
        self.data.loc[(mask_velo | mask_route) & mask_imp, "nature"] = "Sentier"

    def split_nature_detaillee(self) -> None:
        """Simplify nature and convert some values to nature_detaillee"""

        # extract detailed nature column
        for col, values in self.schema.to_nature_detaillee.items():
            self.data.loc[self.data[col].isin(values), self.schema.nature_detaillee] = (
                self.data[col]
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

        # set sens_amenagement to None if amenagement is None
        for amgt, dir in pairs:
            mask = res[amgt].isna()
            res.loc[mask, dir] = pd.NA

        # direction coherency :
        res.loc[
            (
                res["sens_amenagement_cyclable_gauche"].isin(
                    ["Sens direct", "Double sens"]
                )
            )
            & (res["sens_amenagement_cyclable_droit"] == "Sens direct"),
            "sens_amenagement_cyclable_gauche",
        ] = "Sens inverse"

        res.loc[
            (res["sens_amenagement_cyclable_gauche"] == "Sens inverse")
            & (
                res["sens_amenagement_cyclable_droit"].isin(
                    ["Sens inverse", "Double sens"]
                )
            ),
            "sens_amenagement_cyclable_droit",
        ] = "Sens direct"

        # set amenagement and sens to nature detaille cyclable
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

        # switch directions if right direction is False and left direction is True
        mask = ~res["sens_amenagement_cyclable_droit"]
        mask &= res["sens_amenagement_cyclable_gauche"]
        res.loc[mask, "sens_amenagement_cyclable_droit"] = True
        res.loc[mask, "sens_amenagement_cyclable_gauche"] = False

        # merge direction in amenagement : bidi if NA, contresens if True on left, False on right
        col, dir_col = (
            "amenagement_cyclable_droit",
            "sens_amenagement_cyclable_droit",
        )
        res.loc[res[dir_col].isna(), col] = res[col] + " bidi"
        res.loc[~res[dir_col], col] = res[col] + " contresens"

        col, dir_col = (
            "amenagement_cyclable_gauche",
            "sens_amenagement_cyclable_gauche",
        )
        res.loc[res[dir_col].isna(), col] = res[col] + " bidi"
        res.loc[res[dir_col], col] = res[col] + " contresens"

        bike_cols.remove(self.schema.nature_detaillee)
        self.data[bike_cols] = res[bike_cols]

    def set_vl_direction(self) -> None:
        """Add a boolean direction column for cars"""

        col = self.schema.dir_vl
        dir_col = self.schema.sens_circulation
        df = map_dict(self.data[dir_col], self.schema.direction_map)
        self.data[col] = df.astype("bool[pyarrow]")

    def set_bus_direction(self) -> None:
        """Add a boolean direction column for bus, combining car direction and bus lanes"""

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

        # if one direction is False and the other is True or one is NA, set bidirectional : pd.NA
        mask = (forward & ~reverse) | (~forward & reverse)
        mask |= (forward.isna()) | (reverse.isna())
        res.loc[mask] = pd.NA

        return res.astype("bool[pyarrow]")

    # -------------------------------------------------------------------------------------------------------------
    # access functions

    def set_vl_acces(self):
        """Simplify acces_vehicule_leger column to nullable boolean, enforce coherence on connected_components on restricted acces"""

        col = self.schema.acces_vl
        res = self.data[col].copy()
        res = map_dict(res, self.schema.access_map)

        # enforce other cases
        # no access on reserve_aux bus or nature in chemin, sentier, escalier or maritime
        mask = self.data.reserve_aux_bus.notna()
        mask |= self.schema_mask("no_access_vl")
        mask |= self.schema_mask("nature_rest_velo")
        res.loc[mask] = False
        self.data[col] = res

        # enforce coherence on connected_components on restricted acces
        mask = self.data["acces_vehicule_leger"]
        graph = self.graph(mask)
        comp = graph.components()
        comp = comp.loc[comp != comp.value_counts().index[0]]
        mask &= self.data[self.schema.source].isin(comp.index)

        self.data.loc[mask, col] = pd.NA

    def set_transit_acces(self):
        col = self.schema.acces_transit
        reserv_col = self.schema.reserve_bus

        self.data[col] = self.data[self.schema.acces_vl]
        mask = self.data[reserv_col].notna()
        self.data.loc[mask, col] = pd.NA

    def fix_speed(self, min_speed=10):
        """Fix vitesse_moyenne_vl column to be consistent with acces_vehicule_leger"""

        col = "vitesse_moyenne_vl"

        # if non accessible, set speed to NA
        mask = self.data[self.schema.acces_vl] == True
        mask |= self.data[self.schema.acces_vl].isna()
        self.data.loc[~mask, col] = pd.NA

        # if accessible, set minimum speed
        self.data.loc[mask & (self.data[col] < min_speed), col] = min_speed

    def fix_lanes(self):
        """Fix nombre_de_voies column to be consistent with acces_vehicule_leger,
        and update largeur_chausse to a minimum width per lane"""

        col = "nombre_de_voies"

        # if non accessible, set to NA. Restricted access (NA) counts as
        # accessible, as in fix_speed
        mask = self.data[self.schema.acces_vl].eq(False).fillna(False)
        self.data.loc[mask, col] = pd.NA

        # if accessible, set minimum to 1
        width_mask = (self.data[col] == 0).fillna(False) | self.data[col].isna()
        self.data.loc[(~mask) & (width_mask), col] = 1

        # fix largeur_chaussee
        width_col = "largeur_de_chaussee"
        min_width = self.schema.largeur_chaussee_mini
        self.data.loc[
            (self.data[col].notna())
            & (self.data[width_col] < self.data[col] * min_width),
            width_col,
        ] = self.data[col] * min_width

    def set_walk_acces(
        self,
        restricted: gpd.GeoSeries = None,
        no_access: gpd.GeoSeries = None,
    ):
        """Simplify acces_pieton column to nullable boolean, set to restricted or no_access within geometries"""

        col = self.schema.acces_pieton

        res = self.data[[col, "geometry"]].copy()
        res[col] = map_dict(res[col], self.schema.access_map)

        # default value True
        res[col] = res[col].fillna(True)

        # no walk access cases
        mask = self.data["type_autoroutier"] == True
        mask |= self.data[self.schema.nature_detaillee] == "Piste cyclable"
        mask |= self.data["nature"] == "Bac ou liaison maritime"
        mask |= self.data[self.schema.vitesse_vl] > 90
        res.loc[mask, col] = False

        # copy access restrictions from vl_access
        mask = self.data[self.schema.acces_vl].isna()
        res.loc[mask, col] = pd.NA

        # spatial selection on restricted and no_access
        mask_sentier = self.data["nature"] == "Sentier"
        if restricted is not None:
            mask = self.within_zones(res, restricted) & mask_sentier
            res.loc[mask, col] = pd.NA

        if no_access is not None:
            mask = self.within_zones(res, no_access) & mask_sentier
            res.loc[mask, col] = False

        self.data[col] = res[col]

    @staticmethod
    def within_zones(df: gpd.GeoDataFrame, zones: gpd.GeoSeries) -> pd.Series:
        """Boolean mask of the rows of df whose geometry is contained in one of the zones"""
        # the query returns pairs of (zone, row) positions
        _, rows = df.sindex.query(zones, predicate="contains")
        mask = pd.Series(False, index=df.index)
        mask.iloc[rows] = True
        return mask

    def set_bike_acces(self):
        """Add a new acces_velo column, True if access, False if no access, Na if restricted"""

        col = self.schema.acces_velo
        # copy walk_acces column
        self.data[col] = self.data[self.schema.acces_pieton]

        # set acces True to bike lanes
        mask = self.data[self.schema.amgt_velo].notna().any(axis=1)
        self.data.loc[mask, col] = True

    def unique_dir_for_no_acces(self):
        """If no access, then direction is set to bidirectional"""

        pairs = [
            (self.schema.acces_vl, self.schema.dir_vl),
            (self.schema.acces_velo, self.schema.dir_velo),
            (self.schema.acces_transit, self.schema.dir_transit),
            (self.schema.acces_pieton, self.schema.dir_pieton),
        ]

        for acces, dir in pairs:
            mask = self.data[acces] == False
            self.data.loc[mask, dir] = pd.NA

    # -------------------------------------------------------------------------------------------------------------
    # graph based functions

    def is_deadend(self, graph):
        """Return a boolean mask if edge is a deadend (on undirected graph)"""
        deadend = graph.degree()
        deadend = deadend.loc[deadend == 1]

        mask = self.data[self.schema.source].isin(deadend.index)
        return mask | self.data[self.schema.target].isin(deadend.index)

    def filter_components(self, comp_size: int | None):
        """Filter components by minimum number of arcs, 0 to keep only the largest component"""
        if comp_size is not None:
            graph = self.graph()
            self.data = pg.filter_components(
                self.data,
                self.schema.source,
                self.schema.target,
                graph=graph,
                # 0 keeps the largest component only
                min_size=comp_size or None,
            )

    def drop_unnamed_loops(self, no_car: pd.Series | None = None):
        """Drop unnamed loops (same source and target) that cars cannot use.

        An unnamed loop at the end of a road, such as a turning loop, often
        serves buildings: it is kept if cars can use it, even restricted to
        residents, and it is attached to another arc.

        Arguments:
            - no_car : boolean mask of arcs that cars cannot use. By default,
              BDTopo access value "Physiquement impossible", as in the
              parsed data
        """
        _s, _t = self.schema.source, self.schema.target

        loop = self.data[_s] == self.data[_t]
        if no_car is None:
            no_car = self.data[self.schema.acces_vl] == self.schema.noacces
        others = self.data.loc[~loop]
        attached = self.data[_s].isin(others[_s]) | self.data[_s].isin(others[_t])

        mask = loop & self.is_unnamed() & (no_car.fillna(False) | ~attached)
        self.data = self.data.loc[~mask]

    def drop_unnamed_deadends(self, threshold: float | None):
        """Drop dead-end branches of unnamed rural arcs (Chemin, Sentier, Route empierrée)
        whose total length is at most threshold.

        A branch starts at a dead end (node of degree 1) and follows unnamed rural arcs
        through nodes of degree 2. It stops at a junction, at another dead end, or
        before an arc that is named or not rural. A long track split in short arcs is
        kept, as its branch is longer than threshold.
        """
        if threshold is None:
            return

        _s, _t = self.schema.source, self.schema.target
        source = self.data[_s].to_numpy()
        target = self.data[_t].to_numpy()
        length = self.data.geometry.length.to_numpy()
        rural = self.data["nature"].isin(["Chemin", "Sentier", "Route empierrée"])
        candidate = (self.is_unnamed() & rural).fillna(False).to_numpy(dtype=bool)

        # arcs at each node, a loop counting twice, kept for nodes of degree 1 or 2
        ends = pd.DataFrame(
            {
                "node": pd.concat([self.data[_s], self.data[_t]], ignore_index=True),
                "arc": list(range(len(self.data))) * 2,
            }
        )
        degree = ends["node"].value_counts()
        ends = ends.loc[ends["node"].map(degree).le(2).to_numpy()]
        arcs_at = ends.groupby("node", sort=False)["arc"].agg(list).to_dict()

        to_drop = []
        for tip in degree.index[degree.to_numpy() == 1]:
            arc, node = arcs_at[tip][0], tip
            branch, total = [], 0.0
            while candidate[arc] and arc not in branch:
                branch.append(arc)
                total += length[arc]
                if total > threshold:
                    break
                node = target[arc] if source[arc] == node else source[arc]
                if degree[node] != 2:
                    break
                others = [a for a in arcs_at[node] if a != arc]
                if not others:
                    break
                arc = others[0]
            if branch and total <= threshold:
                to_drop.extend(branch)

        keep = pd.Series(True, index=self.data.index)
        keep.iloc[to_drop] = False
        self.data = self.data.loc[keep].copy()

    # -------------------------------------------------------------------------------------------------------------
    # merge linear arcs (no crossing, similar attributes, same direction)

    def merge_arcs(self) -> gpd.GeoDataFrame:

        df = self.data.reset_index(drop=True)

        # time_vehicule_leger to group vitesse_moyenne_vl
        vitess_col = self.schema.vitesse_vl
        df["length"] = df.geometry.length
        df["time_vl"] = df["length"] / df[vitess_col]

        cols = ["id", "pos", "reversed"]
        df[cols] = pg.merge_chains(df, self.schema.source, self.schema.target)
        df = self.fill_missing_mergeids(df, "id", "pos", "reversed")

        # reverse content
        df = self.reverse(df, "reversed")

        # sort and update id with masks
        df = df.sort_values(["id", "pos"]).reset_index(drop=True)
        unique_cols = self.schema.merge_unique_cols()
        unique_cols_no_na = self.schema.merge_unique_cols_no_na()
        df = subset_mergeid(df, unique_cols, unique_cols_no_na, "id", "pos")

        # add linear position
        _from = self.schema.pos_from
        _to = self.schema.pos_to
        df[[_from, _to]] = gh.linear_positions(df, "id", "length", True)

        # convert to pyarrow table, as pandas groupby on pyarrow is very slow
        # merge_aggregation
        agg = self.schema.merge_aggregation()
        agg.extend([("length", "sum"), ("time_vl", "sum")])
        merged = merge_aggregate(df, "id", agg, skip_nulls=True)

        # update speed
        merged[vitess_col] = merged["length"].div(merged["time_vl"]).round(0)
        merged[vitess_col] = merged[vitess_col].astype("int16[pyarrow]")
        del merged["time_vl"]

        # merge geometries
        geoms = gh.merge(df["geometry"], df["id"])
        merged = merged.set_geometry(geoms, crs=df.crs)

        # merge structs
        for col in self.schema.merge_to_struct:
            merged[col] = merge_linear_struct(
                df,
                "id",
                self.schema.pos_from,
                self.schema.pos_to,
                self.schema.struct_value,
                col,
                drop_booleans=True,
                drop_first_last_pos=True,
            )

        # merged lists
        for new, cols in self.schema.merge_restrictions.items():
            merged.loc[:, new] = las.struct_array(merged[cols]).values
            merged = merged.drop(columns=cols)

        # merge sided columns
        for new, cols in self.schema.merge_sided_cols.items():
            merged[new], to_drop = merge_sided(merged, cols)
            merged = merged.drop(columns=to_drop)

        return merged

    def reverse(self, df: pd.DataFrame, reverse_col: str) -> pd.DataFrame:
        """Reverse a dataframe with geometry and direction columns"""

        dir_cols = self.schema.reverse_booleans()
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

    @staticmethod
    def fill_missing_mergeids(df, id_col: str, pos_col: str, rev_col: str) -> None:
        """Fill missing mergeids with new ids"""

        _no_dup = df[id_col].isna().copy()
        _max = df[id_col].max() + 1
        df.loc[_no_dup, id_col] = range(_max, _max + _no_dup.sum())
        df.loc[_no_dup, pos_col] = 0
        df.loc[_no_dup, rev_col] = False
        return df

    # ------------------------------------------------------------------------------------------------
    # finalize values

    def rename_values(self) -> None:
        """Rename values in columns based on schema"""
        rename = self.schema.rename_values
        for col, mapper in column_subset(self.data.columns, rename):
            self.data[col] = map_dict(self.data[col], mapper)
