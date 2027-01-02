##utilities for urbanstreets

import json
from collections.abc import Generator

import geopandas as gpd
import listandstruct as ls
import numpy as np
import pandas as pd
import provenancehelpers as ph
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely

# sides of the streets in the tables of measures, and their name in the columns
SIDES = {1: "gauche", -1: "droite"}


def is_true(values: pd.Series) -> np.ndarray:
    """Mask of the true values, without the missing ones"""
    return values.eq(True).fillna(False).to_numpy(dtype=bool)


def is_false(values: pd.Series) -> np.ndarray:
    """Mask of the false values, without the missing ones"""
    return values.eq(False).fillna(False).to_numpy(dtype=bool)


def on_roundabout(data: pd.DataFrame) -> np.ndarray:
    """Flag of the arcs of the roundabouts"""
    if "nature_detaillee" not in data:
        return np.zeros(len(data), dtype=bool)
    return data["nature_detaillee"].eq("Rond-point").fillna(False).to_numpy(bool)


def ranks(count: np.ndarray) -> np.ndarray:
    """Rank, from 0, of each row in its group, for groups of count rows one after
    the other"""
    return np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)


def carriageway_width(data: pd.DataFrame, lane_width: float = 3.0) -> np.ndarray:
    """Width of the carriageway of each street, lane_width by lane for the streets
    without a width"""

    def numbers(column, default):
        if column not in data:
            return np.full(len(data), default)
        return data[column].astype("float64").fillna(default).to_numpy()

    lanes = np.maximum(numbers("nombre_de_voies", 1.0), 1.0)
    width = numbers("largeur_de_chaussee", np.nan)
    return np.where(width > 0, width, lanes * lane_width)


def to_arrow(values) -> pa.Array:
    """A pyarrow Array from a pandas Series or a pyarrow (Chunked)Array"""
    array = pa.array(values) if not isinstance(values, pa.ChunkedArray) else values
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    return array


def _lists(values: pa.Array, ids: np.ndarray) -> tuple[np.ndarray, pa.ListArray]:
    """Group values in lists by ids, values sorted by ids. Return the unique ids and
    the lists"""
    uniq, first = np.unique(ids, return_index=True)
    offsets = pa.array(np.append(first, len(ids)), type=pa.int32())
    return uniq, pa.ListArray.from_arrays(offsets, values)


def _between(debut: np.ndarray, fin: np.ndarray) -> pa.ListArray:
    """A list<double> array of [debut, fin] pairs"""
    values = np.column_stack([debut, fin]).ravel().astype("float64")
    offsets = pa.array(np.arange(0, len(values) + 1, 2), type=pa.int32())
    return pa.ListArray.from_arrays(offsets, pa.array(values))


def linear_rules(
    df: pd.DataFrame,
    id: str,
    values: list[str],
    debut: str,
    fin: str,
    names: list[str] | None = None,
    value_key: str = "valeur",
    between_key: str = "entre",
    bounds: list[str] | None = None,
) -> pd.Series:
    """Linear rules of the values that change along the arcs.

    Rows are sorted by id and position, debut and fin are the positions of the rows
    along their arc, from 0 to 1. Consecutive rows of an id with the same values,
    Na being a value, make one run; runs without any value are gaps and get no
    rule. Ids with a single run from 0 to 1 (the same values on the whole arc), or
    without any value, get no rules.

    Arguments:
        - df : pd.DataFrame
        - id : column of the arc ids
        - values : columns of the values; with several columns, the value of a rule
          is a struct of them
        - debut, fin : columns of the positions
        - names : names of the struct fields, default values
        - value_key, between_key : keys of a rule
        - bounds : columns of the values at the start and at the end of the rows where
          it goes from one to the other, Na elsewhere; each of these rows is a rule

    Returns:
        - pd.Series indexed by the ids with rules, of lists of rules
          {value_key: value, between_key: [debut, fin]}, and with bounds
          {bouts: [value at debut, value at fin]}
    """

    data = df[[id] + values]
    run_start = is_changed_na(data).any(axis=1).to_numpy()
    slanted = np.zeros(len(df), dtype=bool)
    if bounds is not None:
        slanted = df[bounds[0]].notna().to_numpy(bool)
        run_start = run_start | slanted | np.append(False, slanted[:-1])
    run_end = np.append(run_start[1:], True)
    has_value = data[values].notna().any(axis=1).to_numpy()
    starts = np.flatnonzero(run_start & has_value)
    ends = np.flatnonzero(run_end & has_value)

    ids = df[id].to_numpy()[starts]
    deb = df[debut].to_numpy(dtype="float64")[starts]
    end = df[fin].to_numpy(dtype="float64")[ends]

    # ids with a single run on the whole arc get no rules
    uniq, first, counts = np.unique(ids, return_index=True, return_counts=True)
    single = (counts == 1) & (deb[first] == 0) & (end[first] == 1)
    single &= ~slanted[starts[first]]
    keep = np.isin(ids, uniq[~single])
    rows = starts[keep]

    if len(values) == 1:
        valeur = to_arrow(df[values[0]].iloc[rows])
    else:
        valeur = pa.StructArray.from_arrays(
            [to_arrow(df[x].iloc[rows]) for x in values],
            names=names if names is not None else values,
        )
    fields = {value_key: valeur, between_key: _between(deb[keep], end[keep])}
    if bounds is not None:
        offsets = np.append(0, 2 * np.cumsum(slanted[rows]))
        both = df[bounds].iloc[rows[slanted[rows]]]
        both = pa.array(both.to_numpy(dtype=object).ravel(), type=valeur.type)
        fields["bouts"] = pa.ListArray.from_arrays(
            pa.array(offsets, type=pa.int32()), both, mask=pa.array(~slanted[rows])
        )
    rules = pa.StructArray.from_arrays(list(fields.values()), names=list(fields))
    rule_ids, lists = _lists(rules, ids[keep])
    return pd.Series(
        pd.arrays.ArrowExtensionArray(lists), index=pd.Index(rule_ids, name=id)
    )


def row_lists(
    df: pd.DataFrame,
    id: str,
    columns: dict[str, str],
    debut: str,
    fin: str,
    between_key: str = "entre",
) -> pd.Series:
    """Lists of the rows of each id, as structs of columns and positions.

    Rows are sorted by id and position.

    Arguments:
        - df : pd.DataFrame
        - id : column of the ids
        - columns : struct field name: column name
        - debut, fin : columns of the positions of the rows
        - between_key : name of the positions field, [debut, fin]

    Returns:
        - pd.Series indexed by the ids of df, of lists of structs
    """
    fields = [to_arrow(df[col]) for col in columns.values()]
    fields.append(
        _between(df[debut].to_numpy(dtype="float64"), df[fin].to_numpy("float64"))
    )
    rows = pa.StructArray.from_arrays(fields, names=[*columns, between_key])
    ids, lists = _lists(rows, df[id].to_numpy())
    return pd.Series(pd.arrays.ArrowExtensionArray(lists), index=pd.Index(ids, name=id))


def longest_rows(
    df: pd.DataFrame, id: str, values: list[str], length: str
) -> pd.Series:
    """Row position of the values of each id with the largest total length, rows
    whose values are all Na skipped; on equal lengths, the first ones. Returns a
    pd.Series of row positions indexed by the ids with a value"""
    mask = df[values].notna().any(axis=1).to_numpy()
    if len(values) == 1:
        codes, _ = pd.factorize(df[values[0]])
        codes = codes[mask]
    else:
        sub = df.loc[mask, values]
        codes = sub.groupby(values, dropna=False, sort=False).ngroup().to_numpy()
    data = pd.DataFrame(
        {
            "id": df[id].to_numpy()[mask],
            "code": codes,
            "length": df[length].to_numpy(dtype="float64")[mask],
            "row": np.flatnonzero(mask),
        }
    )
    totals = data.groupby(["id", "code"], sort=False).agg(
        length=("length", "sum"), row=("row", "first")
    )
    totals = totals.reset_index().sort_values("length", ascending=False, kind="stable")
    totals = totals.drop_duplicates("id").sort_values("id")
    return pd.Series(
        totals["row"].to_numpy(), index=pd.Index(totals["id"].to_numpy(), name=id)
    )


def longest_value(df: pd.DataFrame, id: str, value: str, length: str) -> pd.Series:
    """Value of each id with the largest total length, Na values skipped; on equal
    lengths, the first one. Returns a pd.Series indexed by the ids with a value"""
    rows = longest_rows(df, id, [value], length)
    res = df[value].iloc[rows.to_numpy()]
    res.index = rows.index
    return res


def any_true(df: pd.DataFrame, id: str, value: str) -> pd.Series:
    """True if a value of an id is True, else False if a value is False, else Na.
    Returns a boolean pd.Series indexed by id"""
    ids = df[id].to_numpy()
    present = df[value].eq(True).fillna(False).astype(bool).groupby(ids).any()
    known = df[value].notna().groupby(ids).any()
    res = present.astype("bool[pyarrow]")
    res[~known] = pd.NA
    res.index.name = id
    return res


def align_arrow(values: pd.Series, index: pd.Index) -> pa.Array:
    """The values of a pd.Series in the order of index, null for missing labels"""
    pos = values.index.get_indexer(index)
    return to_arrow(values).take(pa.array(pos, mask=pos < 0))


def merge_aggregate(
    df: pd.DataFrame,
    id: str,
    agg: list[tuple[str, str]],
    skip_nulls: bool = True,
) -> pd.DataFrame:
    """Merge a dataframe with aggregation, using pyarrow for speed"""

    # add skip_nulls to aggregation options
    no_nulls = pc.ScalarAggregateOptions(skip_nulls=skip_nulls)
    to_agg = [(x[0], x[1], no_nulls) for x in agg]

    cols = [id] + [x[0] for x in agg]
    table = pa.Table.from_pandas(df[cols], preserve_index=False)
    merged = table.group_by(id, use_threads=False).aggregate(to_agg)
    merged = merged.to_pandas(types_mapper=pd.ArrowDtype)
    merged = merged.set_index(id, append=False)

    # Fix merge agg column names
    rename = {col + "_" + suffix: col for col, suffix, _ in to_agg}
    merged = merged.rename(columns=rename)

    return merged


def subset_mergeid(
    df: pd.DataFrame,
    unique_cols: list[str],
    unique_cols_no_na: list[str],
    id_col: str,
    pos_col: str,
) -> pd.DataFrame:
    """Split merge ids where unique columns change, in the id_col column. Result is
    sorted by id and pos"""

    # verify that the dataframe is sorted by id and pos
    index = pd.MultiIndex.from_frame(df[[id_col, pos_col]])
    if not index.is_monotonic_increasing:
        raise ValueError("Dataframe must be sorted by id and pos columns")

    res = df.copy()
    mask = is_changed_na(res[unique_cols + [id_col]]).any(axis=1)

    _shift = res[unique_cols_no_na].shift(1).copy()
    mask_na = res[unique_cols_no_na] != _shift
    mask_na = mask_na.any(axis=1)
    mask_na &= _shift.notna().any(axis=1)

    mask |= mask_na
    res[id_col] = mask.astype("int64[pyarrow]").cumsum()
    return res


def changed(before: pd.Series, after: pd.Series) -> int:
    """Number of rows whose value changed between two series of the same index,
    NA equal to NA; for logs"""
    before_na = before.isna().to_numpy(dtype=bool)
    after_na = after.isna().to_numpy(dtype=bool)
    equal = (before == after).to_numpy(dtype=bool, na_value=False)
    return int((~equal & ~(before_na & after_na)).sum())


def is_changed_na(df, to_shift=1):
    """Compare with row above, True if is different, considering Na as a value"""

    _shifted = df.shift(to_shift)
    mask = df == _shifted
    mask |= df.isna() & _shifted.isna()
    mask = mask.fillna(False)
    return ~mask


# rows in each row group of the network files: with the Hilbert sort, a read of a
# small area only decodes a few row groups
ROW_GROUP_SIZE = 50_000

# names of squares, with the abbreviations of the collaborative names, but "SQ", used
# for housing estates; "allées" may be a square or a street: left out
PLACE_NAME = r"(place|pl|placette|square|esplanade|esp|parvis|cours)\b"
# least important class of the streets that carry the traffic between districts
TRANSIT = 4
# least important class of the main streets, where a square beside them stops
MAIN_STREET = 3
# names of housing estates given to their streets, that do not make a square
ESTATE_NAME = (
    r"(res|résidence|residence|lot|lotissement|gpe|groupe|dom|domaine|hlm|imm)\b"
    r"|(parc|sq)\b"
)
# names of the green spaces that stop a square
PARK_NAME = r"(jardin|parc)\b"
# smaller squares of the BD TOPO are symbols of 25 m² put on the square, in m²
SYMBOL = 100.0
# values of type_espace in BDTopoParser.public_spaces
SQUARE, PARK = "Place", "Parc"


def street_names(data: pd.DataFrame, public: np.ndarray | None = None) -> pd.Series:
    """The names of the streets, missing for the ones that look like a square but are
    not, by most of their length in their municipality: a "cours" of importance 4 or
    higher, which is a traffic street, and a "square" not open to all, which is a
    housing estate. public are the streets open to all, all without it"""
    if "nom_voie" not in data:
        return pd.Series(pd.NA, index=data.index, dtype="string")
    names = data["nom_voie"].astype("string")
    checks = []
    if "importance" in data:
        importance = pd.to_numeric(data["importance"].astype("string"), errors="coerce")
        traffic = importance.le(TRANSIT).fillna(False).to_numpy(bool)
        checks.append((r"cours\b", traffic))
    if public is not None:
        checks.append((r"square\b", ~public))
    res = names.copy()
    for name, wrong in checks:
        rows = names.str.match(name, case=False).fillna(False).to_numpy(bool)
        rows = np.flatnonzero(rows)
        table = pd.DataFrame(
            {"name": names.iloc[rows].to_numpy(), "town": ""},
        )
        if "commune_gauche" in data:
            table["town"] = data["commune_gauche"].astype("string").iloc[rows].array
        table["length"] = shapely.length(data.geometry.to_numpy()[rows])
        table["wrong"] = table["length"].where(wrong[rows], 0.0)
        total = table.groupby(["name", "town"], dropna=False)[
            ["length", "wrong"]
        ].transform("sum")
        res.iloc[rows[(total["wrong"] > 0.5 * total["length"]).to_numpy()]] = pd.NA
    return res


def split_places(places: gpd.GeoDataFrame | None) -> tuple:
    """The squares and the outlines of the parks of BDTopoParser.public_spaces, all
    are squares without type_espace"""
    if places is None or "type_espace" not in places:
        return places, np.array([], dtype=object)
    park = places["type_espace"].eq(PARK).fillna(False).to_numpy(bool)
    return places[~park], shapely.force_2d(places.geometry.to_numpy()[park])


def to_geoparquet_safe(
    df: gpd.GeoDataFrame,
    path,
    compression: str = "zstd",
    hilbert: bool = False,
    covering_bbox: bool = False,
    row_group_size: int | None = None,
    columns: dict | None = None,
) -> None:
    """Save to GeoParquet with the attrs, without the index, geometry last.

    The other geometry columns come after it: GDAL shows the first one by default.

    The ``provenance`` of the attrs is written in the ``provenance`` key of the
    Parquet metadata (see provenancehelpers), the other attrs by geopandas.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        Data to save, not modified.
    path : str or pathlib.Path
        The file.
    compression : str, default "zstd"
        Parquet compression.
    hilbert : bool, default False
        Sort the rows by the Hilbert distance of their geometry: close rows go
        in the same row groups.
    covering_bbox : bool, default False
        Write a bbox column and its GeoParquet 1.1 covering metadata, used by
        ``geopandas.read_parquet(bbox=...)`` and GDAL to skip rows.
    row_group_size : int, optional
        Rows in each row group, the default of pyarrow if None.
    columns : dict, optional
        Documentation of the columns, written in the metadata of their fields
        (see ``provenancehelpers.attach_columns``), None for none.
    """
    geom = df.geometry.name
    others = [c for c in df if c != geom and df[c].dtype == "geometry"]
    df = df[[c for c in df.columns if c not in (geom, *others)] + [geom, *others]]
    if hilbert and len(df) > 1:
        order = df.geometry.hilbert_distance().to_numpy().argsort(kind="stable")
        df = df.iloc[order]
    attrs = dict(df.attrs)
    provenance = attrs.pop("provenance", None)
    df.attrs = attrs
    # geopandas writes the GeoParquet metadata, the covering bbox and the attrs
    # (geopandas >= 1.2); the table is then read back, in memory, to add the
    # provenance and the field metadata, which geopandas cannot write
    buffer = pa.BufferOutputStream()
    df.to_parquet(
        buffer, index=False, compression="snappy", write_covering_bbox=covering_bbox
    )
    table = pq.read_table(pa.BufferReader(buffer.getvalue()))
    del buffer
    if provenance is not None:
        table = ph.attach(table, provenance)
    if columns:
        table = ph.attach_columns(table, columns)
    # pandas and geopandas cannot read the nested columns without it
    table = ls.readable_by_pandas(table)
    kwargs = {} if row_group_size is None else {"row_group_size": row_group_size}
    pq.write_table(table, path, compression=compression, **kwargs)


def from_geoparquet_safe(
    path,
    crs: str | None = None,
    columns: list[str] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> gpd.GeoDataFrame:
    """Read a GeoParquet file with pyarrow dtypes and its attrs.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.
    crs : str, optional
        CRS of the result, the CRS of the file if None.
    columns : list of str, optional
        Columns to read, all if None; the geometry is always read, the index of
        the file is not (files of urbanstreets have none).
    bbox : tuple of float, optional
        ``(xmin, ymin, xmax, ymax)`` in the CRS of the file: only the rows that
        intersect it are read. The file needs a covering bbox (files of
        BDTopoFilter and Streets since 0.4.0), else geopandas raises a
        ValueError.

    Returns
    -------
    geopandas.GeoDataFrame
    """
    kwargs = {"types_mapper": pd.ArrowDtype}
    options = {}
    if columns is not None:
        geom = json.loads(pq.read_schema(path).metadata[b"geo"])["primary_column"]
        columns = list(columns) + ([geom] if geom not in columns else [])
        # the pandas metadata describes every column, and pandas cannot rebuild
        # the dtype of an unread struct column from it; with types_mapper, the
        # metadata is only needed for the index, not read (attrs are read by
        # geopandas)
        kwargs["ignore_metadata"] = True
        options["use_pandas_metadata"] = False
    # without types_mapper, pyarrow cannot rebuild nested struct and list dtypes
    df = gpd.read_parquet(
        path, columns=columns, bbox=bbox, to_pandas_kwargs=kwargs, **options
    )
    if crs is not None:
        df = df.set_crs(crs, allow_override=True)
    provenance = ph.from_metadata(pq.read_schema(path).metadata)
    if provenance is not None:
        df.attrs["provenance"] = provenance
    return df


def column_subset(cols, mapper: dict | list) -> Generator:
    """Create a generator of columns within cols that correspond to a mapper list or
    dict"""

    if isinstance(mapper, list):
        return (x for x in mapper if x in cols)
    elif not isinstance(mapper, dict):
        raise TypeError("Mapper must be a dict or a list")
    return ((x, y) for x, y in mapper.items() if x in cols)


def map_dict(df, mapper, default=None):
    """Map the values of a Series with a dict, keys can map to None for Na.

    The result type comes from the first non None value of the mapper.
    Values that are not keys of the mapper :
        - are set to default if default is not None
        - else are kept if the result type is the type of df, as for renaming values
        - else are set to Na
    """

    values = [x for x in mapper.values() if x is not None]
    if len(values) == 0:
        raise ValueError("Mapper values must not be all None")

    # detect bool before int, as bool is a subclass of int
    if isinstance(values[0], bool):
        _type = "boolean[pyarrow]"
    elif isinstance(values[0], int):
        _type = "int64[pyarrow]"
    elif isinstance(values[0], float):
        _type = "float64[pyarrow]"
    elif isinstance(values[0], str):
        _type = "string[pyarrow]"
    else:
        raise TypeError("Mapper values must be bool, int, float or str")

    if default is None and _type == df.dtype:
        res = df.copy()
    else:
        res = pd.Series(pd.NA, index=df.index, dtype=_type)

    # convert mapper to value:[keys] to do loc once for each value
    # keys mapped to None are set to Na, needed when res is a copy of df
    remap = {k: [] for k in set(mapper.values())}
    for key, value in mapper.items():
        remap[value].append(key)

    for key, value in remap.items():
        res.loc[df.isin(value)] = key

    # default must be same instance as mapper values, else raise error
    if default is not None:
        if isinstance(default, bool) and _type != "boolean[pyarrow]":
            raise ValueError("Default value must be of type bool")
        elif isinstance(default, int) and _type != "int64[pyarrow]":
            raise ValueError("Default value must be of type int")
        elif isinstance(default, float) and _type != "float64[pyarrow]":
            raise ValueError("Default value must be of type float")
        elif isinstance(default, str) and _type != "string[pyarrow]":
            raise ValueError("Default value must be of type str")

        res.loc[~df.isin(mapper.keys())] = default

    return res
