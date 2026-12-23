##utilities for urbanstreets

import json
from collections.abc import Generator

import geopandas as gpd
import numpy as np
import pandas as pd
import provenancehelpers as ph
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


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

    Returns:
        - pd.Series indexed by the ids with rules, of lists of rules
          {value_key: value, between_key: [debut, fin]}
    """

    data = df[[id] + values]
    run_start = is_changed_na(data).any(axis=1).to_numpy()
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
    keep = np.isin(ids, uniq[~single])
    rows = starts[keep]

    if len(values) == 1:
        valeur = to_arrow(df[values[0]].iloc[rows])
    else:
        valeur = pa.StructArray.from_arrays(
            [to_arrow(df[x].iloc[rows]) for x in values],
            names=names if names is not None else values,
        )
    rules = pa.StructArray.from_arrays(
        [valeur, _between(deb[keep], end[keep])], names=[value_key, between_key]
    )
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


def mask_to_na(df, mask):
    """Replace values in a Series by Na where mask is True, Na in mask meaning False.

    Arguments:
        - df : pandas Series, or pyarrow Array or ChunkedArray
        - mask : boolean pandas Series, pyarrow Array or ChunkedArray, numpy array
          or list, of the length of df

    Returns:
        - a pandas Series, with the index of df if df is a Series
    """

    if not is_pyarrow_backed(df):
        res = df.copy()
        res.loc[pd.Series(mask, index=df.index).fillna(False).astype(bool)] = pd.NA
        return res

    if isinstance(df, pd.Series):
        array = pa.array(df)
    elif isinstance(df, pa.ChunkedArray):
        array = df.combine_chunks()
    else:
        array = df

    if isinstance(mask, pa.ChunkedArray):
        mask_array = mask.combine_chunks()
    elif isinstance(mask, pa.Array):
        mask_array = mask
    else:
        mask_array = pa.array(mask, type=pa.bool_())
    mask_array = pc.fill_null(mask_array, False)

    if isinstance(array, pa.ListArray | pa.LargeListArray):
        # much faster for lists: only the validity bitmap is rebuilt, the values
        # are not copied. Keep the nulls already in the array
        mask_array = pc.or_(mask_array, array.is_null())
        res = type(array).from_arrays(array.offsets, array.values, mask=mask_array)
    else:
        res = pc.if_else(mask_array, pa.scalar(None, type=array.type), array)

    res = res.to_pandas(types_mapper=pd.ArrowDtype)
    if isinstance(df, pd.Series):
        res.index = df.index
    return res


def is_pyarrow_backed(df: pd.Series) -> bool:
    """Check if a Series is backed by pyarrow (nullable types)"""
    if isinstance(df, pa.Array | pa.ChunkedArray):
        return True
    elif isinstance(df, pd.Series):
        return isinstance(df.dtype, pd.ArrowDtype)
    else:
        raise TypeError("Input must be a pandas Series or pyarrow Array")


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


def to_geoparquet_safe(
    df: gpd.GeoDataFrame,
    path,
    compression: str = "zstd",
    hilbert: bool = False,
    covering_bbox: bool = False,
    row_group_size: int | None = None,
    columns: dict | None = None,
) -> None:
    """Save to GeoParquet, with the dataframe attrs, without the index, geometry last.

    The "provenance" of the attrs is written in the "provenance" key of the
    Parquet metadata (see provenancehelpers), the other attrs with geopandas.

    Arguments:
        - df : GeoDataFrame to save, not modified
        - path : path of the file
        - compression : parquet compression
        - hilbert : write the rows sorted by the Hilbert distance of their
          geometry, close rows in the same row groups
        - covering_bbox : write a bbox column and its GeoParquet 1.1 covering
          metadata, used by gpd.read_parquet(bbox=...) and GDAL to skip rows
        - row_group_size : rows in each row group, default of pyarrow if None
        - columns : documentation of the columns, written in the metadata of their
          fields (see provenancehelpers.attach_columns), None for none
    """
    geom = df.geometry.name
    df = df[[c for c in df.columns if c != geom] + [geom]]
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
    kwargs = {} if row_group_size is None else {"row_group_size": row_group_size}
    pq.write_table(table, path, compression=compression, **kwargs)


def from_geoparquet_safe(
    path,
    crs: str | None = None,
    columns: list[str] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> gpd.GeoDataFrame:
    """Read a GeoParquet file with pyarrow dtypes and its attrs.

    Arguments:
        - path : path of the file
        - crs : crs of the result, the crs of the file if None
        - columns : columns to read, all if None; the geometry is always read,
          the index of the file is not (files of urbanstreets have none)
        - bbox : (xmin, ymin, xmax, ymax) in the crs of the file, read only the
          rows that intersect it; the file needs a covering bbox (files of
          BDTopoFilter and Streets since 0.4.0), else geopandas raises a
          ValueError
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
