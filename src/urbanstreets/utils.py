##utilities for urbanstreets

import json
from collections.abc import Generator

import geopandas as gpd
import listandstruct as las
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def merge_linear_struct(
    df: pd.DataFrame,
    id: str,
    pos_start: str,
    pos_end: str,
    value_name: str,
    value: str,
    drop_booleans: bool = False,
    drop_first_last_pos: bool = True,
):
    """Aggregate values into a list while dropping na or duplicates, add linear positions.

    Arguments:
        - df : pd.DataFrame
        - id : str, column name for grouping
        - pos_start : str, column name for start positions
        - pos_end : str, column name for end positions
        - value : str, column name for values to aggregate
        - value_name : str, name of the value column in the struct
        - drop_booleans : bool, if True, skip boolean columns if it has only Na or one boolean value
        - drop_first_last_pos : bool, if True, drop first and last positions if they are equal to 0 and 1 respectively, except if value is boolean and drop_booleans is True

    Returns:
        - pd.Series of struct of lists, with linear positions and values"""

    # test if values column should be added for booleans
    _skip_bool = False
    if drop_booleans and df[value].dtype == "bool[pyarrow]":
        _skip_bool = df[value].nunique(dropna=True) <= 1

    # filter first and last by value and id
    # value must exist
    filtered = df.loc[df[value].notna(), [id, value, pos_start, pos_end]].copy()

    # forward direction for value and start values
    # can be first row
    pos_mask = filtered[id] != filtered[id].shift(1)
    pos_mask = pos_mask.fillna(True)

    # BUG if data in float16['pyarrow'], many operations are not implemented by pyarrow.
    # Convert to float32 and restore type at the end

    _is_float_16 = filtered[value].dtype == "float16[pyarrow]"
    if _is_float_16:
        filtered[value] = filtered[value].astype("float32[pyarrow]")

    # not same value as row above except if row above is None
    _shifted = filtered[value].shift(1)
    above_mask = (filtered[value] != _shifted) | (_shifted.isna())
    res = filtered.loc[(pos_mask | above_mask), [id, value, pos_start]].copy()

    # backward direction for end values
    pos_mask = filtered[id] != filtered[id].shift(-1)
    _shifted = filtered[value].shift(-1)
    above_mask = (filtered[value] != _shifted) | (_shifted.isna())
    res.loc[:, pos_end] = filtered.loc[(pos_mask | above_mask), pos_end].values

    if _is_float_16:
        res[value] = res[value].astype("float16[pyarrow]")

    # group in lists
    table = las.list_array(df=res[pos_start], ids=res[id], ignore_index=False)
    table = table.to_frame(name=pos_start)
    table.loc[:, pos_end] = las.list_array(
        res[pos_end], res[id], ignore_index=True
    ).values

    if not _skip_bool:
        _name = value_name if value_name is not None else value
        table.loc[:, _name] = las.list_array(
            res[value], ids=res[id], ignore_index=True
        ).values

    # replace debut fin if both are equal to 0/1, except if bool are skipped
    if not _skip_bool and drop_first_last_pos:
        mask = table[pos_start].list[0] == 0
        mask &= table[pos_end].list[0] == 1
        mask = pa.array(mask)
        table.loc[:, pos_start] = mask_to_na(table[pos_start], mask)
        table.loc[:, pos_end] = mask_to_na(table[pos_end], mask)

    # convert to struct
    res = las.struct_array(table)
    res.index = table.index
    res.name = value
    return res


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


def merge_sided(df, cols: dict[str, dict[str, str]] | dict[str, str]):
    """Merge df columns based on a dict with two values for left and right, values are columns with replace values.

    Return a pd.Series and list of columns to drop"""

    if not isinstance(cols, dict):
        raise TypeError("cols must be a dict")

    if not all(isinstance(x, dict) for x in cols.values()):
        # single case of one column for each side : revert keys and values and rename columns
        rename = {v: k for k, v in cols.items()}
        res = df[list(cols.values())].rename(columns=rename)
        return las.struct_array(res), list(rename.keys())

    res = df[[y for x in cols.values() for y in x]].copy()
    subcols = [(side, y) for side, x in cols.items() for y in x.values()]
    res.columns = pd.MultiIndex.from_tuples(subcols)
    to_drop = [y for x in cols.values() for y in x]
    return las.struct_array(res), list(to_drop)


def subset_mergeid(
    df: pd.DataFrame,
    unique_cols: list[str],
    unique_cols_no_na: list[str],
    id_col: str,
    pos_col: str,
) -> pd.DataFrame:
    """Split merge ids where unique columns change, in the id_col column. Result is sorted by id and pos"""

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
    """Replace values in a Series by Na where mask is True"""

    # much faster method for pyarrow backed series, as it avoids copying the whole series
    if is_pyarrow_backed(df):
        if isinstance(df, pd.Series):
            array = pa.array(df)
        elif isinstance(df, pa.ChunkedArray):
            array = df.combine_chunks()
        elif isinstance(df, pa.Array):
            array = df
        else:
            raise TypeError("df must be a pandas Series or a pyarrow Array")
        if isinstance(mask, pd.Series):
            mask_array = pa.array(mask)
        elif isinstance(mask, pa.ChunkedArray):
            mask_array = mask.combine_chunks()
        elif isinstance(mask, pa.Array):
            mask_array = mask
        # keep the nulls already in the array
        mask_array = pc.or_(pc.fill_null(mask_array, False), array.is_null())
        res = pa.ListArray.from_arrays(array.offsets, array.values, mask=mask_array)
        res = res.to_pandas(types_mapper=pd.ArrowDtype)
        if isinstance(df, pd.Series):
            res.index = df.index
        return res

    res = df.copy()
    res.loc[mask] = pd.NA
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


def to_geoparquet_safe(df, path, compression: str = "zstd"):
    """Save to parquet, while preserving geopandas attributes and using pyarrow for native geospatial types"""

    # save through pyarrow to store attrs and get the native pyarrow geography dtype
    # check with future geopandas versions if this is still needed

    # gpd.to_arrow delete attrs, so we need to add geometry column and metadata back

    # private geopandas function: GeoDataFrame.to_arrow does not write the "geo"
    # GeoParquet metadata (checked with geopandas 1.1.4), check it after upgrades
    metadata = gpd.io.arrow._create_metadata(df)
    metadata = {b"geo": json.dumps(metadata).encode("utf-8")}

    if len(df.columns) > 1:
        table = pa.Table.from_pandas(df.drop(columns="geometry"), preserve_index=False)
        geoms = df["geometry"].to_arrow()
        table = table.append_column("geometry", geoms)
        metadata = table.schema.metadata | metadata
    else:
        table = pa.Table.from_arrays(
            [pa.array(df["geometry"].to_arrow())], names=["geometry"]
        )

    # update metadata with geopandas attributes
    table = table.replace_schema_metadata(metadata)

    pq.write_table(table, path, compression=compression)


def from_geoparquet_safe(path, crs: str | None = None) -> gpd.GeoDataFrame:
    """Read a geoparquet file while preserving geopandas attributes and using pyarrow for native geospatial types"""

    df = pd.read_parquet(path, dtype_backend="pyarrow")

    # preserve attrs, as they are drop by geopandas when set_geometry
    _attrs = df.attrs.copy()

    if crs is not None:
        _crs = crs
    elif "crs" in _attrs:
        _crs = _attrs["crs"]
    else:
        _crs = None

    # restore geometry column and metadata
    if "geometry" in df.columns:
        df["geometry"] = gpd.GeoSeries.from_wkb(df["geometry"], crs=_crs)
    else:
        raise ValueError("No geometry column found in parquet file")

    df = df.set_geometry("geometry", crs=_crs)
    df.attrs = _attrs
    return df


def column_subset(cols, mapper: dict | list, validate_values=False) -> Generator:
    """Create a generator of columns within cols that correspond to a mapper list or dict"""

    if isinstance(mapper, list):
        return (x for x in mapper if x in cols)
    elif not isinstance(mapper, dict):
        raise TypeError("Mapper must be a dict or a list")
    if validate_values:
        return ((x, y) for x, y in mapper.items() if x in cols and y in cols)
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
