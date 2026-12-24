"""Tests of the shared methods, map_dict and to_parquet folders, without data files."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shapely

from urbanstreets import BDTopoFilter, BDTopoParser, BDTopoRouteSchema
from urbanstreets.utils import column_subset, map_dict, subset_mergeid, to_arrow


def values(s: pd.Series) -> list:
    """Values of a Series, with None for NA so that lists can be compared."""
    return [None if pd.isna(x) else x for x in s]


def make_filter() -> BDTopoFilter:
    f = object.__new__(BDTopoFilter)
    f.schema = BDTopoRouteSchema()
    f.data = gpd.GeoDataFrame(
        {
            "nature": ["Sentier", "Chemin", "Route à 1 chaussée"],
            "acces_vehicule_leger": ["Libre", "Physiquement impossible", None],
        },
        geometry=[shapely.LineString([(0, 0), (1, 0)])] * 3,
        crs=2154,
    ).astype({"nature": "string[pyarrow]", "acces_vehicule_leger": "string[pyarrow]"})
    return f


# -------------------------------------------------------------------------------------
# schema_mask


def test_schema_mask_any_column():
    f = make_filter()
    mask = f.schema_mask(
        {"nature": ["Sentier"], "acces_vehicule_leger": "Physiquement impossible"}
    )
    assert values(mask) == [True, True, None]


def test_schema_mask_by_schema_name():
    f = make_filter()
    # no_access_vl: nature in Sentier, Escalier, Bac ou liaison maritime
    assert values(f.schema_mask("no_access_vl")) == [True, False, False]


def test_schema_mask_errors():
    f = make_filter()
    with pytest.raises(ValueError):
        f.schema_mask({"missing_column": "x"})
    with pytest.raises(TypeError):
        f.schema_mask({"nature": 1})
    with pytest.raises(TypeError):
        f.schema_mask(1)


# -------------------------------------------------------------------------------------
# map_dict


def test_map_dict_same_type_keeps_other_values():
    s = pd.Series(["a", "b", "c"], dtype="string[pyarrow]")
    assert values(map_dict(s, {"a": "A", "b": None})) == ["A", None, "c"]


def test_map_dict_other_type_sets_na():
    s = pd.Series(
        ["Libre", "Physiquement impossible", "Autre"], dtype="string[pyarrow]"
    )
    res = map_dict(s, {"Libre": True, "Physiquement impossible": False, "x": None})
    assert values(res) == [True, False, None]


def test_map_dict_default():
    s = pd.Series(["a", "b"], dtype="string[pyarrow]")
    assert values(map_dict(s, {"a": "A"}, default="Z")) == ["A", "Z"]
    with pytest.raises(ValueError):
        map_dict(s, {"a": "A"}, default=1)


@pytest.mark.parametrize(
    "mapper, dtype",
    [
        ({"a": True}, "boolean[pyarrow]"),
        ({"a": 1}, "int64[pyarrow]"),
        ({"a": 1.5}, "float64[pyarrow]"),
    ],
)
def test_map_dict_types(mapper, dtype):
    s = pd.Series(["a", "b"], dtype="string[pyarrow]")
    res = map_dict(s, mapper)
    assert res.dtype == dtype
    assert values(res) == [mapper["a"], None]


def test_map_dict_errors():
    s = pd.Series(["a", "b"], dtype="string[pyarrow]")
    with pytest.raises(ValueError):
        map_dict(s, {"a": None})
    with pytest.raises(TypeError):
        map_dict(s, {"a": [1]})
    # the default must have the type of the mapper values
    for mapper, default in [
        ({"a": 1}, True),
        ({"a": True}, 1),
        ({"a": True}, 1.5),
        ({"a": 1}, "x"),
    ]:
        with pytest.raises(ValueError):
            map_dict(s, mapper, default=default)


# -------------------------------------------------------------------------------------
# other utilities


def test_column_subset():
    cols = ["a", "b"]
    assert list(column_subset(cols, ["b", "c"])) == ["b"]
    assert list(column_subset(cols, {"a": 1, "c": 2})) == [("a", 1)]
    with pytest.raises(TypeError):
        column_subset(cols, "a")


def test_subset_mergeid_needs_sorted_rows():
    df = pd.DataFrame({"id": [1, 1], "pos": [2, 1], "x": ["a", "b"]})
    with pytest.raises(ValueError):
        subset_mergeid(df, ["x"], [], "id", "pos")


def test_to_arrow_combines_chunks():
    res = to_arrow(pa.chunked_array([[1], [2, 3]]))
    assert isinstance(res, pa.Array)
    assert res.to_pylist() == [1, 2, 3]


# -------------------------------------------------------------------------------------
# to_parquet creates folders


def test_filter_to_parquet_creates_folder(tmp_path):
    f = make_filter()
    path = tmp_path / "new" / "streets.parquet"
    f.to_parquet(path)
    assert path.exists()


def test_parser_to_parquet_creates_folder(tmp_path, monkeypatch):
    zones = gpd.GeoSeries([shapely.box(0, 0, 200, 200)], crs=2154)
    monkeypatch.setattr(BDTopoParser, "restricted_geoms", lambda self: zones)
    monkeypatch.setattr(BDTopoParser, "no_access_geoms", lambda self: zones)
    parser = object.__new__(BDTopoParser)
    parser.schema = BDTopoRouteSchema()
    parser.data = make_filter().data

    folder = tmp_path / "new" / "cache"
    parser.to_parquet(folder)
    for name in ["parser_file", "restricted_file", "no_acces_file"]:
        assert (folder / getattr(parser.schema, name)).exists()

    # a str path, not a path
    parser.to_parquet(str(tmp_path / "str"))
    assert (tmp_path / "str" / parser.schema.parser_file).exists()
    with pytest.raises(TypeError):
        parser.to_parquet(1)


# -------------------------------------------------------------------------------------
# GeoParquet round trip


def test_geoparquet_round_trip(tmp_path):

    from urbanstreets.utils import from_geoparquet_safe, to_geoparquet_safe

    struct = pa.array(
        [{"debut": [0.0], "fin": [0.5], "valeur": [1]}, None],
        type=pa.struct(
            [
                ("debut", pa.list_(pa.float32())),
                ("fin", pa.list_(pa.float32())),
                ("valeur", pa.list_(pa.int8())),
            ]
        ),
    )
    df = gpd.GeoDataFrame(
        {"from": pd.Series([1, 2], dtype="int64[pyarrow]")},
        geometry=[shapely.LineString([(0, 0), (1, 0)])] * 2,
        crs=2154,
        index=[5, 6],
    )
    # nested struct column after the geometry
    df["lanes"] = pd.Series(struct, dtype=pd.ArrowDtype(struct.type), index=df.index)
    df.attrs = {"source": "from", "crs": "EPSG:2154"}

    path = tmp_path / "streets.parquet"
    to_geoparquet_safe(df, path)
    res = from_geoparquet_safe(path)

    assert list(res.columns) == ["from", "lanes", "geometry"]
    assert res.attrs == df.attrs
    assert res.crs == df.crs
    assert res["lanes"].dtype == df["lanes"].dtype
    assert res.drop(columns="geometry").equals(
        df[["from", "lanes"]].reset_index(drop=True)
    )
    assert from_geoparquet_safe(path, crs=4326).crs.to_epsg() == 4326


def test_geoparquet_layout_and_partial_reads(tmp_path):
    import json

    import pyarrow.parquet as pq

    from urbanstreets.utils import from_geoparquet_safe, to_geoparquet_safe

    rng = np.random.default_rng(0)
    n = 1000
    x, y = rng.uniform(0, 1000, n), rng.uniform(0, 1000, n)
    struct = pa.array(
        [{"hauteur": float(i), "largeur": None} for i in range(n)],
        type=pa.struct([("hauteur", pa.float64()), ("largeur", pa.float64())]),
    )
    df = gpd.GeoDataFrame(
        {
            "id": pd.Series(np.arange(n), dtype="int64[pyarrow]"),
            "restriction": pd.Series(struct, dtype=pd.ArrowDtype(struct.type)),
        },
        geometry=shapely.linestrings(
            np.stack([np.column_stack([x, y]), np.column_stack([x + 1, y + 1])], 1)
        ),
        crs=2154,
    )
    df.attrs = {"provenance": {"format": "0.4"}}
    path = tmp_path / "streets.parquet"
    to_geoparquet_safe(df, path, hilbert=True, covering_bbox=True, row_group_size=100)

    meta = pq.ParquetFile(path).metadata
    assert meta.num_row_groups == 10
    geo = json.loads(pq.read_schema(path).metadata[b"geo"])
    assert "covering" in geo["columns"]["geometry"]
    # the source dataframe is not changed, the file is sorted
    assert df["id"].tolist() == list(range(n))
    res = from_geoparquet_safe(path)
    assert "bbox" not in res.columns
    assert res.attrs == df.attrs
    assert (np.diff(res.geometry.hilbert_distance(df.total_bounds)) >= 0).all()
    assert sorted(res["id"]) == list(range(n))

    # a subset of the columns, without the struct column, the geometry added
    sub = from_geoparquet_safe(path, columns=["id"])
    assert list(sub.columns) == ["id", "geometry"]
    assert sub.attrs == df.attrs
    assert sub["id"].dtype == "int64[pyarrow]"
    # with the struct column
    sub = from_geoparquet_safe(path, columns=["restriction", "geometry"])
    assert sub["restriction"].dtype == df["restriction"].dtype

    # the index of a file is not read as a column
    indexed = tmp_path / "indexed.parquet"
    df.set_index(df["id"].to_numpy() + 10).to_parquet(indexed)
    sub = from_geoparquet_safe(indexed, columns=["id"])
    assert list(sub.columns) == ["id", "geometry"]
    with pytest.raises(ValueError):
        from_geoparquet_safe(indexed, bbox=(0, 0, 1, 1))

    # rows of an area
    box = (0, 0, 200, 200)
    area = from_geoparquet_safe(path, bbox=box)
    expected = df.cx[0:200, 0:200]
    assert sorted(area["id"]) == sorted(expected["id"])
    assert area.attrs == df.attrs
