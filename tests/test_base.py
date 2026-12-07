"""Tests of the shared methods, map_dict and to_parquet folders, without data files."""

import geopandas as gpd
import pandas as pd
import pytest
import shapely

from urbanstreets import BDTopoFilter, BDTopoParser, BDTopoRouteSchema
from urbanstreets.utils import map_dict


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


# -------------------------------------------------------------------------------------
# map_dict


def test_map_dict_same_type_keeps_other_values():
    s = pd.Series(["a", "b", "c"], dtype="string[pyarrow]")
    assert values(map_dict(s, {"a": "A", "b": None})) == ["A", None, "c"]


def test_map_dict_other_type_sets_na():
    s = pd.Series(["Libre", "Physiquement impossible", "Autre"], dtype="string[pyarrow]")
    res = map_dict(s, {"Libre": True, "Physiquement impossible": False, "x": None})
    assert values(res) == [True, False, None]


def test_map_dict_default():
    s = pd.Series(["a", "b"], dtype="string[pyarrow]")
    assert values(map_dict(s, {"a": "A"}, default="Z")) == ["A", "Z"]
    with pytest.raises(ValueError):
        map_dict(s, {"a": "A"}, default=1)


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
