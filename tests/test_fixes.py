"""Tests of schema immutability, fix_lanes, mask_to_na and bike lane names, without
data files."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely

from urbanstreets import BDTopoFilter, BDTopoParser, BDTopoRouteSchema
from urbanstreets.utils import mask_to_na


def values(s: pd.Series) -> list:
    """Values of a Series, with None for NA so that lists can be compared."""
    return [None if pd.isna(x) else x for x in s]


# -------------------------------------------------------------------------------------
# the schema is not changed by the parser or the filter


def test_parser_metadata_leaves_schema_columns(monkeypatch):
    schema = BDTopoRouteSchema()
    columns = list(schema.columns)
    read = []

    def fake_read(self, layer, columns, where, use_arrow=False):
        read.append(list(columns))
        return gpd.GeoDataFrame(
            {"cleabs": pd.Series(["TRONROUT0000000000001"], dtype="string[pyarrow]")},
            geometry=[shapely.LineString([(0, 0), (1, 0)])],
        )

    monkeypatch.setattr(BDTopoParser, "_read_gpkg", fake_read)
    parser = object.__new__(BDTopoParser)
    parser.schema = schema

    parser._roads_from_gpkg(rural=False, metadata=True)
    parser._roads_from_gpkg(rural=False, metadata=False)

    assert schema.columns == columns
    assert read[0] == columns + schema.metadata_columns
    assert read[1] == columns


def test_reverse_swaps_sides_and_leaves_schema():
    schema = BDTopoRouteSchema()
    mapper = dict(schema.reverse_gauche_droite)
    f = object.__new__(BDTopoFilter)
    f.schema = schema
    df = gpd.GeoDataFrame(
        {
            "source": [1, 3],
            "target": [2, 4],
            "commune_gauche": ["13001", "13001"],
            "commune_droite": ["13055", "13055"],
            # left side 1 -> 9, right side 2 -> 10 along the geometry
            "borne_debut_gauche": ["1", "1"],
            "borne_fin_gauche": ["9", "9"],
            "borne_debut_droite": ["2", "2"],
            "borne_fin_droite": ["10", "10"],
            # left lane along the geometry, right lane both ways
            "sens_amenagement_cyclable_gauche": [True, True],
            "sens_amenagement_cyclable_droit": [None, None],
            "reversed": [True, False],
            schema.dir_vl: [True, None],
            schema.dir_velo: [False, True],
            schema.dir_transit: [None, True],
        },
        geometry=[shapely.LineString([(0, 0), (1, 0)])] * 2,
    ).astype(
        {
            "source": "int64[pyarrow]",
            "target": "int64[pyarrow]",
            "commune_gauche": "string[pyarrow]",
            "commune_droite": "string[pyarrow]",
            "borne_debut_gauche": "string[pyarrow]",
            "borne_fin_gauche": "string[pyarrow]",
            "borne_debut_droite": "string[pyarrow]",
            "borne_fin_droite": "string[pyarrow]",
            "sens_amenagement_cyclable_gauche": "bool[pyarrow]",
            "sens_amenagement_cyclable_droit": "bool[pyarrow]",
            "reversed": "bool[pyarrow]",
            schema.dir_vl: "bool[pyarrow]",
            schema.dir_velo: "bool[pyarrow]",
            schema.dir_transit: "bool[pyarrow]",
        }
    )

    res = f.reverse(df.copy(), "reversed")

    assert schema.reverse_gauche_droite == mapper
    # first row reversed
    assert (res.loc[0, "source"], res.loc[0, "target"]) == (2, 1)
    assert res.loc[0, "commune_gauche"] == "13055"
    assert res.loc[0, "commune_droite"] == "13001"
    # reversed: the old right side becomes the left side, read from its end
    bounds = [
        "borne_debut_gauche",
        "borne_fin_gauche",
        "borne_debut_droite",
        "borne_fin_droite",
    ]
    assert res.loc[0, bounds].tolist() == ["10", "2", "9", "1"]
    assert res.loc[1, bounds].tolist() == ["1", "9", "2", "10"]
    assert list(res.geometry[0].coords) == [(1, 0), (0, 0)]
    # the left lane becomes the right one, against the new geometry
    lanes = ["sens_amenagement_cyclable_gauche", "sens_amenagement_cyclable_droit"]
    assert values(res.loc[0, lanes]) == [None, False]
    assert values(res.loc[1, lanes]) == [True, None]
    assert values(
        res.loc[[0], [schema.dir_vl, schema.dir_velo, schema.dir_transit]].iloc[0]
    ) == [False, True, None]
    # second row unchanged
    assert (res.loc[1, "source"], res.loc[1, "target"]) == (3, 4)
    assert res.loc[1, "commune_gauche"] == "13001"


# -------------------------------------------------------------------------------------
# lanes


def test_fix_lanes():
    schema = BDTopoRouteSchema()
    f = object.__new__(BDTopoFilter)
    f.schema = schema
    f.data = pd.DataFrame(
        {
            schema.acces_vl: [True, None, None, False, True],
            "nombre_de_voies": [0, None, 0, 2, 2],
            "largeur_de_chaussee": [None, 1.0, 5.0, 6.0, 3.0],
        }
    ).astype(
        {
            schema.acces_vl: "bool[pyarrow]",
            "nombre_de_voies": "int16[pyarrow]",
            "largeur_de_chaussee": "double[pyarrow]",
        }
    )

    f.fix_lanes()

    # accessible and restricted (NA) arcs get at least one lane, no car access no lane
    assert values(f.data["nombre_de_voies"]) == [1, 1, 1, None, 2]
    # minimum width of 2 m per lane, unknown width unchanged
    assert values(f.data["largeur_de_chaussee"]) == [None, 2.0, 5.0, 6.0, 4.0]


# -------------------------------------------------------------------------------------
# mask_to_na


def test_mask_to_na_keeps_existing_nulls():
    s = pd.Series(
        pa.array([[1], None, [2, 3], [4]]),
        dtype=pd.ArrowDtype(pa.list_(pa.int64())),
        index=[10, 11, 12, 13],
    )
    res = mask_to_na(s, pa.array([False, False, True, False]))

    assert res.index.equals(s.index)
    assert pa.array(res.array).to_pylist() == [[1], None, None, [4]]


def test_merge_keeps_the_bounds_of_every_arc():
    # bounds are not aggregated: each numbered arc keeps them in adresse_*
    schema = BDTopoRouteSchema()
    agg = dict(schema.merge_aggregation())
    for side in schema.adresse.values():
        assert side["debut"] not in agg and side["fin"] not in agg
        assert side["identifiant_voie_ban"] in schema.merge_unique_cols_no_na()


def test_mask_to_na_masks():
    s = pd.Series(
        pa.array([[1], [2], [3]]),
        dtype=pd.ArrowDtype(pa.list_(pa.int64())),
        index=[10, 11, 12],
    )
    # numpy array, list, pandas Series, Na meaning False
    for mask in [
        np.array([True, False, False]),
        [True, False, None],
        pd.Series([True, False, None], dtype="boolean[pyarrow]"),
    ]:
        res = mask_to_na(s, mask)
        assert res.index.equals(s.index)
        assert pa.array(res.array).to_pylist() == [None, [2], [3]]


def test_mask_to_na_not_lists():
    s = pd.Series([1.5, None, 3.5], dtype="double[pyarrow]", index=[10, 11, 12])
    res = mask_to_na(s, np.array([False, False, True]))
    assert res.dtype == s.dtype
    assert res.index.equals(s.index)
    assert values(res) == [1.5, None, None]

    # numpy backed Series
    s = pd.Series([1.5, 2.5, 3.5], index=[10, 11, 12])
    res = mask_to_na(s, pa.array([True, None, False]))
    assert values(res) == [None, 2.5, 3.5]


# -------------------------------------------------------------------------------------
# bike lane names


def test_bike_lane_names_on_both_sides():
    f = object.__new__(BDTopoFilter)
    f.schema = BDTopoRouteSchema()
    lanes = [
        "Piste cyclable",
        "Bande cyclable",
        "Aménagement mixte hors voie verte",
        "Voie verte",
        None,
    ]
    f.data = pd.DataFrame(
        {"amenagement_cyclable_gauche": lanes, "amenagement_cyclable_droit": lanes},
        dtype="string[pyarrow]",
    )

    f.rename_values()

    short = ["Piste", "Bande", "Mixte", "Voie verte", None]
    assert values(f.data["amenagement_cyclable_gauche"]) == short
    assert values(f.data["amenagement_cyclable_droit"]) == short


def test_bike_lane_coherency_on_two_way_streets_only():
    f = object.__new__(BDTopoFilter)
    f.schema = BDTopoRouteSchema()
    # (car direction, left lane direction, right lane direction)
    rows = [
        ("Double sens", "Sens direct", "Sens direct"),
        ("Sens direct", "Sens direct", "Sens direct"),
        ("Double sens", "Sens direct", "Sens inverse"),
        ("Sens inverse", "Sens direct", "Sens inverse"),
        ("Double sens", "Sens inverse", "Sens inverse"),
        ("Double sens", "Double sens", None),
    ]
    f.data = pd.DataFrame(
        {
            "sens_de_circulation": [r[0] for r in rows],
            "nature_detaillee": [None] * len(rows),
            "nature_de_la_restriction": [None] * len(rows),
            "amenagement_cyclable_gauche": ["Bande cyclable"] * len(rows),
            "sens_amenagement_cyclable_gauche": [r[1] for r in rows],
            "amenagement_cyclable_droit": ["Bande cyclable"] * 5 + [None],
            "sens_amenagement_cyclable_droit": [r[2] for r in rows],
        },
        dtype="string[pyarrow]",
    )

    f.normalize_velo()

    left = values(f.data["sens_amenagement_cyclable_gauche"])
    right = values(f.data["sens_amenagement_cyclable_droit"])
    # two way: the left lane goes against the geometry
    assert (left[0], right[0]) == (False, True)
    # one way: unchanged
    assert (left[1], right[1]) == (True, True)
    # two way, lanes on the wrong sides: switched
    assert (left[2], right[2]) == (False, True)
    assert (left[3], right[3]) == (True, False)
    assert (left[4], right[4]) == (False, True)
    # both ways, no lane on the right
    assert (left[5], right[5]) == (None, None)
