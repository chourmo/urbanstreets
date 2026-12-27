"""Tests of the car access and speed rules of BDTopoFilter for a BDTopo speed of 0."""

import geopandas as gpd
import pandas as pd
import shapely

from urbanstreets import BDTopoFilter, BDTopoRouteSchema

SCHEMA = BDTopoRouteSchema()
VL = SCHEMA.acces_vl
SPEED = SCHEMA.vitesse_vl


def values(s: pd.Series) -> list:
    """Values of a Series, with None for NA so that lists can be compared."""
    return [None if pd.isna(x) else x for x in s]


def make_filter(rows: list[dict]) -> BDTopoFilter:
    """A BDTopoFilter holding a chain of arcs 0 -> 1 -> 2..., without reading files.

    Each row gives the BDTopo car access and speed, and optionally the nature,
    importance, urbain and largeur_de_chaussee columns.
    """
    n = len(rows)
    f = object.__new__(BDTopoFilter)
    f.schema = SCHEMA
    f.data = gpd.GeoDataFrame(
        {
            SCHEMA.source: range(n),
            SCHEMA.target: range(1, n + 1),
            VL: [r[VL] for r in rows],
            SPEED: [r[SPEED] for r in rows],
            "nature": [r.get("nature", "Route à 1 chaussée") for r in rows],
            "importance": [r.get("importance", 5) for r in rows],
            "urbain": [r.get("urbain") for r in rows],
            "largeur_de_chaussee": [r.get("largeur_de_chaussee") for r in rows],
            "reserve_aux_bus": [r.get("reserve_aux_bus") for r in rows],
            "nature_de_la_restriction": [None] * n,
        },
        geometry=[shapely.LineString([(i, 0), (i + 1, 0)]) for i in range(n)],
    ).astype(
        {
            VL: "string[pyarrow]",
            SPEED: "int32[pyarrow]",
            "nature": "string[pyarrow]",
            "importance": "int8[pyarrow]",
            "urbain": "boolean[pyarrow]",
            "largeur_de_chaussee": "float64[pyarrow]",
            "reserve_aux_bus": "string[pyarrow]",
            "nature_de_la_restriction": "string[pyarrow]",
        }
    )
    return f


def test_zero_speed_is_restricted():
    f = make_filter(
        [
            {VL: "Libre", SPEED: 30},
            {VL: "Libre", SPEED: 30},
            {VL: "Libre", SPEED: 0},  # barrier: restricted
            {VL: "Libre", SPEED: 20, "urbain": True},  # behind the barrier
            {VL: "Restreint aux ayants droit", SPEED: 0},
            {VL: "Physiquement impossible", SPEED: 0},
        ]
    )
    f.set_vl_acces()
    assert values(f.data[VL]) == [True, True, None, None, None, False]
    # walk and bike copy the restriction given by BDTopo only
    assert values(f.restricted_vl) == [False, False, False, False, True, False]

    f.fix_speed()
    # raw speed of importance 5, rural: 55
    assert values(f.data[SPEED]) == [30, 30, 55, 20, 55, None]


def test_bus_speed():
    restricted = "Restreint aux ayants droit"
    f = make_filter(
        [
            {VL: "Libre", SPEED: 30},
            {VL: restricted, SPEED: 0, "reserve_aux_bus": "Double sens"},
            {VL: restricted, SPEED: 25, "reserve_aux_bus": "Double sens"},
        ]
    )
    f.set_vl_acces()
    f.fix_speed()
    f.set_transit_acces()
    # closed to cars, open to buses, with a speed: raw speed of importance 5 if 0
    assert values(f.data[VL]) == [True, False, False]
    assert values(f.data[SCHEMA.acces_transit]) == [True, True, True]
    assert values(f.data[SPEED]) == [30, 55, 25]


def test_open_street_with_bus_lane():
    # a street open to cars with a bus reservation stays open to cars
    f = make_filter(
        [
            {VL: "Libre", SPEED: 30},
            {VL: "Libre", SPEED: 25, "reserve_aux_bus": "Sens inverse"},
        ]
    )
    f.set_vl_acces()
    assert values(f.data[VL]) == [True, True]
    assert list(f.bus_on_road) == [False]


def test_raw_speed_rules():
    f = make_filter(
        [
            {VL: "Libre", SPEED: 0, "nature": "Route empierrée"},
            {VL: "Libre", SPEED: 0, "nature": "Chemin"},
            {VL: "Libre", SPEED: 0, "importance": 6},
            {VL: "Libre", SPEED: 0, "largeur_de_chaussee": 2.5},
            {VL: "Libre", SPEED: 0, "nature": "Type autoroutier", "importance": 1},
            {VL: "Libre", SPEED: 0, "nature": "Rond-point", "importance": 3},
            {VL: "Libre", SPEED: 0, "nature": "Bretelle", "importance": 2},
            {VL: "Libre", SPEED: 0, "nature": "Bretelle", "importance": 5},
            {VL: "Libre", SPEED: 0, "importance": 3, "urbain": True},
            {VL: "Libre", SPEED: 0, "importance": None},
        ]
    )
    assert list(f.raw_speed(f.data)) == [10, 1, 10, 10, 105, 25, 60, 55, 50, 0]

    # fix_speed raises the speeds under min_speed
    f.data[VL] = None
    f.data[VL] = f.data[VL].astype("boolean[pyarrow]")
    f.fix_speed()
    assert values(f.data[SPEED]) == [10, 10, 10, 10, 105, 25, 60, 55, 50, 10]
