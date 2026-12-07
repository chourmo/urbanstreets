"""Tests of BDTopoFilter.set_walk_acces with restricted and no-access zones."""

import geopandas as gpd
import pandas as pd
import shapely

from urbanstreets import BDTopoFilter, BDTopoRouteSchema

SCHEMA = BDTopoRouteSchema()
WALK = SCHEMA.acces_pieton

NO_ACCESS = gpd.GeoSeries([shapely.box(0, 0, 100, 100)])
RESTRICTED = gpd.GeoSeries([shapely.box(200, 0, 300, 100)])


def segment(x: float) -> shapely.LineString:
    return shapely.LineString([(x, 50), (x + 10, 50)])


def walk_values(f: BDTopoFilter) -> list:
    """Walk access values, with None for NA so that lists can be compared."""
    return [None if pd.isna(x) else x for x in f.data[WALK]]


def make_filter(arcs: list[tuple[str, float]]) -> BDTopoFilter:
    """A BDTopoFilter holding arcs of (nature, x position), without reading files.

    Index starts at 10 to check that the zone mask follows positions, not labels.
    """
    n = len(arcs)
    f = object.__new__(BDTopoFilter)
    f.schema = SCHEMA
    f.data = gpd.GeoDataFrame(
        {
            "nature": [a[0] for a in arcs],
            WALK: ["Libre"] * n,
            SCHEMA.acces_vl: [False] * n,
            "type_autoroutier": [None] * n,
            SCHEMA.nature_detaillee: [None] * n,
            SCHEMA.vitesse_vl: [None] * n,
        },
        geometry=[segment(a[1]) for a in arcs],
        index=range(10, 10 + n),
    ).astype(
        {
            "nature": "string[pyarrow]",
            WALK: "string[pyarrow]",
            SCHEMA.acces_vl: "boolean[pyarrow]",
            "type_autoroutier": "boolean[pyarrow]",
            SCHEMA.nature_detaillee: "string[pyarrow]",
            SCHEMA.vitesse_vl: "int32[pyarrow]",
        }
    )
    return f


def test_walk_access_by_zone():
    f = make_filter(
        [
            ("Sentier", 40),  # in the no-access zone
            ("Sentier", 240),  # in the restricted zone
            ("Sentier", 500),  # outside both zones
            ("Route à 1 chaussée", 40),  # in the no-access zone, not a sentier
        ]
    )
    f.set_walk_acces(RESTRICTED, NO_ACCESS)
    assert walk_values(f) == [False, None, True, True]


def test_walk_access_without_zones():
    f = make_filter([("Sentier", 40), ("Sentier", 240)])
    f.set_walk_acces(None, None)
    assert walk_values(f) == [True, True]


def test_within_zones_partly_inside():
    # a segment crossing the zone border is not contained in it
    f = make_filter([("Sentier", 40), ("Sentier", 95), ("Sentier", 500)])
    mask = BDTopoFilter.within_zones(f.data, NO_ACCESS)
    assert mask.index.equals(f.data.index)
    assert mask.tolist() == [True, False, False]
