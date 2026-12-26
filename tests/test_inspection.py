"""Inspection tables of the merging steps"""

import geopandas as gpd
import pandas as pd
import shapely

from urbanstreets import inspection


def frame(lines: dict) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"cleabs": list(lines)},
        geometry=[shapely.LineString(c) for c in lines.values()],
        crs=2154,
    )


def test_changes():
    before = frame({1: [(0, 0), (10, 0)], 2: [(10, 0), (20, 0)], 3: [(0, 5), (9, 5)]})
    # 1 kept, 2 cut in two, 3 dropped, 4 new
    after = frame(
        {
            1: [(0, 0), (10, 0)],
            2: [(10, 0), (15, 0)],
            22: [(15, 0), (20, 0)],
            4: [(0, 9), (5, 9)],
        }
    )
    res = inspection.changes(before, after)
    dropped = res.loc[res["statut"] == inspection.DROPPED]
    added = res.loc[res["statut"] == inspection.ADDED]
    assert sorted(dropped["cleabs"]) == ["2", "3"]
    assert sorted(added["cleabs"]) == ["2", "22", "4"]
    assert res.crs == before.crs


def test_candidates_and_table():
    geoms = [
        shapely.MultiLineString([[(0, 0), (10, 0)], [(0, 1), (10, 1)]]),
        shapely.LineString([(0, 0), (30, 0)]),
    ]
    res = inspection.candidates(geoms, [None, "length"], [[1, 2], 3], crs=2154)
    assert list(res["statut"]) == [inspection.MERGED, inspection.REFUSED]
    assert res["raison"].isna().iloc[0] and res["raison"].iloc[1] == "length"
    assert list(res["cleabs"]) == ["1,2", "3"]
    assert list(res["longueur"]) == [20, 30]
    tab = inspection.table("roundabouts", [res, None])
    assert list(tab.columns) == [*inspection.COLUMNS, "geometry"]
    assert (tab["etape"] == "roundabouts").all()
    empty = inspection.table("bus_ways", [])
    assert empty.empty and list(empty.columns) == [*inspection.COLUMNS, "geometry"]
    counts = inspection.summary({"roundabouts": tab, "bus_ways": empty})
    assert counts["nombre"].sum() == 2
    assert set(counts["statut"]) == {inspection.MERGED, inspection.REFUSED}


def test_summary_empty():
    assert inspection.summary({}).empty
    assert isinstance(inspection.summary({}), pd.DataFrame)
