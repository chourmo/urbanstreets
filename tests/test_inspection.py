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
    assert res.crs.to_epsg() == 2154


def test_table():
    before = frame({1: [(0, 0), (10, 0)], 2: [(10, 0), (20, 0)], 3: [(0, 5), (9, 5)]})
    after = frame(
        {
            1: [(0, 0), (10, 0)],
            2: [(10, 0), (15, 0)],
            22: [(15, 0), (20, 0)],
            4: [(0, 9), (5, 9)],
        }
    )
    lines = shapely.LineString([(0, 0), (30, 0)])
    # 1 in a merged candidate and in a refused one, 2 in a refused one
    found = inspection.candidates(
        [lines] * 4,
        ["length", None, "access", "short"],
        [[1, 2], 1, 2, []],
        crs=2154,
    )
    tab, new = inspection.table("roundabouts", found, before, after)
    assert list(tab.columns) == [*inspection.COLUMNS, "geometry"]
    tab = tab.set_index("cleabs")
    assert sorted(tab.index) == ["1", "2", "22", "3", "4"]
    assert tab.loc["1", "statut"] == inspection.MERGED
    assert tab.loc["1", "refus"] == "length" and pd.isna(tab.loc["1", "raison"])
    assert tab.loc["2", "statut"] == inspection.REFUSED
    assert (
        tab.loc["2", "raison"] == "length" and tab.loc["2", "refus"] == "length,access"
    )
    assert tab.loc["3", "statut"] == inspection.DROPPED
    assert tab.loc["4", "statut"] == inspection.ADDED
    assert tab.loc["22", "statut"] == inspection.ADDED
    # the geometry before the step, the new one for the arcs added
    assert tab.geometry["2"].length == 10
    new = new.set_index("cleabs")
    assert sorted(new.index) == ["2", "22", "4"]
    assert new.loc["2", "statut"] == inspection.MODIFIED
    assert new.geometry["2"].length == 5
    empty, empty_new = inspection.table("bus_ways", None, before, before)
    assert empty.empty and empty_new.empty
    assert list(empty.columns) == [*inspection.COLUMNS, "geometry"]
    counts = inspection.summary(
        {"roundabouts": tab.reset_index(), "bus_ways": empty, "bus_ways_nouveau": new}
    )
    assert counts["nombre"].sum() == 5


def test_summary_empty():
    assert inspection.summary({}).empty
    assert isinstance(inspection.summary({}), pd.DataFrame)
