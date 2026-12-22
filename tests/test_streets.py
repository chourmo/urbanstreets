"""Tests of Streets, on a small network with the attrs written by BDTopoFilter."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pytest
import shapely

from urbanstreets import BDTopoRouteSchema, Streets

SCHEMA = BDTopoRouteSchema()


def values(s: pd.Series) -> list:
    """Values of a Series, with None for NA so that lists can be compared."""
    return [None if pd.isna(x) else x for x in s]


def make_data() -> gpd.GeoDataFrame:
    """Arcs 1 -> 2 -> 3 -> 4, a parallel arc 2 -> 3, and an isolated arc 8 -> 9.

    Arc 0: two ways for cars; arc 1: one way along the geometry; arc 2: one way
    against it; arc 3: restricted car access, parallel to arc 1; arc 4: path, no
    car; arc 5: isolated.
    """
    lines = [
        [(0, 0, 0), (100, 0, 10)],
        [(100, 0, 10), (200, 0, 10)],
        [(200, 0, 10), (300, 0, 0)],
        [(100, 0, 10), (150, 50, 10), (200, 0, 10)],
        [(300, 0, 0), (300, 100, 0)],
        [(1000, 0, 0), (1100, 0, 0)],
    ]
    df = gpd.GeoDataFrame(
        {
            "from": [1, 2, 3, 2, 4, 8],
            "to": [2, 3, 4, 3, 5, 9],
            SCHEMA.acces_vl: [True, True, True, None, False, True],
            SCHEMA.acces_transit: [True, True, True, None, False, True],
            SCHEMA.acces_velo: [True, True, True, True, True, True],
            SCHEMA.acces_pieton: [True, True, True, True, True, False],
            SCHEMA.dir_vl: [None, True, False, None, None, None],
            SCHEMA.dir_transit: [None, True, None, None, None, None],
            SCHEMA.dir_velo: [None, True, False, None, None, None],
            SCHEMA.dir_pieton: [None] * 6,
            SCHEMA.vitesse_vl: [36, 72, 36, 36, None, 36],
            # urban arcs: a struct, null if not urban
            SCHEMA.urbain: [
                {"debut": [0.0], "fin": [1.0]},
                None,
                None,
                None,
                None,
                None,
            ],
            "amenagement_cyclable": [None, "Piste bidi", None, None, None, None],
            "nom_voie": ["Rue A", "Rue A", None, None, None, None],
        },
        geometry=[shapely.LineString(c) for c in lines],
        crs=2154,
    ).astype(
        {
            "from": "int64[pyarrow]",
            "to": "int64[pyarrow]",
            SCHEMA.acces_vl: "bool[pyarrow]",
            SCHEMA.acces_transit: "bool[pyarrow]",
            SCHEMA.acces_velo: "bool[pyarrow]",
            SCHEMA.acces_pieton: "bool[pyarrow]",
            SCHEMA.dir_vl: "bool[pyarrow]",
            SCHEMA.dir_transit: "bool[pyarrow]",
            SCHEMA.dir_velo: "bool[pyarrow]",
            SCHEMA.dir_pieton: "bool[pyarrow]",
            SCHEMA.vitesse_vl: "int16[pyarrow]",
            "amenagement_cyclable": "string[pyarrow]",
            "nom_voie": "string[pyarrow]",
        }
    )
    df.attrs = SCHEMA.attrs()
    df.attrs["crs"] = "EPSG:2154"
    return df


@pytest.fixture
def streets() -> Streets:
    return Streets(make_data())


# -------------------------------------------------------------------------------------
# init and files


def test_init_reads_attrs(streets):
    assert streets.source == "from"
    assert streets.acces_vl == SCHEMA.acces_vl
    assert streets.dir_transit == SCHEMA.dir_transit
    assert streets.cyclable == "amenagement_cyclable"
    assert streets.bidi is None
    assert streets.length == "length"
    assert streets.data["length"].iloc[0] == pytest.approx(100.0)


def test_init_errors():
    df = make_data()
    df.attrs = {}
    with pytest.raises(ValueError, match="BDTopoFilter"):
        Streets(df)

    df = make_data().drop(columns=[SCHEMA.dir_velo])
    with pytest.raises(ValueError, match="is not a column"):
        Streets(df)


def test_parquet_keeps_attrs(streets, tmp_path):
    # merging loses the attrs of the data, to_parquet writes them again
    streets.data = streets.data.merge(
        pd.DataFrame({"from": [1], "extra": [1]}), how="left"
    )
    path = tmp_path / "sub" / "streets.parquet"
    streets.to_parquet(path)

    res = Streets.from_parquet(path)
    assert res.attrs == streets.attrs
    assert len(res.data) == 6


def test_unknown_mode(streets):
    with pytest.raises(ValueError, match="not supported"):
        streets.modal_access("train")


# -------------------------------------------------------------------------------------
# access and direction


def test_directions(streets):
    assert values(streets.is_forward("vl")) == [True, True, False, True, True, True]
    assert values(streets.is_backward("vl")) == [True, False, True, True, True, True]
    # transit can use the bus lane of arc 2 both ways
    assert values(streets.is_backward("tc"))[2] is True


def test_access(streets):
    assert values(streets.is_public_acces("vl")) == [
        True,
        True,
        True,
        False,
        False,
        True,
    ]
    assert values(streets.is_full_acces("vl")) == [True, True, True, True, False, True]


def test_df_for_mode(streets):
    df = streets.df_for_mode("vl", travel_time=True)
    assert list(df.index) == [0, 1, 2, 5]
    assert df.attrs["direction"] == SCHEMA.dir_vl
    # 100 m at 36 km/h
    assert df["travel_time"].iloc[0] == pytest.approx(10.0)

    df = streets.df_for_mode("vl", restricted=True)
    assert list(df.index) == [0, 1, 2, 3, 5]


def test_graph_for_mode(streets):
    graph = streets.graph_for_mode("vl")
    assert isinstance(graph, pg.GeoPandasGraph)

    # from 1: arc 0 (10 s at 36 km/h), then arc 1 one way along its geometry
    # (5 s at 72 km/h); arc 2 is one way against its geometry, 4 -> 3
    res = graph.reach(pd.Series(0.0, index=[1]))
    assert res.to_dict() == pytest.approx({1: 0.0, 2: 10.0, 3: 15.0})

    res = graph.reach(pd.Series(0.0, index=[4]))
    assert res.to_dict() == pytest.approx({4: 0.0, 3: 10.0})


# -------------------------------------------------------------------------------------
# times


def test_times(streets):
    # 100 m at 5 km/h is 72 s, plus 2 s on the urban arc
    walk = streets.walk_time()
    assert walk.iloc[0] == pytest.approx(74.0)
    assert walk.iloc[1] == pytest.approx(72.0)

    # 100 m at 15 km/h is 24 s, minus 10 % with a bike lane
    bike = streets.bike_time()
    assert bike.iloc[1] == pytest.approx(21.6)
    assert bike.iloc[2] == pytest.approx(24.0)

    # transit without car speed: 20 km/h
    assert streets.transit_time().iloc[4] == pytest.approx(100 * 3.6 / 20)
    assert pd.isna(streets.time_for_mode("vl").iloc[4])
    assert streets.time_for_mode("walk", default_speed=4).iloc[1] == pytest.approx(90)


def test_bike_time_unmerged_columns():
    df = make_data().rename(
        columns={"amenagement_cyclable": "amenagement_cyclable_droit"}
    )
    df.attrs = make_data().attrs
    bike = Streets(df).bike_time()
    assert bike.iloc[1] == pytest.approx(21.6)


# -------------------------------------------------------------------------------------
# simplification and metrics


def test_simplification(streets):
    assert len(set(streets.components())) == 2

    streets.drop_deadend_loops()
    # parallel arcs 1 and 3, between 2 and 3 of degree 3: kept
    assert list(streets.data.index) == [0, 1, 2, 3, 4, 5]

    streets.filter_components(0)
    assert list(streets.data.index) == [0, 1, 2, 3, 4]

    streets.data = pd.concat([streets.data, streets.data.iloc[[0]].assign(to=1)])
    streets.drop_self_loops()
    assert len(streets.data) == 5


def test_drop_deadend_loops():
    df = make_data()
    # arc 3 joins 2 and 3 as arc 1; node 4 is now a dead end, and arc 2 a
    # parallel arc of a new arc 3 -> 4
    extra = df.iloc[[2]].copy()
    extra.index = [6]
    s = Streets(pd.concat([df, extra]))
    s.drop_deadend_loops()
    # parallel arcs 2 and 6 between 3 and 4, node 4 of degree 3: kept; arcs 1 and
    # 3 between 2 and 3: kept
    assert len(s.data) == 7

    s = Streets(df.iloc[[0, 1, 3]])
    s.drop_deadend_loops()
    # node 3 has degree 2 (arcs 1 and 3 only): both parallel arcs dropped
    assert list(s.data.index) == [0]


def test_metrics(streets):
    streets.add_azimuth()
    streets.add_sinuosity()
    streets.add_slope()
    assert streets.data["azimuth"].iloc[0] == 90
    assert streets.data["sinuosity"].iloc[0] == 100
    assert streets.data["pente_positive"].iloc[0] == pytest.approx(10.0)
    assert np.isfinite(streets.data["pente_negative"].iloc[2])


# -------------------------------------------------------------------------------------
# continuity


def test_strokes(streets):
    # node 2: arc 0 continues straight into arc 1 (180), arc 3 leaves at 135 from
    # arc 0 but arc 0 prefers arc 1; node 3: same for arcs 1, 2 and 3; node 4:
    # arcs 2 and 4 at 90
    strokes = streets.strokes()
    assert strokes.name == "stroke"
    assert list(strokes.index) == list(streets.data.index)
    assert list(strokes) == [0, 0, 0, 1, 0, 2]

    # 90 is not above 100: arc 4 is a stroke of its own
    assert list(streets.strokes(angle_threshold=100)) == [0, 0, 0, 1, 2, 3]


def test_strokes_mask(streets):
    # without arc 1, arc 3 links arcs 0 and 2 at 135
    strokes = streets.strokes(mask=streets.data.index != 1)
    assert list(strokes.index) == [0, 2, 3, 4, 5]
    assert list(strokes) == [0, 0, 0, 0, 1]


def test_strokes_loop_and_repeated_vertex(streets):
    df = streets.data
    # a repeated last vertex is skipped
    df.loc[0, "geometry"] = shapely.LineString([(0, 0), (100, 0), (100, 0)])
    # a loop at node 9, never linked to itself
    loop = df.iloc[[5]].copy()
    loop.index = [6]
    loop["from"], loop["to"] = 9, 9
    loop["geometry"] = [
        shapely.LineString([(1100, 0), (1150, 50), (1150, -50), (1100, 0)])
    ]
    streets.data = pd.concat([df, loop])

    strokes = streets.strokes()
    assert list(strokes.loc[[0, 1, 2, 3, 4]]) == [0, 0, 0, 1, 0]
    # node 9: arc 5 ends at 180 - 45 from both ends of the loop; ties choose the
    # first end of the loop, then the loop is linked once
    assert strokes.loc[5] == strokes.loc[6]


def test_strokes_errors(streets):
    streets.data.loc[5, "geometry"] = shapely.LineString([(1000, 0), (1000, 0)])
    with pytest.raises(ValueError, match="single distinct vertex"):
        streets.strokes()
