"""Tests of Streets, on a small network with the attrs written by BDTopoFilter."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import pytest
import shapely

from urbanstreets import BDTopoRouteSchema, Streets
from urbanstreets.junctions import _around_nodes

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
            "source": [1, 2, 3, 2, 4, 8],
            "target": [2, 3, 4, 3, 5, 9],
            SCHEMA.acces_vl: [True, True, True, None, False, True],
            SCHEMA.acces_transit: [True, True, True, None, False, True],
            SCHEMA.acces_velo: [True, True, True, True, True, True],
            SCHEMA.acces_pieton: [True, True, True, True, True, False],
            SCHEMA.dir_vl: [None, True, False, None, None, None],
            SCHEMA.dir_transit: [None, True, None, None, None, None],
            SCHEMA.dir_velo: [None, True, False, None, None, None],
            SCHEMA.dir_pieton: [None] * 6,
            SCHEMA.vitesse_vl: [36, 72, 36, 36, None, 36],
            # urban arcs: True on any part of the arc
            SCHEMA.urbain: [True, False, None, False, False, False],
            "amenagement_cyclable_gauche": [None] * 6,
            "amenagement_cyclable_droit": [None, "Piste bidi", None, None, None, None],
            "nom_voie": ["Rue A", "Rue A", None, None, None, None],
        },
        geometry=[shapely.LineString(c) for c in lines],
        crs=2154,
    ).astype(
        {
            "source": "int64[pyarrow]",
            "target": "int64[pyarrow]",
            SCHEMA.acces_vl: "bool[pyarrow]",
            SCHEMA.acces_transit: "bool[pyarrow]",
            SCHEMA.acces_velo: "bool[pyarrow]",
            SCHEMA.acces_pieton: "bool[pyarrow]",
            SCHEMA.dir_vl: "bool[pyarrow]",
            SCHEMA.dir_transit: "bool[pyarrow]",
            SCHEMA.dir_velo: "bool[pyarrow]",
            SCHEMA.dir_pieton: "bool[pyarrow]",
            SCHEMA.vitesse_vl: "int16[pyarrow]",
            SCHEMA.urbain: "bool[pyarrow]",
            "amenagement_cyclable_gauche": "string[pyarrow]",
            "amenagement_cyclable_droit": "string[pyarrow]",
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
    assert streets.source == "source"
    assert streets.acces_vl == SCHEMA.acces_vl
    assert streets.dir_transit == SCHEMA.dir_transit
    assert streets.cyclable == "amenagement_cyclable"
    assert streets.bidi is None
    assert streets.length == "longueur"
    assert streets.data["longueur"].iloc[0] == pytest.approx(100.0)


def test_length_and_display(streets):
    assert len(streets) == len(streets.data) == 6
    assert repr(streets) == "Streets(6 arcs, crs='EPSG:2154')"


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
        pd.DataFrame({"source": [1], "extra": [1]}), how="left"
    )
    path = tmp_path / "sub" / "streets.parquet"
    streets.to_parquet(path)

    res = Streets.from_parquet(path)
    assert res.attrs == streets.attrs
    assert len(res.data) == 6


def test_unknown_mode(streets):
    with pytest.raises(ValueError, match="not supported"):
        streets.modal_access("plane")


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
    # arc 0 climbs 10 m over 100 m: 72 s at 5 km/h divided by the Tobler ratio,
    # exp(-3.5 * (0.15 - 0.05)); down, -10 % is as fast as the flat. Urban arc 0
    # ends at a crossing (node 2, degree 3) and a dead end: 1 s
    walk = streets.walk_time()
    assert walk.iloc[0] == pytest.approx(72 / np.exp(-0.35) + 1)
    assert streets.walk_time(reverse=True).iloc[0] == pytest.approx(73.0)
    assert walk.iloc[1] == pytest.approx(72.0)

    # 100 m at 15 km/h is 24 s, minus 10 % with a bike lane
    bike = streets.bike_time()
    assert bike.iloc[1] == pytest.approx(21.6)
    # arc 2 goes down 10 %: below -9 % class of the Oslo model, relative to the
    # flat (half way between the -1-0 % and 0-1 % classes); up: above 9 %
    flat = 0.0412 / 2
    assert bike.iloc[2] == pytest.approx(24 / np.exp(0.0491 - flat))
    up = streets.bike_time(reverse=True).iloc[2]
    assert up == pytest.approx(24 / np.exp(-0.4267 - flat))
    # electric bikes are less sensitive to the slope
    vae = streets.time_for_mode("vae", reverse=True).iloc[2]
    assert vae == pytest.approx(24 / np.exp(-0.3232 - 0.0196 / 2))

    # transit without car speed: 20 km/h
    assert streets.transit_time().iloc[4] == pytest.approx(100 * 3.6 / 20)
    assert pd.isna(streets.time_for_mode("vl").iloc[4])
    assert streets.time_for_mode("walk", default_speed=4).iloc[1] == pytest.approx(90)

    # both directions in df_for_mode
    walk_df = streets.df_for_mode("walk", travel_time=True)
    assert walk_df.attrs["reverse_travel_time"] == "reverse_travel_time"
    assert walk_df["reverse_travel_time"].iloc[0] == pytest.approx(73.0)


def test_crossing_penalty(streets):
    # only urban arcs: arc 0
    assert list(streets.crossing_penalty()) == [1.0, 0, 0, 0, 0, 0]

    # all arcs urban; degrees: nodes 2 and 3 are crossings (3 arcs), node 4 has 2
    streets.data[streets.urbain] = True
    assert list(streets.crossing_penalty()) == [1.0, 2.0, 1.0, 2.0, 0, 0]


def test_pedestrian_zones(streets):
    # no urban street closed to cars
    assert streets.pedestrian_zones().isna().all()
    assert streets.bike_time().iloc[4] == pytest.approx(24.0)

    # all arcs urban: arc 3 (restricted car access) and arc 4 (no car) are
    # pedestrian, in two zones; arcs 0 to 2 are open to cars, arc 5 closed to walk
    streets.data[streets.urbain] = True
    zones = streets.pedestrian_zones()
    assert zones.isna().tolist() == [True, True, True, False, False, True]
    assert sorted(zones.dropna()) == [0, 1]
    assert streets.pedestrian_zones(min_size=2).isna().all()

    # bikes at walking pace: 100 m at 5 km/h is 72 s, arc 4 has no crossing
    bike = streets.bike_time()
    assert bike.iloc[4] == pytest.approx(72.0)
    assert streets.time_for_mode("vae").iloc[4] == pytest.approx(72.0)
    assert streets.bike_time(pedestrian_speed=None).iloc[4] == pytest.approx(24.0)
    # arc 3 between two crossings: 2 s of penalty
    length = streets.data[streets.length].iloc[3]
    assert bike.iloc[3] == pytest.approx(length * 3.6 / 5 + 2)
    # other arcs unchanged
    no_limit = streets.bike_time(pedestrian_speed=None)
    assert bike.iloc[[0, 1, 2, 5]].tolist() == no_limit.iloc[[0, 1, 2, 5]].tolist()

    # a bike lane: not pedestrian, bike speed with the bonus
    streets.data.loc[4, "amenagement_cyclable_droit"] = "Piste"
    assert pd.isna(streets.pedestrian_zones().iloc[4])
    assert streets.bike_time().iloc[4] == pytest.approx(21.6)


def test_curvature(streets):
    # arc 3 goes up 50 m and down 50 m: 141.4 m for 100 m of air distance
    curvature = streets.curvature()
    assert curvature.iloc[0] == 0
    assert curvature.iloc[3] == pytest.approx(np.sqrt(2) - 1)

    # flat arc 3, no bike lane, not urban: the bike time grows with the curvature
    bike = streets.bike_time()
    length = streets.data[streets.length].iloc[3]
    flat_time = length * 3.6 / 15
    assert bike.iloc[3] == pytest.approx(flat_time * np.exp(0.2230 * (np.sqrt(2) - 1)))

    # loops get the largest curvature
    streets.data.loc[5, "geometry"] = shapely.LineString(
        [(1000, 0), (1100, 0), (1100, 100), (1000, 0)]
    )
    assert streets.curvature().iloc[5] == 1.5


def test_slope_without_z(streets):
    streets.data = streets.data.set_geometry(streets.geometry.force_2d())
    assert list(streets.slope_factor(lambda s: 1 + s, clip=0.1)) == [1.0] * 6


def test_bike_lanes_by_direction():
    df = make_data()
    lane = pd.ArrowDtype(pa.struct([("type", pa.string()), ("sens", pa.bool_())]))
    # arc 0: lane on the left against the geometry; arc 1: both ways; arc 3: on
    # the right along the geometry
    df["amenagement_cyclable_gauche"] = pd.array(
        [{"type": "Bande", "sens": False}] + [None] * 5, dtype=lane
    )
    df["amenagement_cyclable_droit"] = pd.array(
        [None, {"type": "Piste", "sens": None}, None, {"type": "Bande", "sens": True}]
        + [None] * 2,
        dtype=lane,
    )
    s = Streets(df)
    assert list(s.bike_lanes()) == [False, True, False, True, False, False]
    assert list(s.bike_lanes(reverse=True)) == [True, True, False, False, False, False]

    ratio = s.bike_time() / s.bike_time(bike_lane_bonus=0)
    assert list(ratio.round(6)) == [1, 0.9, 1, 0.9, 1, 1]
    ratio = s.bike_time(reverse=True) / s.bike_time(reverse=True, bike_lane_bonus=0)
    assert list(ratio.round(6)) == [0.9, 0.9, 1, 1, 1, 1]


def test_bike_time_single_lane_column():
    # files before 0.4.0: one bike lane column
    df = make_data().drop(columns="amenagement_cyclable_gauche")
    df = df.rename(columns={"amenagement_cyclable_droit": "amenagement_cyclable"})
    df.attrs = make_data().attrs
    bike = Streets(df).bike_time()
    assert bike.iloc[1] == pytest.approx(21.6)


def test_bike_lanes_old_struct_column():
    # files before 0.3: one struct column of the sides, lists of values, no sens
    side = pa.struct(
        [
            ("debut", pa.list_(pa.float32())),
            ("fin", pa.list_(pa.float32())),
            ("valeur", pa.list_(pa.string())),
        ]
    )
    lanes = {"debut": [0.0], "fin": [1.0], "valeur": ["Piste"]}
    df = make_data().drop(
        columns=["amenagement_cyclable_gauche", "amenagement_cyclable_droit"]
    )
    df["amenagement_cyclable"] = pd.array(
        [None, {"gauche": lanes, "droite": None}] + [None] * 4,
        dtype=pd.ArrowDtype(pa.struct([("gauche", side), ("droite", side)])),
    )
    df.attrs = make_data().attrs
    s = Streets(df)
    # any lane, usable both ways
    assert list(s.bike_lanes()) == [False, True, False, False, False, False]
    assert list(s.bike_lanes(reverse=True)) == list(s.bike_lanes())
    assert s.bike_time().iloc[1] == pytest.approx(21.6)


# -------------------------------------------------------------------------------------
# simplification and metrics


def test_simplification(streets):
    assert len(set(streets.components())) == 2

    streets.drop_deadend_loops()
    # parallel arcs 1 and 3, between 2 and 3 of degree 3: kept
    assert list(streets.data.index) == [0, 1, 2, 3, 4, 5]

    streets.filter_components(0)
    assert list(streets.data.index) == [0, 1, 2, 3, 4]

    streets.data = pd.concat([streets.data, streets.data.iloc[[0]].assign(target=1)])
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
    strokes = streets.strokes(angle_threshold=0)
    assert strokes.name == "stroke"
    assert list(strokes.index) == list(streets.data.index)
    assert list(strokes) == [0, 0, 0, 1, 0, 2]

    # 90 is not above 100: arc 4 is a stroke of its own
    assert list(streets.strokes(angle_threshold=100)) == [0, 0, 0, 1, 2, 3]


def test_strokes_mask(streets):
    # without arc 1, arc 3 links arcs 0 and 2 at 135
    strokes = streets.strokes(angle_threshold=0, mask=streets.data.index != 1)
    assert list(strokes.index) == [0, 2, 3, 4, 5]
    assert list(strokes) == [0, 0, 0, 0, 1]


def test_strokes_loop_and_repeated_vertex(streets):
    df = streets.data
    # a repeated last vertex is skipped
    df.loc[0, "geometry"] = shapely.LineString([(0, 0), (100, 0), (100, 0)])
    # a loop at node 9, never linked to itself
    loop = df.iloc[[5]].copy()
    loop.index = [6]
    loop["source"], loop["target"] = 9, 9
    loop["geometry"] = [
        shapely.LineString([(1100, 0), (1150, 50), (1150, -50), (1100, 0)])
    ]
    streets.data = pd.concat([df, loop])

    strokes = streets.strokes(angle_threshold=0)
    assert list(strokes.loc[[0, 1, 2, 3, 4]]) == [0, 0, 0, 1, 0]
    # node 9: arc 5 ends at 180 - 45 from both ends of the loop; ties choose the
    # first end of the loop, then the loop is linked once
    assert strokes.loc[5] == strokes.loc[6]


def test_strokes_dual_carriageway():
    # two one way arcs of opposite directions on each of two parts of a middle
    # line, a side road at their common node: equal angles, each arc continues
    # with the arc of its own direction
    df = make_data().iloc[[1, 1, 1, 1, 0]].reset_index(drop=True)
    west, east = [(0, 0, 0), (100, 0, 0)], [(100, 0, 0), (200, 0, 0)]
    df["geometry"] = [
        shapely.LineString(g)
        for g in (west, east, west, east, [(100, 0, 0), (100, 100, 0)])
    ]
    df["source"], df["target"] = [1, 2, 1, 2, 2], [2, 3, 2, 3, 4]
    df[SCHEMA.dir_vl] = pd.array([False, True, True, False, None], dtype="boolean")
    strokes = Streets(df).strokes()
    assert strokes[1] == strokes[2] and strokes[0] == strokes[3]
    assert strokes[0] != strokes[1]
    assert strokes[4] not in {strokes[0], strokes[1]}


def test_strokes_errors(streets):
    streets.data.loc[5, "geometry"] = shapely.LineString([(1000, 0), (1000, 0)])
    with pytest.raises(ValueError, match="single distinct vertex"):
        streets.strokes()


def zone_streets(walk: bool) -> Streets:
    """Pedestrian (or bike only) arcs A-B, B-C, B-D, C-F, and a car street C-E.

    Nodes: A 10, B 11, C 12, D 13, E 14, F 15; B and C have degree 3, every street
    is urban.
    """
    df = make_data().iloc[[0] * 5].reset_index(drop=True)
    df["source"] = pd.array([10, 11, 11, 12, 12], dtype="int64[pyarrow]")
    df["target"] = pd.array([11, 12, 13, 14, 15], dtype="int64[pyarrow]")
    car = [False, False, False, True, False]
    df[SCHEMA.acces_vl] = pd.array(car, dtype="bool[pyarrow]")
    df[SCHEMA.acces_pieton] = pd.array(
        [walk if not c else True for c in car], dtype="bool[pyarrow]"
    )
    df[SCHEMA.acces_velo] = pd.array([True] * 5, dtype="bool[pyarrow]")
    df.attrs = make_data().attrs
    return Streets(df)


def test_crossing_penalty_zones():
    s = zone_streets(walk=True)
    # zone of 4 pedestrian arcs: B is free of cars, C has the car street
    assert list(s.crossing_penalty(zone_size=3)) == [0, 1, 0, 1, 1]
    assert list(s.crossing_penalty(zone_size=5)) == [1, 2, 1, 1, 1]
    assert list(s.crossing_penalty(zone_size=None)) == [1, 2, 1, 1, 1]

    # bike only arcs: a zone for bikes, not for walk
    s = zone_streets(walk=False)
    assert list(s.crossing_penalty(zone_size=3)) == [1, 2, 1, 1, 1]
    assert list(s.crossing_penalty(mode="velo", zone_size=3)) == [0, 1, 0, 1, 1]


def test_strokes_through_a_roundabout():
    # two roads facing each other across a roundabout, and a third one aside
    df = make_data().iloc[[1] * 7].reset_index(drop=True)
    ring = [(0, -10, 0), (10, 0, 0), (0, 10, 0), (-10, 0, 0)]
    geoms = [shapely.LineString([ring[i], ring[(i + 1) % 4]]) for i in range(4)]
    geoms += [
        shapely.LineString([(10, 0, 0), (100, 0, 0)]),
        shapely.LineString([(-10, 0, 0), (-100, 0, 0)]),
        shapely.LineString([(0, 10, 0), (0, 100, 0)]),
    ]
    df["geometry"] = geoms
    df["source"] = pd.array([1, 2, 3, 4, 2, 4, 3], dtype="int64[pyarrow]")
    df["target"] = pd.array([2, 3, 4, 1, 5, 6, 7], dtype="int64[pyarrow]")
    df["nature_detaillee"] = ["Rond-point"] * 4 + [None] * 3
    strokes = Streets(df).strokes()
    assert strokes[4] == strokes[5]
    assert len(set(strokes[:4])) == 1
    assert len({strokes[0], strokes[4], strokes[6]}) == 3
    without = Streets(df).strokes(roundabouts=False)
    assert without[4] != without[5]


def test_strokes_roundabout_threshold():
    # two roads at 150 degrees, across a roundabout or at an ordinary node
    df = make_data().iloc[[1] * 5].reset_index(drop=True)
    a, b, c = (10, 0, 0), (-8.66, 5, 0), (0, -10, 0)
    df["geometry"] = [
        shapely.LineString([a, b]),
        shapely.LineString([b, c]),
        shapely.LineString([c, a]),
        shapely.LineString([a, (100, 0, 0)]),
        shapely.LineString([b, (-86.6, 50, 0)]),
    ]
    df["source"] = pd.array([1, 2, 3, 1, 2], dtype="int64[pyarrow]")
    df["target"] = pd.array([2, 3, 1, 4, 5], dtype="int64[pyarrow]")
    df["nature_detaillee"] = ["Rond-point"] * 3 + [None] * 2
    strokes = Streets(df).strokes()
    assert strokes[3] == strokes[4]
    strokes = Streets(df).strokes(roundabout_threshold=160)
    assert strokes[3] != strokes[4]

    # an ordinary node keeps angle_threshold, with or without a roundabout
    bend = df.iloc[[0, 1, 2, 3, 4]].copy()
    bend.loc[3, "geometry"] = shapely.LineString([(200, 0, 0), (300, 0, 0)])
    bend.loc[4, "geometry"] = shapely.LineString([(200, 0, 0), (113.4, 50, 0)])
    bend["source"] = pd.array([1, 2, 3, 6, 6], dtype="int64[pyarrow]")
    strokes = Streets(bend).strokes()
    assert strokes[3] != strokes[4]
    assert Streets(bend).strokes(angle_threshold=140)[[3, 4]].nunique() == 1


def test_a_junction_cut_by_a_street_keeps_its_nodes():
    # two nodes of a group, on both sides of a street, and a corner without node
    whole = shapely.box(0, 0, 50, 10).difference(shapely.box(30, 0, 38, 10))
    corner = shapely.box(60, 0, 65, 5)
    polygons = np.array([None, whole.union(corner), shapely.box(100, 0, 110, 10)])
    # the last node of the first group is under a building
    nodes = shapely.points([(5, 5), (5, 5), (45, 5), (90, 90), (105, 5)])

    count, parts = _around_nodes(polygons, nodes, np.array([1, 1, 1, 1, 2]))

    assert count.tolist() == [3, 1, 1]
    assert [x.bounds[0] for x in parts] == [0, 38, 100]


def test_parquet_is_read_by_geopandas_with_nested_columns(streets, tmp_path):
    """Without the arguments that from_parquet gives to geopandas."""
    nested = pd.ArrowDtype(pa.struct([("type", pa.string())]))
    values = [{"type": "a"}] * len(streets.data)
    streets.data["voie"] = pd.Series(values, index=streets.data.index, dtype=nested)
    streets.to_parquet(tmp_path / "a.parquet")
    name = streets.geometry_name
    assert gpd.read_parquet(tmp_path / "a.parquet")["voie"].iloc[0] == {"type": "a"}
    part = gpd.read_parquet(tmp_path / "a.parquet", columns=[streets.source, name])
    assert len(part) == len(streets.data)
