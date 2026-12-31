"""Merging of the two one way branches between a road and a roundabout"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from urbanstreets import BDTopoRouteSchema
from urbanstreets.roundabouts import RoundaboutOptions, merge_roundabout_branches

SCHEMA = BDTopoRouteSchema()

# a ring turning counterclockwise, and a road from the south: the exit leaves
# the ring at b (SW), the entry joins it at a (SE), V is where they meet the road
POINTS = {
    "SW": (-10, -18, 0),
    "SE": (10, -18, 2),
    "E": (20, 0, 0),
    "N": (0, 20, 0),
    "W": (-20, 0, 0),
    "V": (0, -60, 4),
    "Z": (0, -100, 4),
    # middles of the branches, and two paths
    "Me": (5, -39, 3),
    "Mx": (-5, -39, 2),
    "Q": (30, -40, 3),
    # a node of the ring between b and a, out of the chord
    "S": (6, -22, 1),
}
NODES = {k: i + 1 for i, k in enumerate(POINTS)}
RING = [("ring1", "SW", "SE"), ("ring2", "SE", "E"), ("ring3", "E", "N")]
RING += [("ring4", "N", "W"), ("ring5", "W", "SW")]


def row(key, nodes, **values) -> dict:
    out = {
        "cleabs": key,
        SCHEMA.source: NODES[nodes[0]],
        SCHEMA.target: NODES[nodes[-1]],
        SCHEMA.nature_detaillee: None,
        SCHEMA.acces_vl: True,
        SCHEMA.acces_transit: False,
        SCHEMA.acces_velo: True,
        SCHEMA.acces_pieton: True,
        SCHEMA.dir_vl: True,
        SCHEMA.dir_transit: None,
        SCHEMA.dir_velo: True,
        SCHEMA.dir_pieton: None,
        SCHEMA.position_sol: 0,
        SCHEMA.vitesse_vl: 30,
        "nombre_de_voies": 1,
        "largeur_de_chaussee": 3.5,
        "amenagement_cyclable_gauche": None,
        "sens_amenagement_cyclable_gauche": None,
        "amenagement_cyclable_droit": None,
        "sens_amenagement_cyclable_droit": None,
        "borne_debut_gauche": "1",
        "borne_fin_gauche": "9",
        "geometry": shapely.LineString([POINTS[n] for n in nodes]),
    }
    out.update(values)
    return out


def network(rows: list[dict]) -> gpd.GeoDataFrame:
    df = gpd.GeoDataFrame(rows, crs=2154)
    bools = [SCHEMA.acces_vl, SCHEMA.acces_transit, SCHEMA.acces_velo]
    bools += [SCHEMA.acces_pieton, SCHEMA.dir_vl, SCHEMA.dir_transit]
    bools += [SCHEMA.dir_velo, SCHEMA.dir_pieton]
    bools += ["sens_amenagement_cyclable_gauche", "sens_amenagement_cyclable_droit"]
    for col in bools:
        df[col] = df[col].astype("boolean")
    df[SCHEMA.position_sol] = df[SCHEMA.position_sol].astype("Int8")
    df[SCHEMA.vitesse_vl] = df[SCHEMA.vitesse_vl].astype("Int32")
    df["nombre_de_voies"] = df["nombre_de_voies"].astype("Int16")
    for col in ["amenagement_cyclable_gauche", "amenagement_cyclable_droit"]:
        df[col] = df[col].astype("string")
    return df


def triangle(entry=None, exit_=None, approach=None, extra=()) -> gpd.GeoDataFrame:
    rows = [
        row(k, (a, b), **{SCHEMA.nature_detaillee: "Rond-point"}) for k, a, b in RING
    ]
    rows.append(row("entry", ("V", "SE"), **(entry or {})))
    rows.append(row("exit", ("SW", "V"), **{SCHEMA.vitesse_vl: 20, **(exit_ or {})}))
    rows.append(
        row("approach", ("V", "Z"), **{SCHEMA.dir_vl: None, **(approach or {})})
    )
    rows.extend(extra)
    return network(rows)


def ends_match(df: gpd.GeoDataFrame) -> bool:
    """Every node is at one point"""
    g = np.asarray(df.geometry.array)
    pts = np.r_[
        shapely.get_coordinates(shapely.get_point(g, 0)),
        shapely.get_coordinates(shapely.get_point(g, -1)),
    ]
    nodes = np.r_[df[SCHEMA.source].to_numpy(), df[SCHEMA.target].to_numpy()]
    spread = pd.DataFrame(pts, columns=["x", "y"]).groupby(nodes).agg(np.ptp)
    return bool((spread.to_numpy() < 1e-9).all())


def test_triangle():
    df = triangle()
    out, c = merge_roundabout_branches(df, SCHEMA)
    assert c["triangles"] == 1 and c["merged"] == 1
    assert set(out["cleabs"]) == {
        "ring1",
        "ring2",
        "ring3",
        "ring4",
        "ring5",
        "entry",
        "approach",
    }
    new = out.loc[out["cleabs"] == "entry"].iloc[0]
    # from V to the middle of SW-SE, both ways, the lowest speed, both lanes
    assert new[SCHEMA.source] == NODES["V"]
    assert pd.isna(new[SCHEMA.dir_vl])
    assert new[SCHEMA.vitesse_vl] == 20
    assert new["nombre_de_voies"] == 2
    assert new["largeur_de_chaussee"] == 7
    assert pd.isna(new["borne_debut_gauche"])
    end = shapely.get_point(new.geometry, -1)
    assert end.equals_exact(shapely.Point(0, -18, 1), 1e-9)
    assert shapely.get_point(new.geometry, 0).equals_exact(
        shapely.Point(POINTS["V"]), 0
    )
    # the ring arc from b to a is split at P, a new node
    ring1 = out.loc[out["cleabs"] == "ring1"]
    assert len(ring1) == 2
    assert set(ring1[SCHEMA.target]) | set(ring1[SCHEMA.source]) >= {
        NODES["SW"],
        NODES["SE"],
        new[SCHEMA.target],
    }
    used = set(df[SCHEMA.source]) | set(df[SCHEMA.target])
    assert new[SCHEMA.target] not in used
    assert ring1["borne_debut_gauche"].isna().sum() == 1
    assert ring1["borne_fin_gauche"].isna().sum() == 1
    assert ends_match(out)
    assert c["arcs_dropped"] == 3 and c["arcs_added"] == 3
    assert c["dropped_cleabs"] == ["exit"]


def test_ring_node():
    # P closer than snap to an existing node of the ring: no split
    out, c = merge_roundabout_branches(triangle(), SCHEMA, RoundaboutOptions(snap=11))
    assert c["ring_nodes"] == 1 and c["ring_split"] == 0
    assert (out["cleabs"] == "ring1").sum() == 1
    assert ends_match(out)


def test_bike_lanes():
    # entry along the traffic, a lane on its right; exit along the traffic too
    entry = {
        "amenagement_cyclable_droit": "Bande",
        "sens_amenagement_cyclable_droit": True,
    }
    exit_ = {
        "amenagement_cyclable_droit": "Piste",
        "sens_amenagement_cyclable_droit": True,
    }
    out, _ = merge_roundabout_branches(triangle(entry, exit_), SCHEMA)
    new = out.loc[out["cleabs"] == "entry"].iloc[0]
    assert new["amenagement_cyclable_droit"] == "Bande"
    assert new["sens_amenagement_cyclable_droit"] == True  # noqa: E712
    # the exit runs against the new arc: its lane goes against it
    assert new["amenagement_cyclable_gauche"] == "Piste"
    assert new["sens_amenagement_cyclable_gauche"] == False  # noqa: E712


def test_inner_lane_when_outer_is_empty():
    # the exit is drawn from V: its right side in traffic is its left side
    exit_ = {
        "geometry": shapely.LineString([POINTS["V"], POINTS["SW"]]),
        SCHEMA.source: NODES["V"],
        SCHEMA.target: NODES["SW"],
        SCHEMA.dir_vl: False,
        SCHEMA.dir_velo: False,
        "amenagement_cyclable_gauche": "Bande",
        "sens_amenagement_cyclable_gauche": None,
    }
    out, c = merge_roundabout_branches(triangle(exit_=exit_), SCHEMA)
    assert c["merged"] == 1
    new = out.loc[out["cleabs"] == "entry"].iloc[0]
    assert new["amenagement_cyclable_gauche"] == "Bande"
    assert pd.isna(new["sens_amenagement_cyclable_gauche"])
    assert pd.isna(new["amenagement_cyclable_droit"])


def test_directions_of_modes():
    # bikes ride the exit both ways: both ways on the new arc
    out, c = merge_roundabout_branches(triangle(exit_={SCHEMA.dir_velo: None}), SCHEMA)
    new = out.loc[out["cleabs"] == "entry"].iloc[0]
    assert pd.isna(new[SCHEMA.dir_velo])
    # walking: both ways on the new arc
    assert pd.isna(new[SCHEMA.dir_pieton])


@pytest.mark.parametrize(
    ("kwargs", "options", "reason"),
    [
        ({}, RoundaboutOptions(max_length=30, long_distance=0, wide_angle=0), "length"),
        ({}, RoundaboutOptions(max_distance=10, wide_angle=0), "gap"),
        ({"exit_": {SCHEMA.acces_transit: True}}, None, "access"),
        ({"entry": {SCHEMA.position_sol: 1}}, None, "level"),
        ({"approach": {SCHEMA.dir_vl: True}}, None, "approach"),
    ],
)
def test_refused(kwargs, options, reason):
    df = triangle(**kwargs)
    out, c = merge_roundabout_branches(df, SCHEMA, options)
    assert c[f"refused_{reason}"] == 1 and c["merged"] == 0
    assert len(out) == len(df)


def test_inspect():
    out, c = merge_roundabout_branches(triangle(), SCHEMA, inspect=True)
    cand = c["candidates"]
    assert len(cand) == 1 and cand["statut"].iloc[0] == "fusionne"
    assert set(cand["cleabs"].iloc[0].split(",")) == {"entry", "exit"}
    assert cand.geometry.iloc[0].geom_type == "MultiLineString"
    out2, c = merge_roundabout_branches(
        triangle(),
        SCHEMA,
        RoundaboutOptions(max_length=30, long_distance=0, wide_angle=0),
        inspect=True,
    )
    assert list(c["candidates"]["raison"]) == ["length"]
    _, c = merge_roundabout_branches(triangle(), SCHEMA)
    assert "candidates" not in c


def test_other_road_on_the_ring():
    # a road meets the ring between b and a: refused
    rows = [
        row(k, (a, b), **{SCHEMA.nature_detaillee: "Rond-point"}) for k, a, b in RING
    ]
    rows = [r for r in rows if r["cleabs"] != "ring1"]
    rows.append(row("ring1a", ("SW", "Mx"), **{SCHEMA.nature_detaillee: "Rond-point"}))
    rows.append(row("ring1b", ("Mx", "SE"), **{SCHEMA.nature_detaillee: "Rond-point"}))
    rows.append(row("side", ("Mx", "Q"), **{SCHEMA.dir_vl: None}))
    rows.append(row("entry", ("V", "SE")))
    rows.append(row("exit", ("SW", "V")))
    rows.append(row("approach", ("V", "Z"), **{SCHEMA.dir_vl: None}))
    out, c = merge_roundabout_branches(network(rows), SCHEMA)
    assert c["refused_ring"] == 1


def test_paths_on_branches():
    # branches split at their middle, where paths meet them: one between the
    # two branches, one outside
    no_car = {SCHEMA.acces_vl: False, SCHEMA.dir_vl: None, SCHEMA.dir_velo: None}
    extra = [
        row("entry2", ("Me", "SE")),
        row("exit2", ("Mx", "V")),
        row("cross", ("Me", "Mx"), **no_car),
        row("path", ("Q", "Me"), **no_car),
    ]
    df = triangle(extra=extra)
    df = df.loc[~df["cleabs"].isin(["entry", "exit"])]
    entry1 = row("entry", ("V", "Me"))
    exit1 = row("exit", ("SW", "Mx"))
    df = pd.concat([df, network([entry1, exit1])], ignore_index=True)
    out, c = merge_roundabout_branches(df, SCHEMA)
    assert c["merged"] == 1
    assert c["path_loops"] == 1 and c["loop_cleabs"] == ["cross"]
    assert c["paths_reconnected"] == 1
    assert "cross" not in set(out["cleabs"])
    # the new arc is cut where the path meets it, at the node of the path
    new = out.loc[out["cleabs"] == "entry"]
    assert len(new) == 2
    path = out.loc[out["cleabs"] == "path"].iloc[0]
    assert path[SCHEMA.target] == NODES["Me"]
    assert NODES["Me"] in set(new[SCHEMA.source]) & set(new[SCHEMA.target])
    assert ends_match(out)
    assert sorted(c["dropped_cleabs"]) == ["entry2", "exit", "exit2"]


def test_no_roundabout():
    df = triangle()
    df[SCHEMA.nature_detaillee] = None
    out, c = merge_roundabout_branches(df, SCHEMA)
    assert c["rings"] == 0 and c["merged"] == 0
    assert out is df


def test_middle_line_stops_at_the_ring():
    # the ring bulges out between b and a: the end of the middle line, the middle
    # of SW and SE, is inside the roundabout; the new arc stops where the middle
    # line crosses the ring, which is cut there
    ring = {SCHEMA.nature_detaillee: "Rond-point"}
    rows = [row(k, (a, b), **ring) for k, a, b in RING if k != "ring1"]
    rows += [row("ring1a", ("SW", "S"), **ring), row("ring1b", ("S", "SE"), **ring)]
    rows.append(row("entry", ("V", "SE")))
    rows.append(row("exit", ("SW", "V")))
    rows.append(row("approach", ("V", "Z"), **{SCHEMA.dir_vl: None}))
    out, c = merge_roundabout_branches(network(rows), SCHEMA)
    assert c["merged"] == 1
    new = out.loc[out["cleabs"] == "entry"].iloc[0]
    end = shapely.get_point(new.geometry, -1)
    # x = 0 on SW-S: 62.5 % of the arc, y = -20.5, z interpolated on the ring
    assert end.equals_exact(shapely.Point(0, -20.5, 0.625), 1e-9)
    assert shapely.get_coordinates(new.geometry)[:, 1].max() <= -20.5 + 1e-9
    ring1a = out.loc[out["cleabs"] == "ring1a"]
    assert len(ring1a) == 2
    assert new[SCHEMA.target] in set(ring1a[SCHEMA.target])
    assert ends_match(out)


def test_middle_line_does_not_reach_the_ring():
    # the ring bends inwards between b and a: the middle line ends before the
    # ring, its last point moves to its projection on the ring
    ring = {SCHEMA.nature_detaillee: "Rond-point"}
    t, t_node = (3, -15, 1), max(NODES.values()) + 1
    rows = [row(k, (a, b), **ring) for k, a, b in RING if k != "ring1"]
    rows.append(
        row(
            "ring1a",
            ("SW", "SE"),
            **ring,
            **{SCHEMA.target: t_node},
            geometry=shapely.LineString([POINTS["SW"], t]),
        )
    )
    rows.append(
        row(
            "ring1b",
            ("SW", "SE"),
            **ring,
            **{SCHEMA.source: t_node},
            geometry=shapely.LineString([t, POINTS["SE"]]),
        )
    )
    rows.append(row("entry", ("V", "SE")))
    rows.append(row("exit", ("SW", "V")))
    rows.append(row("approach", ("V", "Z"), **{SCHEMA.dir_vl: None}))
    df = network(rows)
    out, c = merge_roundabout_branches(df, SCHEMA, RoundaboutOptions(snap=0.5))
    assert c["merged"] == 1
    new = out.loc[out["cleabs"] == "entry"].iloc[0]
    end = shapely.get_point(new.geometry, -1)
    ring_line = shapely.union_all(df.loc[df["cleabs"].str.startswith("ring1")].geometry)
    assert shapely.distance(end, ring_line) < 1e-6
    projected = shapely.line_interpolate_point(
        ring_line, shapely.line_locate_point(ring_line, shapely.Point(0, -18))
    )
    assert shapely.distance(end, projected) < 1e-6
    assert ends_match(out)


def test_long_branches():
    # longer than max_length: merged when close all along, else refused
    out, c = merge_roundabout_branches(
        triangle(), SCHEMA, RoundaboutOptions(max_length=30, long_distance=40)
    )
    assert c["merged"] == 1
    out, c = merge_roundabout_branches(
        triangle(),
        SCHEMA,
        RoundaboutOptions(max_length=30, long_distance=2, wide_angle=0),
    )
    assert c["refused_length"] == 1 and c["merged"] == 0


def test_branches_on_the_same_bridge():
    up = {SCHEMA.position_sol: 1}
    out, c = merge_roundabout_branches(triangle(entry=up, exit_=up), SCHEMA)
    assert c["merged"] == 1
    assert out.loc[out["cleabs"] == "entry", SCHEMA.position_sol].tolist() == [1]


def test_wide_island_but_not_a_loop():
    """Above the limits, the branches that leave V side by side are merged, not a
    loop, whose branches leave V in opposite directions"""
    options = RoundaboutOptions(max_length=30, long_distance=2, max_distance=5)
    _, c = merge_roundabout_branches(triangle(), SCHEMA, options)
    assert c["merged"] == 1

    v, se, sw = (np.array(POINTS[k]) for k in ("V", "SE", "SW"))
    side = np.array([15, 0, 0]) * np.sign(se[0] - sw[0])
    loop = triangle(
        entry={"geometry": shapely.LineString([v, v + side, se])},
        exit_={"geometry": shapely.LineString([sw, v - side, v])},
    )
    _, c = merge_roundabout_branches(loop, SCHEMA, options)
    assert c["merged"] == 0 and c["refused_length"] == 1


def test_same_in_a_larger_network():
    # far roads, before and after: same rows, nodes and labels, the others unchanged
    df, counts = merge_roundabout_branches(triangle(), SCHEMA)
    far = network([row(f"far{i}", ["N", "Q"]) for i in range(4)])
    far[SCHEMA.source], far[SCHEMA.target] = [101, 102, 103, 104], [102, 103, 104, 105]
    whole = pd.concat([far.iloc[:2], triangle(), far.iloc[2:]], ignore_index=True)
    out, found = merge_roundabout_branches(whole, SCHEMA)
    assert found == counts
    assert out["cleabs"].tolist() == [
        "far0",
        "far1",
        *df["cleabs"][: -counts["arcs_added"]],
        "far2",
        "far3",
        *df["cleabs"][-counts["arcs_added"] :],
    ]
    # the new node comes after the largest one of the whole network
    assert out[SCHEMA.target].max() == 106 and out.index.is_unique
    near = ~out["cleabs"].str.startswith("far")
    assert shapely.equals_exact(out.geometry[near].values, df.geometry.values).all()
