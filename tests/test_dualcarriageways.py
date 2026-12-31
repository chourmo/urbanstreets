"""Merging of dual carriageways, eyes and one way roads between two roundabouts"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from urbanstreets import BDTopoRouteSchema
from urbanstreets.dualcarriageways import (
    DUAL_COLUMN,
    DualCarriagewayOptions,
    merge_dual_carriageways,
)

SCHEMA = BDTopoRouteSchema()


def row(key, points, nodes, **values) -> dict:
    """An arc open to cars, along its geometry only unless dir_vl is given"""
    out = {
        "cleabs": key,
        SCHEMA.source: nodes[0],
        SCHEMA.target: nodes[1],
        SCHEMA.nom_rue: None,
        SCHEMA.nature_detaillee: None,
        "chaussee_separee": False,
        "type_autoroutier": False,
        SCHEMA.acces_vl: True,
        SCHEMA.dir_vl: True,
        SCHEMA.dir_transit: True,
        SCHEMA.dir_velo: True,
        SCHEMA.dir_pieton: None,
        SCHEMA.vitesse_vl: 50,
        "amenagement_cyclable_gauche": None,
        "sens_amenagement_cyclable_gauche": None,
        "amenagement_cyclable_droit": None,
        "sens_amenagement_cyclable_droit": None,
        "borne_debut_gauche": "1",
        "borne_fin_gauche": "9",
        "geometry": shapely.LineString(points),
    }
    out.update(values)
    return out


def two_way(key, points, nodes, **values) -> dict:
    both = {SCHEMA.dir_vl: None, SCHEMA.dir_transit: None, SCHEMA.dir_velo: None}
    return row(key, points, nodes, **{**both, **values})


def network(rows: list[dict]) -> gpd.GeoDataFrame:
    df = gpd.GeoDataFrame(rows, crs=2154)
    bools = [SCHEMA.acces_vl, SCHEMA.dir_vl, SCHEMA.dir_transit, SCHEMA.dir_velo]
    bools += [SCHEMA.dir_pieton, "chaussee_separee", "type_autoroutier"]
    bools += ["sens_amenagement_cyclable_gauche", "sens_amenagement_cyclable_droit"]
    for col in bools:
        df[col] = df[col].astype("boolean")
    df[SCHEMA.vitesse_vl] = df[SCHEMA.vitesse_vl].astype("Int32")
    for col in [SCHEMA.nom_rue, SCHEMA.nature_detaillee]:
        df[col] = df[col].astype("string")
    for col in ["amenagement_cyclable_gauche", "amenagement_cyclable_droit"]:
        df[col] = df[col].astype("string")
    return df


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


def strong_components(df: gpd.GeoDataFrame) -> int:
    """Number of strongly connected components of the roads open to cars"""
    s = df[SCHEMA.source].to_numpy("int64")
    t = df[SCHEMA.target].to_numpy("int64")
    dv = df[SCHEMA.dir_vl]
    f = ~dv.eq(False).fillna(False).to_numpy(bool)
    b = ~dv.eq(True).fillna(False).to_numpy(bool)
    nodes, inv = np.unique(np.r_[s, t], return_inverse=True)
    si, ti = inv[: len(s)], inv[len(s) :]
    m = coo_matrix(
        (np.ones(f.sum() + b.sum()), (np.r_[si[f], ti[b]], np.r_[ti[f], si[b]])),
        shape=(len(nodes), len(nodes)),
    )
    return connected_components(m, directed=True, connection="strong")[0]


def middle(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return df.loc[df[DUAL_COLUMN].notna()]


# an avenue with a central reservation, 20 m wide: the north carriageway runs
# east, the south one west; a side road leaves the north carriageway at x = 100,
# two way roads continue the avenue at both ends, linked to both carriageways
AVENUE = {SCHEMA.nom_rue: "Avenue", "chaussee_separee": True}


def avenue(extra=(), **values) -> gpd.GeoDataFrame:
    a = {**AVENUE, **values}
    rows = [
        row("n1", [(0, 10, 0), (100, 10, 1)], (1, 2), **a),
        row("n2", [(100, 10, 1), (200, 10, 2)], (2, 3), **a),
        row("s1", [(200, -10, 2), (0, -10, 0)], (4, 5), **a),
        two_way("side", [(100, 10, 1), (100, 80, 1)], (2, 6)),
        two_way("west_n", [(-60, 0, 0), (0, 10, 0)], (7, 1)),
        two_way("west_s", [(-60, 0, 0), (0, -10, 0)], (7, 5)),
        two_way("east_n", [(200, 10, 2), (260, 0, 2)], (3, 8)),
        two_way("east_s", [(200, -10, 2), (260, 0, 2)], (4, 8)),
        two_way("west", [(-60, 0, 0), (-160, 0, 0)], (7, 9)),
        two_way("east", [(260, 0, 2), (360, 0, 2)], (8, 10)),
    ]
    rows.extend(extra)
    return network(rows)


def test_dual_carriageway():
    df = avenue()
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["merged"] == 1
    new = middle(out)
    # both directions on the middle line, y = 0
    assert set(new["cleabs"]) == {"n1", "n2", "s1"}
    coords = shapely.get_coordinates(np.asarray(new.geometry.array), include_z=True)
    assert np.allclose(coords[:, 1], 0)
    dual = new[DUAL_COLUMN].struct.explode()
    assert dual["id"].nunique() == 1
    assert set(dual["cote"]) == {"droite", "gauche"}
    assert np.allclose(dual["decalage"].astype(float), 10)
    # one way arcs, east along the middle line, west against it
    north = new.loc[new["cleabs"].isin(["n1", "n2"])]
    south = new.loc[new["cleabs"] == "s1"]
    assert north[SCHEMA.dir_vl].all() and not south[SCHEMA.dir_vl].any()
    # each side cut at its own nodes: the side road meets the north side only
    assert len(north) == 2 and len(south) == 1
    assert (dual.loc[new["cleabs"].eq("s1").to_numpy(), "cote"] == "gauche").all()
    # the side road reaches the middle line
    side = out.loc[out["cleabs"] == "side"].geometry.iloc[0]
    assert shapely.get_point(side, 0).equals_exact(shapely.Point(100, 0, 1), 1e-6)
    assert ends_match(out)
    assert strong_components(out) == strong_components(df) == 1


def test_inspect():
    _, c = merge_dual_carriageways(avenue(), SCHEMA, inspect=True)
    cand = c["candidates"]
    dual = cand.loc[cand["passe"] == "dual"]
    assert len(dual) == 1 and dual["statut"].iloc[0] == "fusionne"
    assert set(dual["cleabs"].iloc[0].split(",")) == {"n1", "n2", "s1"}
    assert dual.geometry.iloc[0].geom_type == "MultiLineString"
    # refused: the lengths of the sections differ too much
    options = DualCarriagewayOptions(max_ratio=1.0001, eyes=False, rings=False)
    df = avenue()
    df.loc[df["cleabs"] == "s1", "geometry"] = shapely.LineString(
        [(200, -10, 2), (100, -30, 1), (0, -10, 0)]
    )
    _, c = merge_dual_carriageways(df, SCHEMA, options, inspect=True)
    assert c["merged"] == 0
    assert set(c["candidates"]["raison"].dropna()) <= {"ratio", "short", "overlap"}


def test_dual_candidates_of_two_pairs():
    # two avenues: the sections of each pair stay together
    a = avenue()
    b = avenue()
    b["geometry"] = b.geometry.translate(0, 1000)
    b["cleabs"] = "b_" + b["cleabs"]
    for col in [SCHEMA.source, SCHEMA.target]:
        b[col] = b[col] + 100
    _, c = merge_dual_carriageways(
        pd.concat([a, b], ignore_index=True), SCHEMA, inspect=True
    )
    dual = c["candidates"].loc[c["candidates"]["passe"] == "dual"]
    assert len(dual) == 2
    for geom, ids in zip(dual.geometry, dual["cleabs"], strict=True):
        ys = shapely.get_coordinates(geom)[:, 1]
        assert ys.max() - ys.min() < 100
        assert len({i.startswith("b_") for i in ids.split(",")}) == 1


def test_names_differ():
    df = avenue()
    df.loc[df["cleabs"] == "s1", SCHEMA.nom_rue] = "Boulevard"
    out, c = merge_dual_carriageways(df, SCHEMA, DualCarriagewayOptions(eyes=False))
    assert c["merged"] == 0
    assert middle(out).empty


def test_too_far():
    options = DualCarriagewayOptions(max_distance=15, eyes=False)
    out, c = merge_dual_carriageways(avenue(), SCHEMA, options)
    assert c["merged"] == 0


def test_junction():
    # a two way link of 20 m joins both carriageways at x = 100: one node
    df = avenue(
        extra=[
            row("s1a", [(200, -10, 2), (100, -10, 1)], (4, 11), **AVENUE),
            row("s1b", [(100, -10, 1), (0, -10, 0)], (11, 5), **AVENUE),
            two_way("link", [(100, 10, 1), (100, -10, 1)], (2, 11)),
            two_way("south", [(100, -10, 1), (100, -80, 1)], (11, 12)),
        ]
    )
    df = df.loc[df["cleabs"] != "s1"]
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["merged"] == 1 and c["junctions"] == 1
    assert "link" not in set(out["cleabs"])
    side = out.loc[out["cleabs"] == "side"].iloc[0]
    south = out.loc[out["cleabs"] == "south"].iloc[0]
    assert side[SCHEMA.source] == south[SCHEMA.source]
    # both directions are cut at the junction
    assert len(middle(out)) == 4
    assert ends_match(out)
    assert strong_components(out) == 1


def eye(**values) -> gpd.GeoDataFrame:
    """A two way road split around an island between P (0, 0) and Q (100, 0)"""
    rows = [
        two_way("west", [(-100, 0, 0), (0, 0, 0)], (1, 2)),
        row("north", [(0, 0, 0), (50, 8, 0), (100, 0, 0)], (2, 3), **values),
        row("south", [(100, 0, 0), (50, -8, 0), (0, 0, 0)], (3, 2), **values),
        two_way("east", [(100, 0, 0), (200, 0, 0)], (3, 4)),
    ]
    return network(rows)


def test_eye():
    df = eye()
    out, c = merge_dual_carriageways(df, SCHEMA, DualCarriagewayOptions(eye_two_way=0))
    assert c["merged"] == 0 and c["eyes_merged"] == 1
    new = middle(out)
    assert set(new["cleabs"]) == {"north", "south"}
    coords = shapely.get_coordinates(np.asarray(new.geometry.array))
    assert np.allclose(coords[:, 1], 0)
    offset = new[DUAL_COLUMN].struct.field("decalage").astype(float)
    assert offset.nunique() == 1 and 0 < offset.iloc[0] < 8
    assert ends_match(out)
    assert strong_components(out) == 1


def test_short_eye():
    # at most eye_two_way long: one two way arc, on the middle line
    df = eye()
    out, c = merge_dual_carriageways(
        df, SCHEMA, DualCarriagewayOptions(eye_two_way=200)
    )
    assert c["eyes_merged"] == 1 and middle(out).empty
    mid = out.loc[out["cleabs"].isin(["north", "south"])]
    assert len(mid) == 1 and mid[SCHEMA.dir_vl].isna().all()
    assert np.allclose(shapely.get_coordinates(mid.geometry.iloc[0])[:, 1], 0)
    assert len(out) == len(df) - 1
    # the columns keep their types
    assert (out[df.columns].dtypes == df.dtypes).all()
    assert ends_match(out)
    assert strong_components(out) == 1


def test_short_eye_with_two_accesses():
    # open one way, restricted on the way back: a single arc would lose one of them
    df = eye()
    df.loc[df["cleabs"] == "north", SCHEMA.acces_vl] = pd.NA
    out, c = merge_dual_carriageways(
        df, SCHEMA, DualCarriagewayOptions(eye_two_way=200)
    )
    assert c["eyes_merged"] == 1
    new = middle(out).set_index("cleabs")
    assert set(new.index) == {"north", "south"}
    assert new[SCHEMA.acces_vl].isna()["north"] and new.loc["south", SCHEMA.acces_vl]
    assert strong_components(out) == 1


def test_eye_refused():
    # too long, or a node inside the island
    options = DualCarriagewayOptions(eye_length=50)
    out, c = merge_dual_carriageways(eye(), SCHEMA, options)
    assert c["eyes_merged"] == 0 and middle(out).empty
    inside = two_way("inside", [(50, 2, 0), (50, 8, 0)], (9, 10))
    df = pd.concat([eye(), network([inside])], ignore_index=True)
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["eyes_merged"] == 0
    out, c = merge_dual_carriageways(eye(), SCHEMA, DualCarriagewayOptions(eyes=False))
    assert "eyes_merged" not in c and middle(out).empty


def square_ring(x0: float, first: int) -> list[dict]:
    """A roundabout of 4 arcs, 20 m wide, centred on (x0, 0), counterclockwise
    from its west node: nodes first (W), first + 1 (S), first + 2 (E), first + 3 (N)
    """
    pts = [(x0 - 10, 0, 0), (x0, -10, 0), (x0 + 10, 0, 0), (x0, 10, 0)]
    ring = {SCHEMA.nature_detaillee: "Rond-point"}
    return [
        row(
            f"ring{first + k}",
            [pts[k], pts[(k + 1) % 4]],
            (first + k, first + (k + 1) % 4),
            **ring,
        )
        for k in range(4)
    ]


def ring_roads(go, back) -> gpd.GeoDataFrame:
    """Two roundabouts 200 m apart, two way roads on their outer sides, and two
    one way roads between them"""
    rows = square_ring(0, 1) + square_ring(200, 11)
    rows += [row("go", *go), row("back", *back)]
    rows.append(two_way("west", [(-10, 0, 0), (-100, 0, 0)], (1, 21)))
    rows.append(two_way("east", [(210, 0, 0), (300, 0, 0)], (13, 22)))
    return network(rows)


def same_rings(df: gpd.GeoDataFrame, out: gpd.GeoDataFrame) -> bool:
    """The ring arcs are unchanged"""
    ring = out[SCHEMA.nature_detaillee].eq("Rond-point").fillna(False)
    before = df.loc[df["cleabs"].str.startswith("ring")].set_index("cleabs")
    after = out.loc[ring].set_index("cleabs").loc[before.index]
    nodes = [SCHEMA.source, SCHEMA.target]
    return bool(
        after.geometry.geom_equals_exact(before.geometry, 0).all()
        and (after[nodes].to_numpy() == before[nodes].to_numpy()).all()
    )


def test_rings():
    # one way roads of opposite directions between two roundabouts, from their
    # north and south nodes, 20 m apart: merged by the third pass, their ring
    # nodes do not move
    df = ring_roads(
        ([(0, 10, 0), (100, 8, 0), (200, 10, 0)], (4, 14)),
        ([(200, -10, 0), (100, -8, 0), (0, -10, 0)], (12, 2)),
    )
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["eyes_merged"] == 0 and c["rings_merged"] == 1
    new = middle(out)
    assert set(new["cleabs"]) == {"go", "back"}
    assert set(new[SCHEMA.source]) | set(new[SCHEMA.target]) == {2, 4, 12, 14}
    assert same_rings(df, out)
    assert ends_match(out)
    assert strong_components(out) == 1
    options = DualCarriagewayOptions(rings=False)
    out, c = merge_dual_carriageways(df, SCHEMA, options)
    assert "rings_merged" not in c and middle(out).empty


def test_eye_between_ring_nodes():
    # the same roads from the east node of one roundabout to the west node of the
    # other: an eye, whose ring nodes do not move either
    df = ring_roads(
        ([(10, 0, 0), (100, 8, 0), (190, 0, 0)], (3, 11)),
        ([(190, 0, 0), (100, -8, 0), (10, 0, 0)], (11, 3)),
    )
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["eyes_merged"] == 1
    assert set(middle(out)["cleabs"]) == {"go", "back"}
    assert same_rings(df, out)
    assert ends_match(out)
    assert strong_components(out) == 1


def test_oblique_side_road():
    # a side road reaches the north carriageway at 45 degrees: it is continued
    # straight to the middle line, no kink, no repeated point
    df = avenue()
    df.loc[df["cleabs"] == "side", "geometry"] = shapely.LineString(
        [(30, 80, 1), (100, 10, 1)]
    )
    df.loc[df["cleabs"] == "side", [SCHEMA.source, SCHEMA.target]] = [6, 2]
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["merged"] == 1
    side = out.loc[out["cleabs"] == "side"].geometry.iloc[0]
    coords = shapely.get_coordinates(side)
    assert len(coords) == 2
    assert np.allclose(coords[-1], (110, 0))
    assert ends_match(out)
    assert strong_components(out) == 1


def test_one_way_crossing_link():
    # a one way link of 20 m crosses the reservation at x = 100: one node, as a
    # two way link
    df = avenue(
        extra=[
            row("s1a", [(200, -10, 2), (100, -10, 1)], (4, 11), **AVENUE),
            row("s1b", [(100, -10, 1), (0, -10, 0)], (11, 5), **AVENUE),
            row("link", [(100, 10, 1), (100, -10, 1)], (2, 11)),
            two_way("south", [(100, -10, 1), (100, -80, 1)], (11, 12)),
        ]
    )
    df = df.loc[df["cleabs"] != "s1"]
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["merged"] == 1 and c["junctions"] == 1
    assert "link" not in set(out["cleabs"])
    side = out.loc[out["cleabs"] == "side"].iloc[0]
    south = out.loc[out["cleabs"] == "south"].iloc[0]
    assert side[SCHEMA.source] == south[SCHEMA.source]
    assert ends_match(out)


def test_no_repeated_points():
    # the roads at the ends of an eye keep their geometry: the eye nodes stay
    df = eye()
    out, _ = merge_dual_carriageways(df, SCHEMA)
    for key in ["west", "east"]:
        before = df.loc[df["cleabs"] == key].geometry.iloc[0]
        after = out.loc[out["cleabs"] == key].geometry.iloc[0]
        assert after.equals_exact(before, 0)


def test_ends_before_a_ring():
    # the avenue ends at a roundabout, each carriageway by its own one way arc:
    # both ends become one node, and the merging of roundabout branches makes a
    # single two way arc to the ring
    from urbanstreets.roundabouts import merge_roundabout_branches

    ring = {SCHEMA.nature_detaillee: "Rond-point"}
    pts = {21: (220, 4, 2), 23: (240, 4, 2), 24: (240, -4, 2), 22: (220, -4, 2)}
    order = [21, 23, 24, 22]
    rows = [
        row(f"ring{a}", [pts[a], pts[b]], (a, b), **ring)
        for a, b in zip(order, order[1:] + order[:1], strict=True)
    ]
    rows += [
        row("in", [(200, 10, 2), pts[21]], (3, 21)),
        row("out", [pts[22], (200, -10, 2)], (22, 4)),
        two_way("far", [pts[23], (300, 4, 2)], (23, 30)),
    ]
    df = avenue(extra=rows)
    df = df.loc[~df["cleabs"].isin(["east_n", "east_s", "east"])]
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["merged"] == 1
    a = out.loc[out["cleabs"] == "in"].iloc[0]
    b = out.loc[out["cleabs"] == "out"].iloc[0]
    assert a[SCHEMA.source] == b[SCHEMA.target]
    assert ends_match(out)
    out = out.assign(
        **{SCHEMA.position_sol: 0, SCHEMA.acces_transit: True},
        **{SCHEMA.acces_velo: True, SCHEMA.acces_pieton: True},
        nombre_de_voies=1,
        largeur_de_chaussee=4.0,
    )
    out2, c2 = merge_roundabout_branches(out, SCHEMA)
    assert c2["merged"] == 1
    assert not out2["cleabs"].isin(["out"]).any()
    assert ends_match(out2)
    assert strong_components(out2) == 1


def test_unnamed_on_a_named_road():
    # the east half of the avenue has no street name: the named road joins it
    df = avenue()
    df.loc[df["cleabs"].isin(["n2", "s1"]), SCHEMA.nom_rue] = None
    links = [[38], [38], [38]] + [None] * (len(df) - 3)
    df["liens_vers_route_nommee"] = pd.array(
        links, dtype=pd.ArrowDtype(pa.list_(pa.int64()))
    )
    out, c = merge_dual_carriageways(df, SCHEMA)
    assert c["merged"] == 1
    assert set(middle(out)["cleabs"]) == {"n1", "n2", "s1"}
    # without the link, the unnamed arcs are left out
    del df["liens_vers_route_nommee"]
    _, c = merge_dual_carriageways(df, SCHEMA, DualCarriagewayOptions(eyes=False))
    assert c["merged"] == 0


def test_same_in_a_larger_network():
    # far roads, before and after: same rows and nodes, the others unchanged
    df, counts = merge_dual_carriageways(avenue(), SCHEMA)
    kept = len(avenue()) - counts["arcs_dropped"]
    far = network(
        [
            two_way(f"far{i}", [(i, 9000, 0), (i, 9100, 0)], (900 + i, 950 + i))
            for i in range(4)
        ]
    )
    whole = pd.concat([far.iloc[:2], avenue(), far.iloc[2:]], ignore_index=True)
    out, found = merge_dual_carriageways(whole, SCHEMA)
    assert found == counts
    names = df["cleabs"].tolist()
    assert out["cleabs"].tolist() == [
        "far0",
        "far1",
        *names[:kept],
        "far2",
        "far3",
        *names[kept:],
    ]
    assert out.index.equals(pd.RangeIndex(len(out)))
    near = ~out["cleabs"].str.startswith("far")
    assert shapely.equals_exact(out.geometry[near].values, df.geometry.values).all()


def test_empty():
    out, counts = merge_dual_carriageways(avenue().iloc[:0], SCHEMA)
    assert out.empty and DUAL_COLUMN in out and counts["merged"] == 0
