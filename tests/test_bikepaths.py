"""Short bike paths left after the transfer"""

import geopandas as gpd
import pandas as pd
import shapely

from urbanstreets import BDTopoRouteSchema
from urbanstreets.bikepaths import (
    BikePathOptions,
    _drop_short_links,
    flag_lateral_sentiers,
    transfer_bike_paths,
)

SCHEMA = BDTopoRouteSchema()

POINTS = {
    "A": (0, 0),
    "B": (10, 0),
    "C": (10, 10),
    "D": (10, 15),
    "E": (100, 0),
    "F": (110, 0),
    "G": (100, -50),
    "H": (110, -50),
}
NODES = {k: i for i, k in enumerate(POINTS)}


def network(arcs: list[tuple[str, str, bool]]) -> gpd.GeoDataFrame:
    """Arcs (key, nodes, bike path), open to bikes both ways"""
    rows = []
    for key, nodes, bike in arcs:
        rows.append(
            {
                "cleabs": key,
                SCHEMA.source: NODES[nodes[0]],
                SCHEMA.target: NODES[nodes[1]],
                SCHEMA.nature_detaillee: "Piste" if bike else None,
                SCHEMA.acces_vl: not bike,
                SCHEMA.acces_velo: True,
                SCHEMA.dir_velo: None,
                "geometry": shapely.LineString([POINTS[n] for n in nodes]),
            }
        )
    df = gpd.GeoDataFrame(rows, crs=2154)
    for col in [SCHEMA.acces_vl, SCHEMA.acces_velo, SCHEMA.dir_velo]:
        df[col] = df[col].astype("boolean")
    return df


ARCS = [
    ("road_ab", "AB", False),
    ("road_bc", "BC", False),
    # a corner cut: 14 m, the road is 6 m longer
    ("corner", "AC", True),
    # a dead end
    ("stub", "CD", True),
    ("road_eg", "EG", False),
    ("road_gh", "GH", False),
    ("road_fh", "FH", False),
    # a link between two roads: the road is 100 m longer
    ("link", "EF", True),
]


def test_short_links():
    df, counts = _drop_short_links(network(ARCS), SCHEMA, BikePathOptions())
    assert set(df["cleabs"]) == {a[0] for a in ARCS} - {"corner", "stub"}
    assert counts["short_links"] == 1
    assert counts["short_dead_ends"] == 1
    assert sorted(counts["short_cleabs"]) == ["corner", "stub"]


def test_short_links_detour():
    options = BikePathOptions(short_detour=200)
    df, counts = _drop_short_links(network(ARCS), SCHEMA, options)
    assert "link" not in set(df["cleabs"])
    assert counts["short_links"] == 2


def test_short_links_one_way():
    # the corner road is one way from C to B: no route from A to C without the
    # corner cut, which is kept
    df = network(ARCS)
    df.loc[df["cleabs"] == "road_bc", SCHEMA.dir_velo] = False
    out, counts = _drop_short_links(df, SCHEMA, BikePathOptions())
    assert "corner" in set(out["cleabs"])
    assert counts["short_links"] == 0


def test_short_links_off():
    df, counts = _drop_short_links(
        network(ARCS), SCHEMA, BikePathOptions(short_length=0)
    )
    assert len(df) == len(ARCS)
    assert counts["short_links"] == counts["short_dead_ends"] == 0


def lateral(points, name, nature="Sentier", walk=True, velo=True) -> dict:
    car = nature != "Sentier"
    return {
        "nature": nature,
        SCHEMA.nature_detaillee: None,
        SCHEMA.nom_rue: name,
        SCHEMA.acces_vl: car,
        SCHEMA.acces_velo: velo,
        "geometry": shapely.LineString(points),
    }


def test_flag_lateral_sentiers():
    rows = [
        lateral([(0, 0), (100, 0)], "Rue A", nature="Route"),
        lateral([(0, 30), (100, 30)], "Rue A"),  # same name, 30 m
        lateral([(0, 50), (100, 50)], "Rue A"),  # too far
        lateral([(0, 30), (100, 30)], "Rue B"),  # other name
        lateral([(0, 10), (100, 10)], None),  # no name, 10 m
        lateral([(0, 20), (100, 20)], None),  # no name, 20 m
        lateral([(0, 10), (100, 10)], "Rue A", velo=False),  # closed to bikes
        lateral([(50, 0), (50, 100)], "Rue A"),  # leaves the road
    ]
    df = gpd.GeoDataFrame(rows, crs=2154)
    for col in [SCHEMA.acces_vl, SCHEMA.acces_velo]:
        df[col] = df[col].astype("boolean")
    found = flag_lateral_sentiers(df, SCHEMA, BikePathOptions())
    assert list(found) == [1, 4]


def test_transfer_without_any_side():
    # a way zigzagging along the road: close to it, but never within angle of it,
    # so no road has a point of the way on a side
    zigzag = [(x, 10 if i % 2 == 0 else -10) for i, x in enumerate(range(5, 96, 10))]
    way = shapely.LineString([(0, 0), *zigzag, (100, 0)])
    road = shapely.LineString([(0, 0), (100, 0)])
    df = gpd.GeoDataFrame(
        [
            {
                "cleabs": i,
                SCHEMA.source: 0,
                SCHEMA.target: 1,
                SCHEMA.nature_detaillee: SCHEMA.bike_paths[0] if bike else None,
                SCHEMA.acces_vl: not bike,
                SCHEMA.acces_velo: True,
                SCHEMA.acces_pieton: True,
                SCHEMA.dir_velo: None,
                SCHEMA.position_sol: "0",
                "geometry": geometry,
            }
            for i, (geometry, bike) in enumerate([(road, False), (way, True)])
        ],
        crs=2154,
    )
    for col in [SCHEMA.acces_vl, SCHEMA.acces_velo, SCHEMA.dir_velo]:
        df[col] = df[col].astype("boolean")
    df[SCHEMA.dir_transit] = None
    for columns in SCHEMA.side_lanes().values():
        for col in columns.values():
            df[col] = None

    res, counts = transfer_bike_paths(df, SCHEMA, BikePathOptions())

    # compared with the road, then refused: nothing is transferred
    assert counts["few_lanes"] == 1
    assert counts["accepted"] == 0
    assert len(res) == 2


def full_network(rows: list[tuple]) -> gpd.GeoDataFrame:
    """Arcs (key, source, target, nature_detaillee, points), with all the columns of
    the transfer; an arc with None as nature_detaillee is a road"""
    df = gpd.GeoDataFrame(
        [
            {
                "cleabs": key,
                "nature": "Sentier" if way else "Route",
                SCHEMA.source: source,
                SCHEMA.target: target,
                SCHEMA.nature_detaillee: None if way == "Sentier" else way,
                SCHEMA.nom_rue: None,
                SCHEMA.acces_vl: way is None,
                SCHEMA.acces_velo: True,
                SCHEMA.acces_pieton: True,
                SCHEMA.dir_velo: None,
                SCHEMA.position_sol: "0",
                "geometry": shapely.LineString(points),
            }
            for key, source, target, way, points in rows
        ],
        crs=2154,
    )
    for col in [SCHEMA.acces_vl, SCHEMA.acces_velo, SCHEMA.dir_velo]:
        df[col] = df[col].astype("boolean")
    df[SCHEMA.nature_detaillee] = df[SCHEMA.nature_detaillee].astype("string")
    df[SCHEMA.dir_transit] = None
    for columns in SCHEMA.side_lanes().values():
        for col in columns.values():
            df[col] = None
    return df


ROAD = ("road", 0, 1, None, [(0, 0), (300, 0)])
# beside the road, far from its nodes
BESIDE = [(100, 12), (200, 12)]
RIGHT, LEFT = "amenagement_cyclable_droit", "amenagement_cyclable_gauche"


def test_facing():
    # the road is cut in front of the ends of the bike path, its middle gets the lane
    df = full_network([ROAD, ("bike", 2, 3, SCHEMA.bike_paths[0], BESIDE)])
    res, counts = transfer_bike_paths(df, SCHEMA, BikePathOptions())
    assert set(res["cleabs"]) == {"road"}
    assert counts["facing_accepted"] == 1
    assert counts["road_cuts"] == 2
    lane = res.loc[res[LEFT].notna()]
    assert lane.geometry.iloc[0].equals(shapely.LineString([(100, 0), (200, 0)]))
    assert len(lane) == 1
    assert res[RIGHT].isna().all()
    assert sorted(res.length) == [100, 100, 100]
    assert set(res.columns) == set(df.columns)


def test_facing_off_and_too_far():
    df = full_network([ROAD, ("bike", 2, 3, SCHEMA.bike_paths[0], BESIDE)])
    for options in ({"facing": False}, {"facing_distance": 10}):
        res, counts = transfer_bike_paths(df, SCHEMA, BikePathOptions(**options))
        assert set(res["cleabs"]) == {"road", "bike"}
        assert len(res) == 2
        assert counts["facing_accepted"] == counts["road_cuts"] == 0


def test_facing_cuts_joined_again():
    # both ends face the road, but the bike path goes too far from it
    away = [(100, 5), (120, 6), (150, 90), (180, 6), (200, 5)]
    df = full_network([ROAD, ("bike", 2, 3, SCHEMA.bike_paths[0], away)])
    options = BikePathOptions(departure_length=0)
    res, counts = transfer_bike_paths(df, SCHEMA, options)
    assert counts["facing_paths"] == 1
    assert counts["facing_accepted"] == counts["road_cuts"] == 0
    assert len(res) == 2
    road = res.loc[res["cleabs"] == "road"].iloc[0]
    assert (road[SCHEMA.source], road[SCHEMA.target]) == (0, 1)
    assert road.geometry.length == 300


def test_facing_from_a_side_road():
    # the bike path starts on a side road, 12 m from the road it runs along
    side = [("side_a", 0, 2, None, [(0, 0), (0, 12)])]
    side += [("side_b", 2, 4, None, [(0, 12), (0, 80)])]
    bike = ("bike", 2, 3, SCHEMA.bike_paths[0], [(0, 12), (200, 12)])
    df = full_network([ROAD, *side, bike])
    res, counts = transfer_bike_paths(df, SCHEMA, BikePathOptions())
    assert "bike" not in set(res["cleabs"])
    assert counts["facing_accepted"] == 1
    assert res.loc[res[LEFT].notna()].geometry.length.tolist() == [200]


def test_sentiers_left():
    # flagged as a bike path, not transferred: the sentier gets its nature back
    df = full_network([ROAD, ("way", 2, 3, "Sentier", BESIDE)])
    res, counts = transfer_bike_paths(df, SCHEMA, BikePathOptions())
    assert counts["sentiers"] == counts["sentiers_left"] == 1
    assert len(res) == 2
    assert res[SCHEMA.nature_detaillee].isna().all()
    assert set(res.columns) == set(df.columns)


def test_only_link_to_a_road():
    # the bike paths are the only link to the street at node 2: they are kept
    bikes = [
        ("bike_a", 0, 2, SCHEMA.bike_paths[0], [(0, 0), (10, 10), (150, 10)]),
        ("bike_b", 2, 1, SCHEMA.bike_paths[0], [(150, 10), (290, 10), (300, 0)]),
    ]
    street = ("street", 2, 3, None, [(150, 10), (150, 100)])
    res, counts = transfer_bike_paths(
        full_network([ROAD, *bikes, street]), SCHEMA, BikePathOptions()
    )
    assert {"bike_a", "bike_b"} <= set(res["cleabs"])
    # a street also joined to the road by another street
    link = ("link", 3, 1, None, [(150, 100), (300, 100), (300, 0)])
    res, counts = transfer_bike_paths(
        full_network([ROAD, *bikes, street, link]), SCHEMA, BikePathOptions()
    )
    assert not {"bike_a", "bike_b"} & set(res["cleabs"])


def test_restricted_road_opened():
    # the public way is now the lane of a road restricted to its residents
    bike = ("bike", 0, 1, SCHEMA.bike_paths[1], [(0, 0), (10, 5), (290, 5), (300, 0)])
    df = full_network([ROAD, bike])
    df[SCHEMA.acces_pieton] = df[SCHEMA.acces_pieton].astype("boolean")
    df.loc[0, [SCHEMA.acces_vl, SCHEMA.acces_velo, SCHEMA.acces_pieton]] = pd.NA
    res, counts = transfer_bike_paths(df, SCHEMA, BikePathOptions())
    assert res["cleabs"].tolist() == ["road"]
    assert res[SCHEMA.acces_velo].all() and res[SCHEMA.acces_pieton].all()
    assert res[SCHEMA.acces_vl].isna().all()
    assert counts["walk_opened"] == counts["bikes_opened"] == 1

    # a way closed to walk does not open the road to walk
    df.loc[1, SCHEMA.acces_pieton] = False
    res, _ = transfer_bike_paths(df, SCHEMA, BikePathOptions())
    assert res[SCHEMA.acces_velo].all() and res[SCHEMA.acces_pieton].isna().all()


def test_footbridge_kept():
    # two short ways joining two roads, while another bike path is transferred
    path = SCHEMA.bike_paths[0]
    bike = ("bike", 0, 1, path, [(0, 0), (10, 5), (290, 5), (300, 0)])
    bridge = [
        ("bridge_a", 1, 5, path, [(300, 0), (300, 7)]),
        ("bridge_b", 5, 6, path, [(300, 7), (300, 14)]),
        ("other", 6, 7, None, [(300, 14), (600, 14)]),
    ]
    res, counts = transfer_bike_paths(
        full_network([ROAD, bike, *bridge]), SCHEMA, BikePathOptions()
    )
    assert set(res["cleabs"]) == {"road", "bridge_a", "bridge_b", "other"}
    assert counts["connectors_dropped"] == 0
