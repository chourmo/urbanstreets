"""Short bike paths left after the transfer"""

import geopandas as gpd
import shapely

from urbanstreets import BDTopoRouteSchema
from urbanstreets.bikepaths import (
    BikePathOptions,
    _drop_short_links,
    flag_lateral_sentiers,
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
