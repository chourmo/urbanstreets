"""Tests of BDTopoFilter.drop_unnamed_deadends, on small hand-made networks."""

import geopandas as gpd
import shapely

from urbanstreets import BDTopoFilter, BDTopoRouteSchema

SCHEMA = BDTopoRouteSchema()

# a junction at node 100, between two named roads
ROADS = [
    (100, 101, "Route à 1 chaussée", "Rue A", 500),
    (100, 102, "Route à 1 chaussée", "Rue B", 500),
]


def make_filter(arcs: list[tuple]) -> BDTopoFilter:
    """A BDTopoFilter holding arcs of (from, to, nature, name, length)."""
    f = object.__new__(BDTopoFilter)
    f.schema = SCHEMA
    f.data = gpd.GeoDataFrame(
        {
            SCHEMA.source: [a[0] for a in arcs],
            SCHEMA.target: [a[1] for a in arcs],
            "nature": [a[2] for a in arcs],
            SCHEMA.nom_rue: [a[3] for a in arcs],
        },
        geometry=[shapely.LineString([(0, i), (a[4], i)]) for i, a in enumerate(arcs)],
        index=range(10, 10 + len(arcs)),
    ).astype(
        {
            SCHEMA.source: "int64[pyarrow]",
            SCHEMA.target: "int64[pyarrow]",
            "nature": "string[pyarrow]",
            SCHEMA.nom_rue: "string[pyarrow]",
        }
    )
    return f


def kept(f: BDTopoFilter) -> list[tuple[int, int]]:
    return sorted(zip(f.data[SCHEMA.source], f.data[SCHEMA.target], strict=True))


def test_short_branch_dropped_whole():
    # tip 1 - 2 - 100 (junction): 300 + 300 m, unnamed chemins
    f = make_filter(
        ROADS + [(1, 2, "Chemin", None, 300), (2, 100, "Chemin", None, 300)]
    )
    f.drop_unnamed_deadends(1000)
    assert kept(f) == [(100, 101), (100, 102)]


def test_long_track_of_short_arcs_kept():
    # 12 arcs of 100 m from tip 1 to the junction: 1200 m > 1000 m
    track = [(i, i + 1, "Sentier", None, 100) for i in range(1, 12)] + [
        (12, 100, "Sentier", None, 100)
    ]
    f = make_filter(ROADS + track)
    f.drop_unnamed_deadends(1000)
    assert len(f.data) == len(ROADS) + len(track)


def test_unnamed_tail_of_a_named_road():
    # tip 1 - 2 unnamed chemin, then 2 - 100 named road: only the tail is dropped
    f = make_filter(
        ROADS
        + [(1, 2, "Chemin", None, 200), (2, 100, "Route à 1 chaussée", "Rue C", 200)]
    )
    f.drop_unnamed_deadends(1000)
    assert (1, 2) not in kept(f)
    assert (2, 100) in kept(f)


def test_named_or_urban_dead_ends_kept():
    f = make_filter(
        ROADS
        + [
            (1, 100, "Chemin", "Chemin des Vignes", 100),
            (2, 100, "Route à 1 chaussée", None, 100),
        ]
    )
    f.drop_unnamed_deadends(1000)
    assert len(f.data) == 4


def test_short_isolated_chain_dropped():
    f = make_filter(ROADS + [(1, 2, "Chemin", None, 100), (2, 3, "Chemin", None, 100)])
    f.drop_unnamed_deadends(1000)
    assert kept(f) == [(100, 101), (100, 102)]


def test_loop_does_not_hang():
    # tip 1 - 2, then a loop at node 3 reached through 2 - 3: node 3 has degree 3
    f = make_filter(
        ROADS
        + [
            (1, 2, "Chemin", None, 100),
            (2, 3, "Chemin", None, 100),
            (3, 3, "Chemin", None, 100),
        ]
    )
    f.drop_unnamed_deadends(1000)
    assert (1, 2) not in kept(f) and (2, 3) not in kept(f)
    assert (3, 3) in kept(f)


def test_no_threshold():
    f = make_filter(ROADS + [(1, 100, "Chemin", None, 10)])
    f.drop_unnamed_deadends(None)
    assert len(f.data) == 3
