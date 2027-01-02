"""Tests of the streets followed by lines, and of their use by transit."""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from test_streets import SCHEMA, make_data

from urbanstreets import LineMatchOptions, StopRouteOptions, Streets

NB = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MATCH = ["line", "arc", "sens", "start", "end", "wrong_way", "gap"]


def line(*coords) -> shapely.LineString:
    return shapely.LineString(coords)


def network(arcs: list[tuple], index=None) -> Streets:
    """Streets open to all modes, from (source, target, direction, coordinates)"""
    source, target, direction, coords = zip(*arcs, strict=True)
    rows = make_data().iloc[[0] * len(arcs)].reset_index(drop=True)
    attrs = rows.attrs
    rows["source"] = pd.array(source, "int64[pyarrow]")
    rows["target"] = pd.array(target, "int64[pyarrow]")
    rows[SCHEMA.dir_transit] = pd.array(direction, "bool[pyarrow]")
    rows = rows.set_geometry([line(*c) for c in coords], crs=2154)
    rows.attrs = attrs
    return Streets(rows if index is None else rows.set_axis(index))


@pytest.fixture
def streets() -> Streets:
    """Main street 10 - 11 - 12 to the east; 13: one way street to the west, 15 m to
    the north of 11; 14: dead end to the south"""
    return network(
        [
            (1, 2, None, [(0, 0), (200, 0)]),
            (2, 3, True, [(200, 0), (400, 0)]),
            (4, 3, None, [(600, 0), (400, 0)]),
            (3, 2, True, [(400, 0), (390, 15), (210, 15), (200, 0)]),
            (2, 5, None, [(200, 0), (200, -200)]),
        ],
        index=[10, 11, 12, 13, 14],
    )


def lines(*geoms, index=None, crs=2154) -> gpd.GeoSeries:
    return gpd.GeoSeries(list(geoms), index=index, crs=crs)


def followed(result: pd.DataFrame, label) -> list[tuple]:
    rows = result[result["line"] == label]
    return list(zip(rows["arc"], rows["sens"], strict=True))


# -------------------------------------------------------------------------------------
# match_lines


def test_streets_in_order_with_their_directions(streets):
    there = line((50, 4), (550, 4))
    result = streets.match_lines(lines(there, there.reverse(), index=["a", "b"]))
    assert list(result.columns) == MATCH
    assert followed(result, "a") == [(10, True), (11, True), (12, False)]
    # the way back is on the one way street, although it is farther
    assert followed(result, "b") == [(12, True), (13, True), (10, False)]


def test_start_and_end_are_along_the_geometry(streets):
    result = streets.match_lines(lines(line((50, 4), (550, 4))))
    assert result["start"].round(3).tolist() == [0.25, 0, 0.25]
    assert result["end"].round(3).tolist() == [1, 1, 1]


def test_turn_back_in_a_dead_end(streets):
    way = line((100, 1), (200, 1), (201, -150), (199, -150), (199, 1), (350, 1))
    result = streets.match_lines(lines(way))
    assert followed(result, 0) == [(10, True), (14, True), (14, False), (11, True)]


def test_short_error_of_the_line_is_not_a_detour(streets):
    # 8 m towards the dead end: the line stays on the main street
    way = line((50, 0), (200, 0), (200, -8), (203, 0), (380, 0))
    assert followed(streets.match_lines(lines(way)), 0) == [(10, True), (11, True)]


def test_lines_with_the_same_geometry_and_other_crs(streets):
    way = lines(line((50, 4), (550, 4)), line((50, 4), (550, 4)), index=[7, 3])
    result = streets.match_lines(way)
    assert result["line"].tolist() == [7] * 3 + [3] * 3
    assert followed(result, 7) == followed(result, 3)
    other = streets.match_lines(way.to_crs(4326))
    assert followed(other, 7) == followed(result, 7)
    frame = streets.match_lines(way.to_frame("trace"))
    pd.testing.assert_frame_equal(frame, result)


def test_parts_of_a_line_are_joined(streets):
    parts = shapely.MultiLineString([[(50, 4), (200, 4)], [(200, 4), (380, 4)]])
    assert followed(streets.match_lines(lines(parts)), 0) == [(10, True), (11, True)]


def test_lines_without_street(streets, caplog):
    way = lines(line((0, 900), (300, 900)), None, line((50, 1), (150, 1)))
    with caplog.at_level(logging.INFO, logger="urbanstreets"):
        result = streets.match_lines(way)
    assert result["line"].unique().tolist() == [2]
    assert "2 lines, 2 distinct ones, 1 with streets" in caplog.text


@pytest.mark.parametrize(
    "way", [lines(), lines(None), lines(line((0, 9000), (300, 9000)))]
)
def test_no_street_at_all(streets, way):
    result = streets.match_lines(way)
    assert result.empty
    assert list(result.columns) == MATCH


def test_batches_give_the_same_result(streets, monkeypatch):
    way = lines(line((50, 4), (550, 4)), line((550, 4), (50, 4)), line((9, 1), (90, 1)))
    expected = streets.match_lines(way)
    monkeypatch.setattr("urbanstreets.linematch.BATCH", 1)
    pd.testing.assert_frame_equal(streets.match_lines(way), expected)


def test_dead_ends_at_the_same_place_are_joined():
    # two nodes at the end of the first street, at other altitudes
    streets = network(
        [(1, 2, None, [(0, 0), (200, 0)]), (3, 4, None, [(200, 0), (400, 0)])]
    )
    result = streets.match_lines(lines(line((50, 0), (350, 0))))
    assert followed(result, 0) == [(0, True), (1, True)]


def test_against_the_direction_only_without_other_way(caplog):
    # the lane of the buses against the traffic is not known
    arcs = [
        (1, 2, None, [(0, 0), (200, 0)]),
        (2, 3, True, [(200, 0), (400, 0)]),
        (3, 4, None, [(400, 0), (600, 0)]),
    ]
    back = lines(line((550, 1), (50, 1)))
    with caplog.at_level(logging.INFO, logger="urbanstreets"):
        result = network(arcs).match_lines(back)
    assert followed(result, 0) == [(2, False), (1, False), (0, False)]
    assert result["wrong_way"].tolist() == [False, True, False]
    assert not result["gap"].any()
    assert "1 streets followed against their direction" in caplog.text

    strict = network(arcs).match_lines(back, options=LineMatchOptions(wrong_way=None))
    assert strict["gap"].any() and not strict["wrong_way"].any()

    # the other carriageway, farther from the line, is preferred
    arcs.append((3, 2, True, [(400, 0), (390, 20), (210, 20), (200, 0)]))
    result = network(arcs).match_lines(back)
    assert followed(result, 0) == [(2, False), (3, True), (0, False)]
    assert not result["wrong_way"].any()


def test_side_streets_near_the_line_are_not_followed():
    # the line leaves the street, straight through two dead ends
    arcs = [
        (1, 2, None, [(0, 0), (200, 0)]),
        (2, 3, None, [(200, 0), (200, 100), (300, 100)]),
        (3, 4, None, [(300, 100), (400, 100), (400, 0)]),
        (4, 5, None, [(400, 0), (600, 0)]),
        (3, 6, None, [(300, 100), (300, -50)]),
    ]
    way = line((50, 0), (200, 0), (400, 0), (550, 0))
    result = network(arcs).match_lines(lines(way))
    assert followed(result, 0) == [(0, True), (1, True), (2, True), (3, True)]
    assert not result["gap"].any()


def test_short_streets_are_kept():
    arcs = [
        (1, 2, None, [(0, 0), (200, 0)]),
        (2, 3, None, [(200, 0), (200.5, 0)]),
        (3, 4, None, [(200.5, 0), (400, 0)]),
        (2, 5, None, [(200, 0), (200, 90)]),
    ]
    result = network(arcs).match_lines(lines(line((50, 0), (350, 0))))
    assert followed(result, 0) == [(0, True), (1, True), (2, True)]
    assert not result["gap"].any()


def test_gaps_of_the_network():
    arcs = [
        (1, 2, None, [(0, 0), (200, 0)]),
        (3, 4, None, [(260, 0), (400, 0)]),
        (4, 5, None, [(400, 0), (600, 0)]),
    ]
    way = line((50, 0), (550, 0))
    result = network(arcs).match_lines(lines(way, way.reverse()))
    assert followed(result, 0) == [(0, True), (1, True), (2, True)]
    assert result["gap"].tolist() == [False, True, False, False, False, True]


def continuous(streets, result) -> bool:
    """Each street starts at the node where the one before ends, or turns back"""
    arcs = streets.data.loc[result["arc"]]
    source, target = arcs["source"].to_numpy(int), arcs["target"].to_numpy(int)
    sens, arc = result["sens"].to_numpy(), result["arc"].to_numpy()
    start, end = np.where(sens, source, target), np.where(sens, target, source)
    follows = (start[1:] == end[:-1]) | (arc[1:] == arc[:-1])
    line = result["line"].to_numpy()
    follows |= (line[1:] != line[:-1]) | result["gap"].to_numpy()[1:]
    return bool(follows.all())


def grid(n: int, side: int) -> Streets:
    """Streets of n by n crossings"""
    arcs = []
    for i in range(n):
        for j in range(n):
            a = (i * side, j * side)
            for k, m in ((i + 1, j), (i, j + 1)):
                if max(k, m) < n:
                    arcs.append((i * n + j, k * n + m, None, [a, (k * side, m * side)]))
    return network(arcs)


def test_arcs_between_stops_are_continuous():
    streets = grid(6, 100)
    rng = np.random.default_rng(1)
    moves = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
    parts, label = [], []
    for number in range(30):
        # a walk on the grid, with a stop every three crossings
        place = [np.array([2, 2])]
        for move in moves[rng.integers(0, 4, 40)]:
            to = place[-1] + move
            if 0 <= to.min() and to.max() < 6:
                place.append(to)
        xy = np.array(place) * 100.0 + rng.normal(0, 3, (len(place), 2))
        for first in range(0, len(xy) - 1, 3):
            parts.append(line(*xy[first : first + 4]))
            label.append(number)
    result = streets.match_lines(lines(*parts), lines=pd.Series(label))
    assert result["line"].nunique() == 30
    assert not result["gap"].any()
    assert continuous(streets, result)


def test_all_the_streets_near_a_stop_are_possible():
    # the stop is closer to the side street, but the line goes on in the main one
    arcs = [
        (1, 2, None, [(0, 0), (200, 0)]),
        (2, 3, None, [(200, 0), (400, 0)]),
        (2, 4, None, [(200, 0), (203, 15), (203, 90)]),
    ]
    stops = [line((50, 0), (199, 12)), line((199, 12), (350, 0))]
    result = network(arcs).match_lines(lines(*stops), lines=pd.Series(["a", "a"]))
    assert followed(result, "a") == [(0, True), (1, True)]


def test_way_to_a_stop_and_back():
    # the stop is in a side street: the line enters it and comes back
    arcs = [
        (1, 2, None, [(0, 0), (200, 0)]),
        (2, 3, None, [(200, 0), (400, 0)]),
        (2, 4, None, [(200, 0), (200, 600)]),
    ]
    stops = [
        line((50, 0), (200, 0), (200, 150)),
        line((200, 150), (200, 0), (350, 0)),
    ]
    result = network(arcs).match_lines(lines(*stops), lines=pd.Series([5, 5]))
    assert followed(result, 5) == [(0, True), (2, True), (2, False), (1, True)]
    assert result["end"].round(2).tolist() == [1, 0.25, 0.25, 0.75]


def test_loop_between_two_stops():
    # around a block without any stop: the shortest way would leave it out
    way = line((0, 50), (0, 200), (400, 200), (400, 400), (200, 400), (200, 50))
    result = grid(4, 200).match_lines(lines(way))
    length = ((result["end"] - result["start"]) * 200).sum()
    assert length == pytest.approx(way.length, rel=0.05)


def test_far_streets_only_without_way_near_the_line():
    arcs = [
        (1, 2, None, [(0, 0), (200, 0)]),
        (2, 3, None, [(200, 0), (200, 100), (400, 100), (400, 0)]),
        (3, 4, None, [(400, 0), (800, 0)]),
    ]
    way = lines(line((50, 0), (750, 0)))
    result = network(arcs).match_lines(way)
    assert followed(result, 0) == [(0, True), (1, True), (2, True)]


def test_arcs_of_a_line_follow_each_other(streets):
    ways = lines(*[line((50, 0), (150, 0))] * 3)
    with pytest.raises(ValueError, match="follow each other"):
        streets.match_lines(ways, lines=pd.Series([1, 2, 1]))
    with pytest.raises(ValueError, match="one value"):
        streets.match_lines(ways, lines=pd.Series([1]))


def test_invalid_lines(streets):
    way = line((0, 0), (100, 0))
    with pytest.raises(TypeError, match="GeoSeries"):
        streets.match_lines([way])
    with pytest.raises(ValueError, match="CRS"):
        streets.match_lines(gpd.GeoSeries([way]))
    with pytest.raises(ValueError, match="LineString"):
        streets.match_lines(lines(shapely.Point(0, 0)))


# -------------------------------------------------------------------------------------
# transit_usage


@pytest.fixture
def transit() -> gpd.GeoDataFrame:
    """Lines a and b of the same route, c of another network, by day"""
    there, back = line((50, 4), (550, 4)), line((550, 4), (50, 4))
    return gpd.GeoDataFrame(
        {
            "day": ["monday", "sunday", "monday", "monday"],
            "nb": [10, 2, 9, 5],
            "agency_name": ["X", "X", "X", "Y"],
            "route_gid": [1, 1, 1, 2],
        },
        geometry=[there, there, back, line((50, 4), (150, 4))],
        index=["a", "a", "b", "c"],
        crs=2154,
    )


def test_usage_by_street_and_direction(streets, transit):
    usage = streets.transit_usage(transit)
    assert list(usage.columns) == [
        "arc",
        "sens",
        *NB,
        "reseaux",
        "routes",
        "contresens",
    ]
    usage = usage.set_index(["arc", "sens"])
    assert len(usage) == 6
    columns = ["lundi", "mardi", "dimanche", "reseaux", "routes"]
    assert usage.loc[(10, True), columns].tolist() == [15, 0, 2, 2, 2]
    assert usage.loc[(10, False), columns].tolist() == [9, 0, 0, 1, 1]
    assert usage.loc[(11, True), columns].tolist() == [10, 0, 2, 1, 1]
    assert (11, False) not in usage.index
    assert not usage.pop("contresens").any()
    assert set(usage.dtypes.astype(str)) == {"int32[pyarrow]"}


def test_a_line_counts_once_by_direction(streets, transit):
    # twice around by the one way street
    loop = [(210, 0), (400, 0), (390, 15), (210, 15), (200, 0)]
    row = transit.iloc[[0]].set_geometry([line(*loop, *loop)], crs=2154)
    usage = streets.transit_usage(row).set_index(["arc", "sens"])
    assert usage["lundi"].to_dict() == {(11, True): 10, (13, True): 10}


@pytest.mark.parametrize("second", [200, 195, 205, 150])
def test_terminus_in_the_middle_of_a_street(transit, second):
    # a line ends in the street, the way back starts there, towards the other end
    street = network([(1, 2, None, [(0, 0), (400, 0)])])
    both = transit.iloc[[0, 2]].set_geometry(
        [line((0, 0), (200, 0)), line((second, 0), (400, 0))], crs=2154
    )
    usage = street.transit_usage(both)
    assert len(usage) == 1
    # 50 m in common are followed by both
    assert usage["lundi"].tolist() == [19 if second == 150 else 10]


def test_usage_with_other_columns_or_no_street(streets, transit):
    names = {"day": "jour", "nb": "n", "agency_name": "reseau", "route_gid": "r"}
    other = streets.transit_usage(
        transit.rename(columns=names),
        day="jour",
        trips="n",
        network="reseau",
        route="r",
    )
    expected = streets.transit_usage(transit)
    pd.testing.assert_frame_equal(other, expected)
    far = streets.transit_usage(transit.set_geometry(transit.translate(0, 9000)))
    assert far.empty
    assert list(far.columns) == list(expected.columns)


def test_invalid_usage(streets, transit):
    with pytest.raises(TypeError, match="GeoDataFrame"):
        streets.transit_usage(transit.geometry)
    with pytest.raises(ValueError, match="nb"):
        streets.transit_usage(transit.drop(columns="nb"))
    with pytest.raises(ValueError, match="days"):
        streets.transit_usage(transit.assign(day="lundi"))


# -------------------------------------------------------------------------------------
# route_stops


def route(streets, *stops, **kwargs) -> list:
    """Coordinates of the ways between the stops of one line"""
    stops = gpd.GeoSeries(shapely.points(stops), crs=2154)
    ways = streets.route_stops(stops, pd.Series([0] * len(stops)), **kwargs)
    return [None if w is None else list(w.coords) for w in ways]


def test_ways_follow_the_directions(streets):
    there = route(streets, (50, -5), (300, -5), (550, -5))
    assert there == [
        None,
        [(50, 0), (200, 0), (300, 0)],
        [(300, 0), (400, 0), (550, 0)],
    ]
    # the way back is on the one way street
    back = route(streets, (550, 5), (50, 5))
    assert (390, 15) in back[1] and back[1][0] == (550, 0) and back[1][-1] == (50, 0)


def test_lines_with_the_same_stops_and_index(streets):
    points = shapely.points(
        [(50, -5), (550, -5), (550, 5), (50, 5), (50, -5), (550, -5)]
    )
    stops = gpd.GeoSeries(points, crs=2154, index=list("fedcba"))
    lines = pd.Series(["x", "x", "y", "y", "z", "z"])
    ways = streets.route_stops(stops, lines)
    assert ways.index.tolist() == list("fedcba")
    assert ways.isna().tolist() == [True, False] * 3
    assert ways["e"].equals(ways["a"]) and not ways["e"].equals(ways["c"])
    assert ways.crs == stops.crs
    degrees = streets.route_stops(stops.to_crs(4326), lines)
    assert degrees.crs == 4326
    assert degrees.to_crs(2154)["e"].equals_exact(ways["e"], 0.01)


def test_stop_without_street(streets, caplog):
    with caplog.at_level(logging.INFO, logger="urbanstreets"):
        ways = route(streets, (50, 0), (150, 0), (300, 900), (500, 0), (550, 0))
    assert [w is None for w in ways] == [True, False, True, True, False]
    assert "1 of them without street within 60 m, 2 ways of 4 not found" in caplog.text
    near = StopRouteOptions(max_distance=1000)
    assert None not in route(streets, (50, 0), (300, 900), options=near)[1:]


def test_far_stops_have_no_way(streets):
    only = network(
        [(1, 2, None, [(0, 0), (200, 0)]), (3, 4, None, [(0, 90), (200, 90)])]
    )
    assert route(only, (50, 0), (50, 90)) == [None, None]
    empty = gpd.GeoSeries([], crs=2154)
    assert len(streets.route_stops(empty, pd.Series([], dtype="int64"))) == 0


@pytest.mark.parametrize("mode", ["bus", "tramway"])
def test_only_main_roads_far_from_the_stops(mode):
    # a minor street straight ahead, in three parts, and a main road around it
    arcs = [
        (1, 2, None, [(0, 0), (4000, 0)]),
        (2, 3, None, [(4000, 0), (8000, 0)]),
        (3, 4, None, [(8000, 0), (12000, 0)]),
        (2, 3, None, [(4000, 0), (6000, 1000), (8000, 0)]),
    ]
    streets = network(arcs)
    if mode == "tramway":
        streets.data["nature"] = "Ferroviaire"
        streets.data["nature_detaillee"] = "Tramway"
    streets.data["importance"] = pd.array(["5", "5", "5", "4"], "string[pyarrow]")
    stops = [(100, 0), (11900, 0)]
    around = (6000, 1000) in route(streets, *stops, mode=mode)[1]
    # the railways have no importance: all are used
    assert around == (mode == "bus")
    streets.data = streets.data.drop(columns="importance")
    assert (6000, 1000) not in route(streets, *stops, mode=mode)[1]


def test_route_stops_checks_its_inputs(streets):
    points = gpd.GeoSeries(shapely.points([(0, 0), (1, 0)]))
    with pytest.raises(ValueError, match="CRS"):
        streets.route_stops(points, pd.Series([0, 0]))
    with pytest.raises(ValueError, match="one value"):
        streets.route_stops(points.set_crs(2154), pd.Series([0]))
    with pytest.raises(ValueError, match="points"):
        streets.route_stops(lines(line((0, 0), (1, 1))), pd.Series([0]))
