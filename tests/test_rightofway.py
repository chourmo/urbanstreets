import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from test_pipeline import SCHEMA
from test_streets import make_data

from urbanstreets.chains import join_streets, split_streets
from urbanstreets.facadeline import facade_polygons, other_streets, street_axes
from urbanstreets.facades import facade_distances, right_of_way_streets
from urbanstreets.geometry import closed, polygonal, share, side_shapes, without_holes
from urbanstreets.rightofway import side_widths
from urbanstreets.squares import join_around_buildings, square_polygons
from urbanstreets.streets import Streets

WALLS = gpd.GeoDataFrame(geometry=[box(-1, 5, 101, 8), box(39, 3, 61, 4)], crs=2154)


def urban_streets(data) -> Streets:
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    return Streets(data)


def tram_column(size, tracks, offset):
    """A tram along the first street"""
    fields = pa.struct([("voies", pa.int16()), ("decalage", pa.float64())])
    lanes = [{"voies": tracks, "decalage": offset}] + [None] * (size - 1)
    return pd.arrays.ArrowExtensionArray(pa.array(lanes, type=fields))


def minimum(streets, **options) -> pd.DataFrame:
    return side_widths(streets, right_of_way_streets(streets), **options)


def test_right_of_way_needs_the_obstacles():
    streets = urban_streets(make_data())

    with pytest.raises(ValueError, match="needs the obstacles"):
        streets.right_of_way()
    square = gpd.GeoDataFrame(geometry=[box(0, 0, 9, 9)], crs=4326)
    with pytest.raises(ValueError, match="places and streets"):
        streets.right_of_way(square, obstacles=WALLS)


def test_right_of_way_from_carriageway_to_facades():
    streets = urban_streets(make_data())

    res = streets.right_of_way(obstacles=WALLS)

    first = res[res["arc"] == streets.data.index[0]].set_index("emprise").geometry
    # 3 m carriageway; facades on the left, open on the right
    assert round(first["mini"].area) == 300
    assert first["maxi"].bounds[1] == pytest.approx(-1.5)
    assert first["maxi"].bounds[3] == pytest.approx(5)
    flat = streets.right_of_way(overlap=False, obstacles=WALLS)
    total = flat[flat["emprise"] == "mini"].geometry.area.sum()
    union = res[res["emprise"] == "mini"].union_all().area
    assert abs(total - union) < 1


def test_a_square_drawn_in_a_park_keeps_its_outline():
    streets = urban_streets(make_data())
    # a square stops at the parks: nothing is found around this one
    square = gpd.GeoDataFrame(
        {"toponyme": ["Place A", "Parc A"], "type_espace": ["Place", "Parc"]},
        geometry=[box(-60, -80, -30, -50), box(-70, -90, -20, -40)],
        crs=2154,
    )

    res = streets.right_of_way(places=square, obstacles=WALLS)

    place = res[res["emprise"] == "place"]
    assert place["nom_voie"].tolist() == ["Place A"]
    assert place.geometry.area.sum() == pytest.approx(900)


def test_the_minimum_stops_at_a_closer_facade():
    data = make_data()
    data["largeur_de_chaussee"] = 12.0
    streets = urban_streets(data)
    facades = facade_distances(streets.geometry.reset_index(drop=True), WALLS.geometry)

    parts = minimum(streets, facades=facades).set_index(["arc", "side"])["mini"]

    assert (parts[0, 1], parts[0, -1]) == (facades.loc[0, 1], 6.0)
    assert parts[0, 1] < 6


def test_a_street_is_in_a_square_by_its_flag_or_by_a_polygon():
    lines = np.array([LineString([(0, y), (100, y)]) for y in (0, 200)], dtype=object)
    table = pd.DataFrame({"arc": [0, 1], "begin": 0.0, "full": 100.0, 1: 3.0, -1: 3.0})
    walls = gpd.GeoSeries([box(-5, y + 10, 105, y + 15) for y in (0, 200)], crs=2154)
    flags = pd.DataFrame({"arc": [0, 1], "start": 0.0, "end": 1.0})
    flags["value"] = [False, True]
    areas = np.array([box(-1, -20, 40, 5)], dtype=object)

    *_, limits = facade_polygons(
        lines, table, walls, flags, areas, lines, np.full((2, 2), 3.0), straight=True
    )

    left = limits[limits["side"] == 1]
    first, second = (left[left["row"] == x] for x in (0, 1))
    # the wall does not bound the street there
    assert first.loc[first["position"] < 40, "limit"].iloc[:-3].eq(3).all()
    assert first.loc[first["position"] > 43, "limit"].round(6).eq(10).all()
    assert second["square"].all() and second["limit"].eq(3).all()


def test_side_widths_of_a_dual_carriageway():
    data = make_data()
    dual = [{"decalage": 4.0}] + [None] * 5
    data["double_chaussee"] = pd.arrays.ArrowExtensionArray(
        pa.array(dual, type=pa.struct([("decalage", pa.float64())]))
    )
    data[SCHEMA.dir_vl] = pd.array(
        [True, True, False, None, None, None], dtype="bool[pyarrow]"
    )
    streets = urban_streets(data)

    parts = minimum(streets)

    first = parts[parts["arc"] == 0]
    assert set(first["side"]) == {-1}
    assert first["mini"].max() == 5.5


@pytest.mark.parametrize(
    "bike, bus, mini",
    [
        # 1.5 m of carriageway on the side: lanes up to 6.5 m from the axis
        (5.0, None, 6.0),
        (6.0, None, 1.5),
        (None, 4.0, 5.75),
        (None, 9.0, 1.5),
        # a far bus lane does not remove the near bike lane
        (4.0, 20.0, 5.0),
    ],
)
def test_side_widths_leave_out_far_lanes(bike, bus, mini):
    data = make_data()
    fields = pa.struct([("type", pa.string()), ("decalage", pa.float64())])
    for column, kind, offset in (
        ("amenagement_cyclable_droit", "Piste", bike),
        ("voie_bus_droit", "Bus", bus),
    ):
        lanes = [{"type": kind, "decalage": offset}] + [None] * (len(data) - 1)
        if offset is not None:
            data[column] = pd.arrays.ArrowExtensionArray(pa.array(lanes, type=fields))
    streets = urban_streets(data)

    parts = minimum(streets)

    right = parts[(parts["arc"] == 0) & (parts["side"] == -1)]
    assert right["mini"].max() == mini


@pytest.mark.parametrize(
    "tracks, offset, mini",
    [
        # two tracks of 3 m, 1.5 m of carriageway on the side
        (2, 6.0, 9.0),
        (2, 0.5, 3.5),
        # the near edge at 6.5 m is the last one beside the street
        (2, 9.5, 12.5),
        (2, 10.0, 1.5),
        (1, 18.0, 1.5),
    ],
)
def test_side_widths_with_a_tram(tracks, offset, mini):
    data = make_data()
    data["tramway_droit"] = tram_column(len(data), tracks, offset)

    parts = minimum(urban_streets(data))

    first = parts[parts["arc"] == 0].groupby("side")["mini"].max()
    assert first[-1] == mini
    assert first[1] == 1.5


def test_a_pedestrian_street_with_a_tram_has_a_right_of_way():
    data = make_data()
    data["nature"] = pd.array(["Sentier"] + ["Route"] * 5, "string[pyarrow]")
    data["nom_voie"] = pd.array(["Rue de Rome"] * 6, "string[pyarrow]")
    data.loc[data.index[0], SCHEMA.acces_vl] = False
    assert not right_of_way_streets(urban_streets(data))[0]

    data["tramway_droit"] = tram_column(len(data), 2, 3.0)
    assert right_of_way_streets(urban_streets(data))[0]


def test_a_loop_is_not_filled():
    data = make_data()
    ring = LineString(Point(0, 500).buffer(50).exterior.coords)
    data.loc[data.index[0], "geometry"] = ring
    data["largeur_de_chaussee"] = 6.0
    streets = urban_streets(data)
    # a facade inside the ring on a part of it, so that widths vary
    wall = gpd.GeoDataFrame(geometry=[box(-5, 540, 5, 545)], crs=2154)

    res = streets.right_of_way(obstacles=wall)

    loop = res[res["arc"] == data.index[0]].set_index("emprise").geometry
    for kind in ("mini", "maxi"):
        assert not loop[kind].contains(Point(0, 500))
    assert abs(loop["mini"].area - ring.length * 6) < 0.05 * ring.length * 6


def test_slits_and_tiny_holes_are_removed():
    shell = box(0, 0, 100, 10)
    slit = box(10, 5, 90, 5.02)
    tiny, large = box(2, 2, 2.5, 2.5), box(92, 2, 96, 6)
    polygon = shell.difference(slit).difference(tiny).difference(large)
    speck = box(200, 0, 200.5, 0.5)
    geometries = np.array([MultiPolygon([polygon, speck])], dtype=object)

    res = polygonal(closed(geometries))[0]

    assert len(res.geoms) == 1 and len(res.geoms[0].interiors) == 1
    assert abs(res.area - (1000 - 16)) < 0.1


def test_without_holes_fills_each_part():
    holed = box(0, 0, 10, 10).difference(box(2, 2, 4, 4))
    geometries = np.array([MultiPolygon([holed, box(20, 0, 30, 10)])], dtype=object)

    res = without_holes(geometries)[0]

    assert res.area == 200


def facade_street(obstacles: list, length: float = 100, **options):
    """Maximum polygon of a street along x, up to the facades"""
    data = make_data()
    data.loc[data.index[0], "geometry"] = LineString([(0, 1000), (length, 1000)])
    data["largeur_de_chaussee"] = 6.0
    # alone on its nodes, without junction at its ends
    data.loc[data.index[0], [SCHEMA.source, SCHEMA.target]] = [1000, 1001]
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    streets = Streets(data)
    shapes = gpd.GeoDataFrame(geometry=obstacles, crs=2154)
    res = streets.right_of_way(obstacles=shapes, **options)
    res = res[(res["arc"] == data.index[0]) & (res["emprise"] == "maxi")]
    return res.geometry.iloc[0]


def test_facade_line_follows_the_facades():
    # an oblique facade, from 10 m to 20 m of the axis
    wall = Polygon([(-5, 1009.5), (105, 1020.5), (105, 1025), (-5, 1025)])

    shape = facade_street([wall])

    assert abs(shape.area - (100 * 15 + 100 * 3)) < 5
    assert shape.intersection(wall).area < 1


def test_facade_line_closes_short_recesses_only():
    walls = [box(-5, 1010, 40, 1015), box(46, 1010, 105, 1015)]
    behind = box(-5, 1020, 105, 1025)

    closed = facade_street([*walls, behind])
    kept = facade_street([*walls, behind], gap=4)

    assert abs(closed.area - (1000 + 300)) < 5
    assert kept.area > closed.area + 40


def test_facade_line_ignores_a_lone_shed():
    shape = facade_street([box(48, 1010, 53, 1014)])

    assert abs(shape.area - 600) < 1


def test_facade_line_between_overlaps_and_crs():
    data = make_data()
    streets = urban_streets(data)

    flat = streets.right_of_way(overlap=False, obstacles=WALLS)
    maxi = flat[flat["emprise"] == "maxi"]

    assert maxi.is_valid.all()
    assert abs(maxi.area.sum() - maxi.union_all().area) < 1
    assert maxi.intersection(WALLS.union_all()).area.sum() < 1
    with pytest.raises(ValueError, match="CRS"):
        streets.right_of_way(obstacles=WALLS.to_crs(4326))


def test_a_roundabout_makes_a_square_up_to_the_buildings():
    angle = np.linspace(0, 2 * np.pi, 9)
    ring = 10 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    lines = np.array([LineString(ring[:5]), LineString(ring[4:])], dtype=object)
    walls = np.array(
        [box(-30, 20, 30, 25), box(-30, -25, 30, -20), box(20, -18, 25, 18)]
        + [box(-25, -18, -20, 18)],
        dtype=object,
    )

    [square] = square_polygons(
        lines,
        np.array([0, 1]),
        np.array([1, 0]),
        np.array([True, True]),
        pd.Series([None, None], dtype="string"),
        np.array([], dtype=object),
        walls,
    )

    assert square.covers(Point(19, 0))
    assert square.covers(Point(0, -19))
    assert not square.intersects(box(-30, 21, 30, 24))


def squares_around(lines=(), names=(), drawn=(), walls=None, parks=()):
    """Squares of streets that do not meet, between walls 40 m apart"""
    if walls is None:
        walls = [box(-30, 20, 30, 25), box(-30, -25, 30, -20)]
        walls += [box(20, -18, 25, 18), box(-25, -18, -20, 18)]
    # a street far away, for the lists that are empty
    lines = [*lines, [(900, 0), (950, 0)]]
    return square_polygons(
        np.array([LineString(x) for x in lines], dtype=object),
        2 * np.arange(len(lines)),
        2 * np.arange(len(lines)) + 1,
        np.zeros(len(lines), dtype=bool),
        pd.Series([*names, "Rue Z"], dtype="string"),
        np.array(drawn, dtype=object),
        np.array(walls, dtype=object),
        parks=np.array(parks, dtype=object),
    )


@pytest.mark.parametrize(
    "options",
    [
        # two sides that do not meet, a lone street, an abbreviated name
        {
            "lines": [[(-10, 9), (10, 9)], [(-10, -9), (10, -9)]],
            "names": ["Place A", "Place A"],
        },
        {"lines": [[(-10, 0), (10, 0)]], "names": ["Place A"]},
        {"lines": [[(-10, 0), (10, 0)]], "names": ["PL A"]},
        {"lines": [[(-10, 0), (10, 0)]], "names": ["Cours A"]},
        # drawn on the map: an outline, a symbol
        {"drawn": [box(-10, -10, 10, 10)]},
        {"drawn": [box(-2, -2, 3, 3)]},
    ],
)
def test_a_square_goes_up_to_the_buildings(options):
    [square] = squares_around(**options)

    assert square.covers(box(-15, -15, 15, 15))
    assert square.area < 45 * 45


@pytest.mark.parametrize("name", ["Rue A", "SQ A", "Plage A", "Allée A"])
def test_other_streets_do_not_make_a_square(name):
    assert len(squares_around([[(-10, 0), (10, 0)]], [name])) == 0


def test_streets_around_buildings_make_a_square_only_for_a_cours():
    sides = [[(-15, 15), (15, 15)], [(-15, -15), (15, -15)]]
    walls = [box(-12, -12, 12, 12), box(-40, 30, 40, 35), box(-40, -35, 40, -30)]
    walls += [box(30, -30, 35, 30), box(-35, -30, -30, 30)]

    assert len(squares_around(sides, ["Esplanade A"] * 2, walls=walls)) == 0
    # each side of a "place" is a square
    assert len(squares_around(sides, ["Place A"] * 2, walls=walls)) == 2
    assert len(squares_around(sides, ["Cours A"] * 2, walls=walls)) == 1


def test_a_square_drawn_keeps_its_outline_where_it_is_open():
    drawn, wall = box(0, 0, 40, 40), box(-10, 50, 50, 55)

    [square] = squares_around(drawn=[drawn], walls=[wall])

    assert square.covers(box(5, 5, 35, 49))
    assert square.bounds[1] == pytest.approx(0)
    # a symbol says nothing of the outline
    assert len(squares_around(drawn=[box(18, 18, 23, 23)], walls=[wall])) == 0


def test_an_open_street_takes_the_square_drawn_beside_it():
    # 3 m away, the street alone is too far from the buildings on its long sides
    drawn = [box(-60, -10, 60, 10)]
    walls = [box(-80, 60, 80, 65), box(-80, -30, 80, -25)]
    walls += [box(75, -25, 80, 60), box(-80, -25, -75, 60)]
    street = {"lines": [[(-60, 13), (60, 13)]], "names": ["Cours A"]}
    assert len(squares_around(**street, walls=walls)) == 0

    [square] = squares_around(**street, drawn=drawn, walls=walls)

    assert square.covers(box(-60, -20, 60, 13))


def test_a_square_stops_at_a_park():
    street = {"lines": [[(-10, 0), (10, 0)]], "names": ["Place A"]}

    [square] = squares_around(**street, parks=[box(12, -30, 60, 30)])

    assert square.covers(box(-15, -15, 11, 15))
    assert square.intersection(box(12, -30, 60, 30)).area == pytest.approx(0)
    # a park is not a facade
    parks = [box(-30, 12, 30, 40), box(-30, -40, 30, -12)]
    assert len(squares_around(**street, walls=[box(60, 0, 61, 1)], parks=parks)) == 0


def test_neighbouring_squares_stay_apart():
    lines = [[(-10, 0), (10, 0)], [(-10, 45), (10, 45)]]
    walls = [box(-30, 68, 30, 70), box(-30, -25, 30, -20)]
    walls += [box(20, -18, 25, 66), box(-25, -18, -20, 66)]

    found = squares_around(lines, ["Place A", "Place B"], walls=walls)

    assert len(found) == 2
    assert found[0].intersection(found[1]).area == pytest.approx(0, abs=1e-6)


def test_streets_following_each_other_are_merged():
    lines = np.array(
        [LineString([(0, 0), (10, 0)]), LineString([(30, 0), (10, 0)])], dtype=object
    )
    table = pd.DataFrame(
        {
            "arc": [0, 1],
            "source": [1, 3],
            "target": [2, 2],
            1: [2.0, 3.0],
            -1: [4.0, 5.0],
            "left": [6.0, 7.0],
            "right": [8.0, np.nan],
            "half": [4.0, 5.0],
            "wall": [6.0, 7.0],
            "built": [6.0, np.nan],
        }
    )

    lines, table, _, ring, members = join_streets(
        lines, table, None, np.zeros(2, dtype=bool)
    )

    [row] = table.to_dict("records")
    assert shapely.get_coordinates(lines[0]).tolist() == [[0, 0], [10, 0], [30, 0]]
    # the second street is read backwards, its sides are swapped
    assert (row["source"], row["target"], row["arc"], row["count"]) == (1, 3, 1, 2)
    assert (row[1], row[-1], row["left"], row["right"]) == (5.0, 4.0, 6.0, 7.0)
    assert np.isnan(row["built"])
    assert ring.tolist() == [False]


def test_a_street_is_not_joined_to_one_way_of_a_dual_carriageway():
    lines = [[(0, 0), (10, 0)], [(10, 0), (30, 0)], [(60, 0), (30, 0)]]
    lines = np.array([LineString(x) for x in lines], dtype=object)
    # the last two are the same way, which only has its right side: the last one is
    # drawn backwards
    table = pd.DataFrame(
        {
            "arc": [0, 1, 2],
            "source": [1, 2, 4],
            "target": [2, 3, 3],
            1: [3.0, np.nan, 5.0],
            -1: [3.0, 4.0, np.nan],
        }
    ).assign(left=9.0, right=9.0, half=3.0, wall=9.0, built=np.nan)

    _, table, *_, members = join_streets(lines, table, None, np.zeros(3, dtype=bool))

    assert sorted(table["count"]) == [1, 2]
    street, way = (table[table["count"] == x].iloc[0] for x in (1, 2))
    assert (street["arc"], street[1], street[-1]) == (0, 3, 3)
    # a single side for both parts of the way
    assert sorted(way[[1, -1]].fillna(0)) == [0, 5]
    assert sorted(members["arc"]) == [1, 2]


def test_a_merged_polygon_is_split_between_three_streets():
    lines = [[(0, 0), (10, 0)], [(10, 0), (30, 0)], [(30, 0), (60, 0)]]
    lines = np.array([LineString(x) for x in lines], dtype=object)
    members = pd.DataFrame(
        {"row": 0, "arc": [5, 7, 9], "start": [0.0, 10.0, 30.0], "line": lines}
    )
    merged = np.array([LineString([(0, 0), (60, 0)])], dtype=object)

    res = split_streets(
        np.array([box(0, -4, 60, 4)], dtype=object),
        np.array([0]),
        merged,
        members,
    )

    areas = dict(zip(res["arc"], shapely.area(res["geometry"].to_numpy()), strict=True))
    assert areas == pytest.approx({5: 80, 7: 160, 9: 240}, abs=0.2)


def test_streets_do_not_overlap_and_keep_their_carriageway():
    lines = np.array(
        [LineString([(0, 0), (100, 0)]), LineString([(50, -5), (50, 20)])],
        dtype=object,
    )
    polygons = np.array([box(0, -10, 100, 10), box(40, -8, 60, 20)], dtype=object)

    long, short = share(polygons, lines, np.array([3.0, 2.0]))

    assert long.intersection(short).area == pytest.approx(0, abs=1e-6)
    assert short.covers(box(48.5, 4, 51.5, 9))
    assert long.covers(box(10, -9, 30, 9))
    assert long.covers(box(41, 4, 47, 9))


def test_facade_lines_and_metrics_by_side():
    data = make_data()
    data.loc[data.index[0], "geometry"] = LineString([(0, 1000), (100, 1000)])
    data.loc[data.index[0], [SCHEMA.source, SCHEMA.target]] = [1000, 1001]
    data["largeur_de_chaussee"] = 6.0
    data[SCHEMA.urbain] = True
    streets = Streets(data)
    # two buildings on the left, 20 m apart, nothing on the right
    walls = gpd.GeoDataFrame(
        {"hauteur": [15.0, 15.0]},
        geometry=[box(-1, 1010, 40, 1015), box(60, 1010, 101, 1015)],
        crs=2154,
    )
    emprise = streets.right_of_way(obstacles=walls)
    arc = data.index[0]

    lines = streets.facade_lines(walls, emprise)
    metrics = streets.facade_metrics(lines, emprise).set_index(["arc", "cote"])

    mine = lines[lines["arc"] == arc].sort_values("debut")
    assert mine["cote"].tolist() == ["gauche", "gauche"]
    assert mine["distance"].tolist() == pytest.approx([10, 10])
    assert mine.geometry.length.tolist() == pytest.approx([40, 40], abs=1)
    left, right = metrics.loc[(arc, "gauche")], metrics.loc[(arc, "droite")]
    assert left["longueur"] == pytest.approx(100)
    assert left["part_facade"] == pytest.approx(0.81, abs=0.02)
    assert left["rapport_hauteur"] == pytest.approx(1.5)
    assert left["continuite"] == pytest.approx(0.41, abs=0.02)
    assert (right["part_facade"], right["nb_segments"]) == (0, 0)
    assert np.isnan(right["rapport_hauteur"])


def test_a_street_side_by_side_limits_the_measure_and_a_crossing_one_does_not():
    mini = np.array([2.0])
    rays = pd.DataFrame({"x": [50.0], "y": 0.0, "dx": 0.0, "dy": 30.0})

    def limits(line, sides=(2.0, 2.0)):
        lines = np.array([LineString(line)], dtype=object)
        sides = np.array([sides])
        axes = street_axes(lines, sides)
        limit, crossing = other_streets(rays, mini, axes)
        return limit[0], crossing[0]

    assert limits([(0, 10), (100, 10)]) == (5.0, np.inf)
    # its width on the side facing the ray, whatever its direction
    assert limits([(0, 10), (100, 10)], (6.0, 2.0)) == (5.0, np.inf)
    assert limits([(100, 10), (0, 10)], (2.0, 6.0)) == (5.0, np.inf)
    assert limits([(0, 10), (100, 10)], (2.0, 4.0)) == (4.0, np.inf)
    # 20 degrees is still side by side
    assert limits([(0, -8.2), (100, 28.2)])[1] == np.inf
    assert limits([(45, 5), (55, 15)]) == (np.inf, 10.0)


def several_streets(lines: list, obstacles: list, **columns) -> gpd.GeoDataFrame:
    """Right-of-way of separate streets, one by line"""
    data = make_data().iloc[: len(lines)].copy()
    data["geometry"] = gpd.GeoSeries([LineString(x) for x in lines], data.index, 2154)
    data["largeur_de_chaussee"] = 4.0
    data[SCHEMA.source] = [1000 + 2 * i for i in range(len(lines))]
    data[SCHEMA.target] = [1001 + 2 * i for i in range(len(lines))]
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    data[SCHEMA.acces_vl] = pd.array([True] * len(lines), dtype="boolean")
    for name, values in columns.items():
        data[name] = values
    streets = Streets(data)
    shapes = gpd.GeoDataFrame(geometry=obstacles, crs=2154)
    res = streets.right_of_way(obstacles=shapes)
    res["arc"] = res["arc"].map({x: i for i, x in enumerate(data.index)})
    return res


def test_two_carriageways_share_the_space_between_the_facades():
    walls = [box(-10, 18, 130, 25), box(-10, -13, 130, -8)]

    res = several_streets(
        [[(0, 0), (100, 0)], [(120, 10), (0, 10)]],
        walls,
    )

    maxi = res[res["emprise"] == "maxi"].set_index("arc").geometry
    # each one from its facade to the middle, whatever their lengths
    assert maxi[0].intersection(box(20, -30, 80, 30)).bounds[1::2] == pytest.approx(
        (-8, 5), abs=0.1
    )
    assert maxi[1].intersection(box(20, -30, 80, 30)).bounds[1::2] == pytest.approx(
        (5, 18), abs=0.1
    )


def test_a_named_road_closed_to_cars_has_a_right_of_way():
    closed = pd.array([False, False, False], dtype="boolean")
    lines = [[(0, y), (100, y)] for y in (0, 100, 200)]
    walls = [
        box(-10, y + side, 110, y + side + 2) for y in (0, 100, 200) for side in (5, -7)
    ]

    res = several_streets(
        lines,
        walls,
        **{SCHEMA.acces_vl: closed},
        nature=["Route", "Route", "Sentier"],
        nom_voie=["Rue A", None, "Sentier B"],
    )

    maxi = res[res["emprise"] == "maxi"].set_index("arc").geometry
    assert maxi.index.tolist() == [0]
    assert maxi[0].area == pytest.approx(1000, rel=0.01)


def test_a_bridge_keeps_its_width_and_does_not_cut_the_street_below():
    walls = [box(-10, 8, 40, 12), box(60, 8, 110, 12), box(-10, -12, 110, -8)]
    lines = [[(0, 0), (100, 0)], [(50, -40), (50, 60)]]
    level = [None, 1]

    res = several_streets(lines, walls, position_par_rapport_au_sol=level)
    alone = several_streets(lines[:1], walls, position_par_rapport_au_sol=level[:1])

    maxi = res[res["emprise"] == "maxi"].set_index("arc").geometry
    deck = box(48, -40, 52, 60)
    assert maxi[1].symmetric_difference(deck).area == pytest.approx(0, abs=0.1)
    before = alone[alone["emprise"] == "maxi"].geometry.iloc[0]
    assert maxi[0].symmetric_difference(before).area == pytest.approx(0, abs=1)


def test_a_street_turning_back_is_shared_with_its_other_side():
    lines = [[(0, 0), (50, 0)], [(50, 0), (50, 10)], [(50, 10), (0, 10)]]
    lines = np.array([LineString(x) for x in lines], dtype=object)
    members = pd.DataFrame(
        {"row": 0, "arc": [1, 2, 3], "start": [0.0, 50.0, 60.0], "line": lines}
    )
    merged = np.array([LineString([(0, 0), (50, 0), (50, 10), (0, 10)])], dtype=object)

    res = split_streets(
        np.array([box(0, -5, 55, 15)], dtype=object), np.array([0]), merged, members
    )

    area = dict(zip(res["arc"], shapely.area(res["geometry"].to_numpy()), strict=True))
    assert sum(area.values()) == pytest.approx(55 * 20, rel=0.01)
    assert area[1] == pytest.approx(area[3], rel=0.02)
    assert area[1] > 450


def test_an_opening_between_two_buildings_is_closed():
    near, far = box(-10, 1010, 30, 1020), box(60, 1016, 110, 1026)

    closed_ = facade_street([near, far])
    opened = facade_street([near, far], opening=0)

    # halfway of the link, 13 m from the axis, and the carriageway without it
    middle = box(44.5, 1000, 45.5, 1050)
    assert closed_.intersection(middle).area == pytest.approx(13, abs=0.3)
    assert opened.intersection(middle).area == pytest.approx(3, abs=0.1)


def test_a_long_opening_or_facades_not_facing_each_other_stay_open():
    middle = box(49.5, 1000, 50.5, 1050)

    long = facade_street([box(-10, 1010, 20, 1020), box(80, 1010, 110, 1020)])
    steep = facade_street([box(-10, 1005, 40, 1020), box(55, 1025, 110, 1035)])

    assert long.intersection(middle).area == pytest.approx(3, abs=0.1)
    assert steep.intersection(middle).area == pytest.approx(3, abs=0.1)


def test_the_last_facade_is_kept_to_the_end_of_the_street():
    short = facade_street([box(-10, 1010, 80, 1020)])
    long = facade_street([box(-10, 1010, 50, 1020)])

    end = box(94, 1000, 95, 1050)
    assert short.intersection(end).area == pytest.approx(10, abs=0.1)
    assert long.intersection(end).area == pytest.approx(3, abs=0.1)

    # a yard at the end of the street is not stretched
    yard = facade_street([box(-10, 1010, 60, 1020), box(60, 1025, 80, 1030)])
    assert yard.intersection(end).area == pytest.approx(10, abs=0.1)


def test_a_square_stops_at_a_main_street_beside_it():
    walls = [box(-30, 20, 30, 25), box(-30, -25, 30, -20)]
    walls += [box(20, -18, 25, 18), box(-25, -18, -20, 18)]
    ends = np.arange(2)

    def found(*axes):
        [square] = square_polygons(
            np.array([LineString([(-10, 0), (10, 0)])], dtype=object),
            ends[:1],
            ends[1:],
            np.array([False]),
            pd.Series(["Place A"], dtype="string"),
            np.array([], dtype=object),
            np.array(walls, dtype=object),
            main=(np.array(axes, dtype=object), shapely.buffer(axes, 3.0)),
        )
        return square

    beside = found(LineString([(-30, 12), (30, 12)]))
    assert beside.bounds[3] == pytest.approx(9)
    # the street of the square itself
    assert found(LineString([(-10, 0), (10, 0)])).bounds[3] > 15


def test_a_street_turning_back_shares_the_space_with_itself():
    # whatever the rounding of the point where a ray leaves its own street
    line = np.array([LineString([(0, 0), (100, 0), (100, 20), (0, 20)])], dtype=object)
    axes = street_axes(line, np.array([[2.0, 2.0]]))
    x = np.linspace(1, 90, 50)
    rays = pd.DataFrame({"x": x, "y": 0.0, "dx": 0.0, "dy": 30.0})
    limit, crossing = other_streets(rays, np.full(50, 2.0), axes)
    assert limit == pytest.approx(np.full(50, 10.0))
    assert np.isinf(crossing).all()


def test_a_bend_crossing_itself_covers_the_same_area_with_few_pieces():
    # the inside of a U-turn of 10 m radius with facades 15 m away, a facade going
    # back beside a straight part
    angle = np.linspace(0, np.pi, 32)
    bend = np.stack([100 + 10 * np.sin(angle), 10 - 10 * np.cos(angle)], axis=1)
    x = np.arange(100.0)
    axis = np.r_[np.c_[x, 0 * x], bend, np.c_[x[::-1], 0 * x + 20]]
    to_centre = np.c_[-np.sin(angle), np.cos(angle)]
    facade = (
        axis + 15 * np.r_[np.c_[0 * x, 0 * x + 1], to_centre, np.c_[0 * x, 0 * x - 1]]
    )
    facade[40, 0] -= 5
    group = np.zeros(len(axis), dtype=int)

    owner, shapes = side_shapes(axis, facade, group)
    corners = np.stack([axis[:-1], axis[1:], facade[1:], facade[:-1]], axis=1)
    pairs = shapely.union_all(shapely.convex_hull(shapely.multipoints(corners)))
    covered = shapely.union_all(shapes)
    assert (owner == 0).all()
    assert len(shapes) < len(corners) / 2
    assert shapely.area(shapely.symmetric_difference(covered, pairs)) < 1e-6


def around_a_building(
    names=("Place A", "Place A"), main=None, between=True, far=False, walls=None
):
    """Two squares north and south of a building, a junction and a street beside it"""
    lines = [[(0, 45), (60, 45)], [(0, 5), (60, 5)], [(5, 5), (5, 45)]]
    if far:
        lines[1] = [(900, 0), (950, 0)]
    squares = [box(0, 40, 60, 50), box(0, 0, 60, 10)]
    junctions = [box(0, 20, 10, 30), box(-40, 20, -10, 30)]
    streets = [None, None, box(2, 10, 8, 20)]
    if not between:
        junctions, streets = junctions[1:], [None] * 3
    return join_around_buildings(
        np.array(squares, dtype=object),
        np.array(streets, dtype=object),
        np.array(junctions, dtype=object),
        np.array([LineString(x) for x in lines], dtype=object),
        np.zeros(3, dtype=bool),
        pd.Series([*names, "Rue B"], dtype="string"),
        np.array(walls or [box(12, 10, 48, 40)], dtype=object),
        main=main,
    )


def test_the_squares_around_a_building_are_one():
    squares, streets, junctions = around_a_building()

    [square] = squares
    # up to the building, that is not a part of it
    assert square.area == pytest.approx(60 * 50 - 36 * 30)
    assert shapely.is_missing(streets).all()
    # the other junction stays
    assert shapely.is_missing(junctions).tolist() == [True, False]


@pytest.mark.parametrize(
    "options",
    [
        {"names": ("Place A", "Place B")},
        {"between": False},
        # two blocks and the street between them
        {"walls": [box(12, 10, 25, 40), box(35, 10, 48, 40)]},
        # squares that no street of their name crosses
        {"names": ("Rue A", "Place C"), "far": True},
        {"main": np.array([LineString([(5, 5), (5, 45)])], dtype=object)},
    ],
)
def test_other_squares_beside_a_building_stay_apart(options):
    squares, streets, junctions = around_a_building(**options)

    assert shapely.area(squares).tolist() == [600, 600]
    assert not shapely.is_missing(junctions).any()
