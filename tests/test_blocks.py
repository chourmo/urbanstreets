"""Right-of-way read on the cadastral blocks"""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from shapely.geometry import GeometryCollection, LineString, box
from test_ground import PAVED, Cover, measured
from test_streets import SCHEMA

from urbanstreets import Ground
from urbanstreets.blocks import open_blocks, settled_streets
from urbanstreets.widths import _outside, stored_states

LINE = [((0, 1000), (200, 1000))]
SIDES = ["emprise_gauche", "emprise_droite"]
STATES = ["etat_emprise_gauche", "etat_emprise_droite"]
# a building far from the streets
FAR = box(0, 5000, 1, 5001)
# a street of 5 m on the left and 7 m on the right, between two blocks
STREET = [box(-50, 1005, 250, 1100), box(-50, 900, 250, 993)]


def series(*shapes):
    return gpd.GeoSeries(list(shapes), crs=2154)


def add(lines, blocks, water=(), **columns):
    """Streets with their right-of-way, from the blocks and without any facade"""
    streets, obstacles = measured(lines, [FAR, *water])
    kinds = ["bati"] + ["surface_hydrographique"] * len(water)
    obstacles["type_obstacle"] = kinds
    for name, values in columns.items():
        # the other streets, far from the blocks, keep their own value
        rows = streets.data.index[: len(values)]
        if name not in streets.data:
            streets.data[name] = pd.Series(pd.NA, streets.data.index, dtype=object)
        streets.data.loc[rows, name] = values
    streets.add_right_of_way(obstacles, blocks=series(*blocks))
    return streets


def widths(streets, rows=1):
    return streets.data[SIDES].iloc[:rows].astype(float).to_numpy().tolist()


def test_a_street_between_two_blocks():
    streets = add(LINE, STREET)

    assert widths(streets) == [[50, 70]]
    assert streets.data[STATES].iloc[0].tolist() == ["cadastre", "cadastre"]
    # the street far from the blocks is left to the facades
    assert streets.data[STATES].iloc[5].tolist() == ["estimée", "estimée"]
    shapes = streets.right_of_way()
    shape = shapes.geometry[shapes["arc"].eq(streets.data.index[0])].union_all()
    assert shape.area == pytest.approx(200 * 12, rel=0.01)


def test_the_opening_of_an_alley_is_ignored():
    left = [box(-50, 1005, 90, 1100), box(98, 1005, 250, 1100)]
    assert widths(add(LINE, [*left, STREET[1]])) == [[50, 70]]


def test_the_blocks_do_not_depend_on_the_direction():
    lines = [((0, 1000), (100, 1000)), ((200, 1000), (100, 1000))]
    assert widths(add(lines, STREET), 2) == [[50, 70], [70, 50]]


def test_the_images_do_not_change_the_cadastre():
    lines = [((0, 1000), (200, 1000)), ((200, 1000), (400, 1000))]
    # no block along the second street
    blocks = [box(-50, 1005, 200, 1100), box(-50, 900, 200, 993)]
    streets = add(lines, blocks)

    streets.refine_right_of_way(Ground(Cover(10, 12), [PAVED]))

    (left, right), other = widths(streets, 2)
    assert (left, right) == (50, 70)
    assert other == pytest.approx([120, 100], abs=5)
    states = streets.data[STATES].iloc[:2]
    assert states.iloc[0].eq("cadastre").all() and states.iloc[1].eq("estimée").all()


def test_the_streets_of_the_former_edition_with_the_cadastre():
    lines = [((0, 1000), (200, 1000)), ((200, 1000), (400, 1000))]
    blocks = [box(-50, 1005, 200, 1100), box(-50, 900, 200, 993)]
    ground = Ground(Cover(10, 12), [PAVED])
    before, streets = add(lines, blocks), add(lines, blocks)
    read = add(lines, blocks)
    read.refine_right_of_way(ground)

    streets.refine_right_of_way(ground, previous=(before, read))

    columns = [*SIDES, *STATES]
    pd.testing.assert_frame_equal(streets.data[columns], read.data[columns])


def square_blocks():
    """A street to a square of 60 m, whose other sides are closed"""
    around = box(-50, 900, 360, 1100)
    void = box(-50, 994, 210, 1006).union(box(200, 970, 260, 1030))
    return [around.difference(void)]


SQUARE = [((0, 1000), (200, 1000)), ((200, 1000), (250, 1000))]


def test_a_square_closed_by_the_blocks():
    streets = add(SQUARE, square_blocks())

    data = streets.data
    assert widths(streets, 1) == [[60, 60]]
    assert data["place_id"].notna().iloc[:2].tolist() == [False, True]
    [square] = data["emprise_place"].dropna()
    assert square.area == pytest.approx(3600, rel=0.03)
    assert widths(streets, 2)[1] == [30, 30]


def test_a_void_with_a_line(monkeypatch):
    # what the repair of an invalid polygon may leave
    remove_spikes = gh.remove_spikes

    def with_line(*args, **options):
        line = LineString([(0, 0), (30, 0)])
        return remove_spikes(*args, **options).map(
            lambda x: GeometryCollection([*getattr(x, "geoms", [x]), line])
        )

    expected = add(SQUARE, square_blocks()).data["emprise_place"]
    monkeypatch.setattr(gh, "remove_spikes", with_line)
    res = add(SQUARE, square_blocks()).data["emprise_place"]
    assert res.notna().sum() == 1
    assert res.area.sum() == pytest.approx(expected.area.sum())


def test_a_pool_is_in_its_square_and_a_river_is_not():
    pool, river = box(235, 1010, 245, 1020), box(195, 1015, 400, 1200)

    [square] = add(SQUARE, square_blocks(), [pool]).data["emprise_place"].dropna()
    assert square.area == pytest.approx(3600, rel=0.03)

    blocks = [x.difference(river) for x in square_blocks()]
    for shape in add(SQUARE, blocks, [river]).data["emprise_place"].dropna():
        assert shape.intersection(river).area < 1


def test_a_motorway_has_no_square():
    streets = add(SQUARE, square_blocks(), nature_detaillee=[None, "Bretelle"])
    assert streets.data["emprise_place"].isna().all()


def test_a_small_place_is_a_square_by_its_name():
    around = box(-50, 900, 360, 1100)
    void = box(-50, 988, 210, 1012).union(box(200, 985, 240, 1015))
    blocks = [around.difference(void)]
    lines = [((0, 1000), (200, 1000)), ((200, 1000), (240, 1000))]

    assert add(lines, blocks).data["emprise_place"].isna().all()
    streets = add(lines, blocks, nom_voie=["Rue A", "Place B"])
    assert streets.data["place_id"].notna().iloc[:2].tolist() == [False, True]


@pytest.mark.parametrize(
    ("width", "name", "squares"),
    [(30, "Rue B", 0), (30, "Place B", 1), (60, "Rue B", 1)],
)
def test_a_roundabout_is_a_square_by_its_name_or_its_width(width, name, squares):
    around = box(-50, 900, 360, 1100)
    half = width / 2
    void = box(-50, 994, 210, 1006)
    void = void.union(box(200, 1000 - half, 200 + width, 1000 + half))
    a, b, c = (200, 1000), (220, 990), (221, 1010)
    streets = add(
        [*LINE, (a, b), (b, c), (c, a)],
        [around.difference(void)],
        nature_detaillee=[None, *["Rond-point"] * 3],
        nom_voie=["Rue A", *[name] * 3],
    )
    assert len(streets.data["emprise_place"].dropna()) == squares


def test_two_carriageways_share_the_street():
    lines = [((0, 1000), (200, 1000)), ((1, 1012), (201, 1012))]
    blocks = [box(-50, 1018, 250, 1100), box(-50, 900, 250, 993)]
    streets = add(lines, blocks)

    states = streets.data[STATES].iloc[:2].eq("cadastre")
    assert states.all(axis=None)
    (left, right), (far_left, far_right) = widths(streets, 2)
    assert (right, far_left) == (70, 60)
    # they meet in the middle, without a gap
    assert 60 <= left <= 65 and 60 <= far_right <= 65


def test_a_dual_carriageway_has_one_side_by_way():
    # the two ways are on the same axis
    lines = [((0, 1000), (200, 1000)), ((0, 1000), (200, 1000))]
    dual = pd.array(
        [{"decalage": 2.0}] * 2, pd.ArrowDtype(pa.struct([("decalage", pa.float64())]))
    )
    streets = add(
        lines, STREET, double_chaussee=list(dual), **{SCHEMA.dir_vl: [True, False]}
    )

    sides = streets.data[SIDES].iloc[:2].astype("Float64").fillna(-1)
    assert sides.to_numpy().tolist() == [[-1, 70], [50, -1]]


def test_a_bridge_extends_its_street():
    lines = [((0, 1000), (200, 1000)), ((200, 1000), (300, 1000))]
    streets = add(
        lines,
        [box(-50, 1005, 200, 1100), box(-50, 900, 200, 993)],
        position_par_rapport_au_sol=[0, 1],
    )
    assert widths(streets, 2) == [[50, 70], [50, 70]]
    assert streets.data[STATES].iloc[1].eq("cadastre").all()


def test_a_street_drawn_in_a_block_is_left_to_the_facades():
    streets = add(LINE, [box(-50, 900, 250, 1100)])

    assert streets.data[STATES].iloc[0].eq("estimée").all()
    lines = streets.data.geometry.iloc[:1]
    # the block is open around the street
    [*parts] = open_blocks(series(box(-50, 900, 250, 1100)), lines)
    assert sum(x.area for x in parts) == pytest.approx(300 * 200 - 200 * 50)


def test_without_any_block():
    streets = add(LINE, [])
    plain, obstacles = measured(LINE, [FAR])
    plain.add_right_of_way(obstacles)
    pd.testing.assert_frame_equal(streets.data[SIDES], plain.data[SIDES])
    assert set(stored_states(streets)["state"]) == {"estimée"}

    res = settled_streets(streets, series(), series())
    assert len(res) == 0 and repr(res) == "SettledStreets(0 streets, 0 squares)"


def test_the_blocks_have_the_crs_of_the_streets():
    streets, obstacles = measured(LINE, [FAR])
    blocks = gpd.GeoDataFrame(geometry=STREET, crs=3857)
    with pytest.raises(ValueError, match="same CRS"):
        streets.add_right_of_way(obstacles, blocks=blocks)


def test_parts_outside_of_spans():
    parts = pd.DataFrame(
        {"arc": [0, 0, 1], "side": 1, "start": [0, 0.5, 0], "end": [0.5, 1, 1]}
    ).assign(value=[5.0, 6.0, 7.0])
    spans = {"arc": 0, "side": 1, "start": [0.7, 0.2], "end": [0.9, 0.6]}

    res = _outside(parts, pd.DataFrame(spans)).sort_values(["arc", "start"])

    found = res[["arc", "start", "end", "value"]].to_numpy()
    expected = [[0, 0, 0.2, 5], [0, 0.6, 0.7, 6], [0, 0.9, 1, 6], [1, 0, 1, 7]]
    assert np.allclose(found, expected)
