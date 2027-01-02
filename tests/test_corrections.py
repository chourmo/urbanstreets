"""Right-of-way corrected with drawn lines, and images read only where needed"""

import copy

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, box
from test_ground import PAVED, Cover, Disc, measured, roundabout_streets
from test_widths import LINE, attrs, polygons

from urbanstreets import Ground, Streets

GAUCHE, DROITE = "etat_emprise_gauche", "etat_emprise_droite"
# facades 10 m on the left, open on the right (the 3 m of the carriageway)
WALLS = [box(-5, 1010, 105, 1015)]


def estimated(lines=LINE, walls=WALLS):
    streets, obstacles = measured(lines, walls)
    streets.data["cleabs"] = pd.Series(
        range(11, 11 + len(streets.data)), streets.data.index, "int64[pyarrow]"
    )
    streets.add_right_of_way(obstacles)
    return streets, obstacles


def drawn(*lines, **columns):
    shapes = [LineString(x) for x in lines]
    return gpd.GeoDataFrame(columns, geometry=shapes, crs=2154)


def test_a_drawn_line_gives_the_width_of_its_side(tmp_path):
    streets, obstacles = estimated()
    before = streets.data.iloc[0]
    assert before[GAUCHE] == before[DROITE] == "estimée"

    res = streets.apply_corrections(
        drawn([(-5, 992), (105, 992)], certitude=["sûre"]), obstacles
    )

    row = streets.data.iloc[0]
    assert (row["emprise_gauche"], row["emprise_droite"]) == (100, 80)
    assert (row[GAUCHE], row[DROITE]) == ("estimée", "corrigée")
    [line] = res.to_dict("records")
    assert line["statut"] == "appliquée" and pd.isna(line["problemes"])
    assert line["certitude"] == "sûre" and line["etat"] == "corrigée"
    assert line["ecart_estimation"] == pytest.approx(5)
    assert line["longueur_lue"] == pytest.approx(100, abs=2)
    assert line["cleabs"] == str(row["cleabs"])
    assert polygons(streets).area.iloc[0] == pytest.approx(1800, abs=5)

    streets.to_parquet(tmp_path / "streets.parquet")
    again = Streets.from_parquet(tmp_path / "streets.parquet")
    # the rows are sorted in the file
    states = [x.data.set_index("cleabs")[DROITE] for x in (again, streets)]
    assert states[0].sort_index().equals(states[1].sort_index())


def test_a_slanted_line():
    streets, obstacles = estimated()

    streets.apply_corrections(drawn([(-5, 994.5), (105, 983.5)]), obstacles)

    [rule] = streets.data.iloc[0]["lineaire"]["emprise_droite"]
    assert rule["bouts"] == [pytest.approx(60, abs=2), pytest.approx(160, abs=2)]
    # the line is drawn again at the same place
    lines = streets.limit_lines()
    [line] = lines.loc[lines["etat"] == "corrigée", "geometry"]
    assert line.hausdorff_distance(LineString([(0, 994), (100, 984)])) < 0.3


def test_a_part_of_a_side():
    streets, obstacles = estimated()

    streets.apply_corrections(drawn([(40, 992), (60, 992)]), obstacles)

    rules = streets.data["lineaire"].iloc[0]
    assert [x["valeur"] for x in rules["emprise_droite"]] == [30, 80, 30]
    assert [x["valeur"] for x in rules[DROITE]] == ["estimée", "corrigée", "estimée"]
    assert rules[DROITE][1]["entre"] == pytest.approx([0.4, 0.6], abs=0.02)
    # a second line does not lose the first one
    streets.apply_corrections(drawn([(80, 994), (105, 994)]), obstacles)
    rules = streets.data["lineaire"].iloc[0]
    assert [x["valeur"] for x in rules["emprise_droite"]] == [30, 80, 30, 60]
    assert rules[DROITE][-1]["entre"][1] == 1
    # the whole side again: no rule is left
    streets.apply_corrections(drawn([(-5, 995), (105, 995)]), obstacles)
    row = streets.data.iloc[0]
    assert row["emprise_droite"] == 50 and row[DROITE] == "corrigée"
    assert pd.isna(row["lineaire"]) or DROITE not in row["lineaire"]


def test_a_line_goes_to_the_building_close_to_it():
    streets, obstacles = estimated()
    streets.apply_corrections(drawn([(-5, 1009.3), (105, 1010.6)]), obstacles)
    row = streets.data.iloc[0]
    assert row["emprise_gauche"] == 100 and row[GAUCHE] == "corrigée"


def test_a_checked_estimate():
    streets, obstacles = estimated()
    lines = streets.limit_lines()
    assert lines["cote"].tolist()[:2] == ["gauche", "droite"] or set(
        lines["cote"][lines["arc"] == streets.data.index[0]]
    ) == {"gauche", "droite"}
    mine = lines[lines["arc"] == streets.data.index[0]].assign(etat="validée")
    widths = streets.data[["emprise_gauche", "emprise_droite"]].iloc[0].tolist()

    res = streets.apply_corrections(mine, obstacles)

    row = streets.data.iloc[0]
    assert res["statut"].eq("appliquée").all()
    assert row[["emprise_gauche", "emprise_droite"]].tolist() == widths
    assert row[GAUCHE] == row[DROITE] == "validée"


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ([(-5, 1013), (105, 1013)], "obstacle traversé"),
        ([(-5, 999), (105, 999)], "chaussée rognée"),
        ([(0, 990), (100, 1008)], "axe traversé"),
        ([(0, 900), (100, 900)], "sans rue"),
    ],
)
def test_lines_that_do_not_fit(line, problem):
    streets, obstacles = estimated()
    before = streets.data.copy()

    res = streets.apply_corrections(drawn(line), obstacles)

    assert problem in res["problemes"].iloc[0]
    assert res["statut"].iloc[0] == ("perdue" if problem == "sans rue" else "à revoir")
    names = ["emprise_gauche", "emprise_droite", GAUCHE, DROITE]
    pd.testing.assert_frame_equal(streets.data[names], before[names])
    if problem != "sans rue":
        res = streets.apply_corrections(
            drawn(line),
            obstacles,
            accepted=["obstacle traversé", "chaussée rognée", "axe traversé"],
        )
        assert res["statut"].iloc[0] == "appliquée"


def test_a_line_out_of_the_network():
    streets, obstacles = estimated()
    lines = drawn([(5000, 990), (5100, 990)], [(-5, 992), (105, 992)])
    res = streets.apply_corrections(lines, obstacles)
    assert res["statut"].tolist() == ["hors secteur", "appliquée"]
    assert pd.isna(res["problemes"].iloc[0])


def test_a_line_belongs_to_the_closest_street():
    # a street behind the block, whose rays see the line from the other side
    lines = [((0, 1000), (100, 1000)), ((1, 965), (101, 965))]
    streets, obstacles = estimated(lines, [box(-5, 980, 105, 985)])

    streets.apply_corrections(drawn([(-5, 988), (105, 988)]), obstacles)

    first, second = streets.data.iloc[0], streets.data.iloc[1]
    assert first["emprise_droite"] == 120 and first[DROITE] == "corrigée"
    assert second[GAUCHE] == second[DROITE] == "estimée"


def test_corrections_go_to_the_next_edition():
    streets, obstacles = estimated()
    lines = drawn([(-5, 992), (105, 992)], [(-5, 1009), (105, 1009)])
    kept = streets.apply_corrections(lines, obstacles)
    corrected = streets.data[["emprise_gauche", "emprise_droite"]].iloc[0]

    # the same street, a new building over the line on the right
    walls = [*WALLS, box(20, 985, 80, 995)]
    new, obstacles = estimated(walls=walls)
    res = new.apply_corrections(kept, obstacles)
    assert res["statut"].tolist() == ["à revoir", "appliquée"]
    assert new.data[GAUCHE].iloc[0] == "corrigée"
    assert new.data["emprise_gauche"].iloc[0] == corrected["emprise_gauche"]
    assert new.data[DROITE].iloc[0] == "estimée"

    # an other street at the same place
    new, obstacles = estimated()
    new.data["cleabs"] = new.data["cleabs"] + 1000
    res = new.apply_corrections(kept, obstacles)
    assert res["problemes"].str.contains("autre tronçon").all()
    assert res["cleabs"].ne(kept["cleabs"]).all()


def test_arguments_of_the_corrections():
    streets, obstacles = estimated()
    line = drawn([(-5, 992), (105, 992)])
    with pytest.raises(ValueError, match="same CRS"):
        streets.apply_corrections(line.to_crs(3944))
    with pytest.raises(ValueError, match="unknown problems"):
        streets.apply_corrections(line, accepted=["rien"])
    with pytest.raises(ValueError, match="etat of the lines"):
        streets.apply_corrections(line.assign(etat="fini"))
    with pytest.raises(ValueError, match="must contain lines"):
        streets.apply_corrections(line.assign(geometry=line.buffer(1)))
    empty = streets.apply_corrections(line.iloc[:0], obstacles)
    assert not len(empty) and "statut" in empty
    streets.apply_corrections(line)
    with pytest.raises(ValueError, match="corrected widths"):
        streets.refine_right_of_way(Ground(Cover(5, 7), [PAVED]))


FAR_LINES = [((0, 1000), (100, 1000)), ((100, 1000), (200, 1000))]
FAR_LINES += [((300, 1000), (400, 1000)), ((500, 1000), (600, 1000))]


def refined(walls, lines=FAR_LINES, previous=None, **options):
    """Streets before and after the images, and what was read of them"""
    streets, _ = estimated(lines, walls)
    before = Streets(attrs(streets.data.copy()))
    cover = Cover(5, 7)
    streets.refine_right_of_way(Ground(cover, [PAVED]), previous=previous, **options)
    return before, streets, cover.read


def test_images_are_only_read_where_something_changed():
    walls = [box(-5, 1010, 205, 1015), box(300, 1012, 400, 1015)]
    before, after, everything = refined(walls)
    previous = (before, after)

    *_, read = refined(walls, previous=previous)
    assert read == 0 < everything

    # a new building on the third street
    new = [*walls, box(290, 980, 410, 990)]
    _, whole, _ = refined(new)
    _, part, read = refined(new, previous=previous)
    assert 0 < read < everything / 2
    names = ["emprise_gauche", "emprise_droite", "lineaire", "place_id"]
    for name in names:
        assert part.data[name].equals(whole.data[name])

    # the images changed around the last street
    area = gpd.GeoSeries([box(550, 1005, 560, 1010)], crs=2154)
    *_, read = refined(walls, previous=previous, changed=area)
    assert 0 < read < everything / 2

    # the second street is gone: the first one is not joined to it any more
    lines = [FAR_LINES[0], *FAR_LINES[2:]]
    _, whole, _ = refined(walls, lines)
    _, part, read = refined(walls, lines, previous=previous)
    assert 0 < read < everything / 2
    for name in names:
        assert part.data[name].equals(whole.data[name])


def test_roundabout_kept_from_the_edition_before():
    def make(radius, previous=None, **options):
        streets, obstacles = roundabout_streets()
        streets.add_right_of_way(obstacles)
        before = Streets(attrs(streets.data.copy()))
        streets.refine_right_of_way(
            Ground(Disc(radius), [PAVED]), previous=previous, **options
        )
        return before, streets

    previous = make(24)
    widths = ["emprise_gauche", "emprise_droite", "lineaire"]
    _, same = make(24, previous)
    pd.testing.assert_frame_equal(same.data[widths], previous[1].data[widths])
    # the images changed at the end of the street: the roundabout is read again
    area = gpd.GeoSeries([box(930, 995, 936, 1005)], crs=2154)
    _, other = make(28, previous, changed=area)
    _, whole = make(28)
    pd.testing.assert_frame_equal(other.data[widths], whole.data[widths])


def test_a_side_street_is_not_crossed():
    lines = [((0, 1000), (100, 1000)), ((50, 996), (50, 940))]
    streets, obstacles = estimated(lines)
    res = streets.apply_corrections(drawn([(-5, 990), (105, 990)]), obstacles)
    assert res["statut"].tolist() == ["appliquée"]
    assert streets.data["emprise_droite"].iloc[0] == 100


def test_previous_is_checked():
    before, after, _ = refined(WALLS)
    other = copy.copy(after)
    other.data = after.data.iloc[1:]
    with pytest.raises(ValueError, match="the same streets"):
        refined(WALLS, previous=(before, other))
    after.apply_corrections(drawn([(-5, 992), (105, 992)]))
    with pytest.raises(ValueError, match="corrected widths"):
        refined(WALLS, previous=(before, after))
