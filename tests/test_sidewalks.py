"""Widths of the sidewalks"""

import pandas as pd
import pytest
from test_asymmetry import LEFT, LINE, RIGHT, structs
from test_ground import measured
from test_streets import SCHEMA

from urbanstreets.rightofway import intervals
from urbanstreets.widths import _set_widths

COLUMNS = ["trottoir_gauche", "trottoir_droit"]


def sidewalks(left, right, state=None, parts=None, **columns):
    """Streets of 6 m with their sidewalks, from the width of both sides of the first
    one, or from parts (side, start, end, width)"""
    streets, _ = measured(LINE, [])
    first = streets.data.index[0]
    for name, value in columns.items():
        if isinstance(value, dict):
            streets.data[name] = structs(streets, value)
        else:
            streets.data.loc[first, name] = value
    parts = parts or [(LEFT, 0, 1, left), (RIGHT, 0, 1, right)]
    parts = pd.DataFrame(parts, columns=["side", "start", "end", "value"])
    _set_widths(streets, parts.assign(arc=0, state=state))
    streets.data["emprise_place"] = None
    streets.add_sidewalks()
    return streets


def widths(*args, **columns):
    """Widths of both sidewalks in metres, None for one not known"""
    row = sidewalks(*args, **columns).data[COLUMNS].iloc[0]
    return [None if pd.isna(x) else x / 10 for x in row]


@pytest.mark.parametrize(
    "left, right, expected",
    [
        (5, 6, [2, 3]),
        # the carriageway moves to leave 1.5 m, by 2 m at most and not more than half
        (4, 7, [1.5, 3.5]),
        (4, 5, [1.5, 1.5]),
        # a side at its minimum is not known, and does not move the carriageway
        (3, 7, [None, 4]),
    ],
)
def test_what_the_carriageway_leaves(left, right, expected):
    assert widths(left, right) == expected


def test_no_sidewalk_is_not_an_unknown_one():
    assert widths(3, 3, state="cadastre") == [0, 0]
    assert widths(3, 3) == [None, None]
    assert widths(5, 6, nature_detaillee="Bretelle") == [0, 0]


def test_default_widths_of_the_carriageway_are_not_measured():
    # 4 m for 2 lanes are read as 6 m
    lanes = {"nombre_de_voies": 2, "largeur_de_chaussee": 4.0}
    assert widths(5, 6, **lanes) == [2, 3]
    assert widths(5, 6, **lanes | {"largeur_de_chaussee": 4.5}) == [2.8, 3.8]


@pytest.mark.parametrize(
    "column, lane, expected",
    [
        ("amenagement_cyclable_gauche", {"type": "Piste", "decalage": None}, 5),
        # the room between the carriageway and a path is for the sidewalk
        ("amenagement_cyclable_gauche", {"type": "Piste", "decalage": 7.0}, 5),
        # beyond the right-of-way, and a path on the sidewalk
        ("amenagement_cyclable_gauche", {"type": "Piste", "decalage": 12.0}, 7),
        ("amenagement_cyclable_gauche", {"type": "Mixte", "decalage": None}, 7),
        ("voie_bus_gauche", {"sens": True, "decalage": 5.0}, 3.5),
        ("voie_bus_gauche", {"sens": True, "decalage": None}, 7),
        ("tramway_gauche", {"voies": 2.0, "decalage": 6.0}, 1),
        ("tramway_gauche", {"voies": 2.0, "decalage": 1.0}, 7),
    ],
)
def test_lanes_take_room(column, lane, expected):
    if lane["decalage"] is None:
        # a field with a type
        lane = lane | {"decalage": float("nan")}
    # the other sidewalk is wide enough for the carriageway to stay
    left = widths(10, 6, **{column: lane})[0]
    if expected == 1:
        # 1 m is less than 1.5 m: the carriageway moves
        expected = 1.5
    assert left == expected


def test_details_along_the_street():
    parts = [(LEFT, 0, 0.4, 5), (LEFT, 0.4, 0.9, 8), (RIGHT, 0, 1, 6)]
    streets = sidewalks(None, None, parts=parts)

    table = intervals(streets.data, COLUMNS[0])
    table = table[table["arc"].eq(0) & table["value"].notna()]
    assert table[["start", "end", "value"]].to_numpy().tolist() == [
        [0, 0.4, 20],
        [0.4, 0.9, 50],
    ]
    assert streets.data[COLUMNS[0]].dtype == "uint16[pyarrow]"
    # the longest part
    assert streets.data[COLUMNS].iloc[0].tolist() == [50, 30]
    # a second call gives the same widths
    before = streets.data[COLUMNS].copy()
    streets.add_sidewalks()
    pd.testing.assert_frame_equal(streets.data[COLUMNS], before)


def test_squares_and_streets_without_cars_have_none():
    assert widths(5, 6, place_id=1) == [None, None]
    assert widths(5, 6, **{SCHEMA.acces_vl: False}) == [None, None]


def test_one_way_of_a_dual_carriageway():
    way = {"id": 1, "cote": "droite", "debut": 0.0, "fin": 100.0, "decalage": 4.0}
    parts = [(RIGHT, 0, 1, 9)]
    columns = {"double_chaussee": way, SCHEMA.dir_vl: True}

    assert widths(None, None, parts=parts, **columns) == [None, 2]


def test_columns_are_needed():
    streets, _ = measured(LINE, [])
    with pytest.raises(ValueError, match="add_right_of_way"):
        streets.add_sidewalks()
