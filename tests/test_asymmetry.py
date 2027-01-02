"""Sides of the right-of-way much wider than the other one"""

import pandas as pd
import pyarrow as pa
import pytest
from test_ground import measured
from test_streets import SCHEMA

from urbanstreets import RightOfWayOptions
from urbanstreets.widths import _set_widths, stored_states

LINE = [((0, 1000), (100, 1000))]
LEFT, RIGHT = 1, -1


def structs(streets, *values):
    """A column of structs, for the first streets"""
    values = [*values, *[None] * (len(streets.data) - len(values))]
    array = pa.array(values)
    return pd.Series(pd.arrays.ArrowExtensionArray(array), index=streets.data.index)


def balanced(*parts, lines=LINE, options=None, place=None, ways=(), **columns):
    """Widths of streets of 6 m after the method, from parts (arc, side, start, end,
    width, state or none), as (arc, side): [(start, end, width at its middle)]"""
    streets, _ = measured(lines, [])
    for name, values in columns.items():
        streets.data[name] = structs(streets, *values)
    streets.data[SCHEMA.dir_vl] = pd.array(
        [*ways, *[None] * (len(streets.data) - len(ways))], dtype="bool[pyarrow]"
    )
    names = ["arc", "side", "start", "end", "value", "state"]
    parts = pd.DataFrame([(*x, None)[:6] for x in parts], columns=names)
    _set_widths(streets, parts)
    streets.data["emprise_place"] = None
    streets.data["place_id"] = place
    streets.balance_right_of_way(options)
    res = stored_states(streets).round(3)
    res["part"] = list(zip(res["start"], res["end"], res["value"], strict=True))
    return res.groupby(["arc", "side"])["part"].agg(list).to_dict()


@pytest.mark.parametrize(
    "left, right, expected",
    [
        # 2 m beyond the carriageway on the right: 8 m on the left, from 3 m
        (20, 5, 11),
        (10.5, 5, 10.5),
        # 5 m are always left
        (20, 3.5, 8),
        # nothing known on the right, but for a left side without any limit
        (20, 3, 20),
        (25, 3, 8),
    ],
)
def test_a_side_much_wider_than_the_other_one(left, right, expected):
    res = balanced((0, LEFT, 0, 1, left), (0, RIGHT, 0, 1, right))

    assert res == {(0, LEFT): [(0, 1, expected)], (0, RIGHT): [(0, 1, right)]}


def test_sides_are_compared_along_the_street():
    res = balanced(
        *((0, LEFT, 0, 0.4, 20), (0, LEFT, 0.4, 1, 5)),
        *((0, RIGHT, 0, 0.2, 5), (0, RIGHT, 0.2, 0.6, 4), (0, RIGHT, 0.6, 1, 20)),
    )

    assert res[0, LEFT] == [(0, 0.2, 11), (0.2, 0.4, 8), (0.4, 1, 5)]
    assert res[0, RIGHT] == [(0, 0.2, 5), (0.2, 0.6, 4), (0.6, 1, 11)]


def test_ratio_and_floor_are_options():
    options = RightOfWayOptions(side_ratio=3, side_floor=2)
    res = balanced((0, LEFT, 0, 1, 20), (0, RIGHT, 0, 1, 5), options=options)

    assert res[0, LEFT] == [(0, 1, 9)]


@pytest.mark.parametrize("state", ["cadastre", "corrigée", "validée"])
def test_known_widths_do_not_change(state):
    res = balanced((0, LEFT, 0, 1, 20, state), (0, RIGHT, 0, 1, 5))

    assert res[0, LEFT] == [(0, 1, 20)]


def test_the_streets_of_a_square_do_not_change():
    place = [1] + [None] * 5
    res = balanced((0, LEFT, 0, 1, 20), (0, RIGHT, 0, 1, 5), place=place)

    assert res[0, LEFT] == [(0, 1, 20)]


@pytest.mark.parametrize("offset, expected", [(None, 13), (11, 20), (21, 11)])
def test_lanes_are_not_space(offset, expected):
    # a bike path of 2 m beside the carriageway, far from it, or beyond the limit
    lane = {"type": "Piste", "decalage": offset}
    parts = (0, LEFT, 0, 1, 20), (0, RIGHT, 0, 1, 5)
    res = balanced(*parts, amenagement_cyclable_gauche=[lane])

    assert res[0, LEFT] == [(0, 1, expected)]


def test_two_ways_of_a_dual_carriageway_face_each_other():
    # drawn along the same median of 200 m, the way on the left from 100 to 200 m, and
    # backwards: its traffic goes to the start of the median
    lines = [((0, 1000), (200, 1000)), ((200, 1000), (100, 1000))]
    way = {"id": 1, "decalage": 4.0}
    dual = [
        way | {"cote": "droite", "debut": 0.0, "fin": 200.0},
        way | {"cote": "gauche", "debut": 100.0, "fin": 200.0},
    ]
    res = balanced(
        # 7 m is the edge of the carriageways
        *((0, RIGHT, 0, 1, 24), (1, RIGHT, 0, 0.5, 9), (1, RIGHT, 0.5, 1, 8)),
        lines=lines,
        double_chaussee=dual,
        ways=[True, True],
    )

    # nothing in front of the first half
    assert res[0, RIGHT] == [(0, 0.5, 24), (0.5, 0.75, 12), (0.75, 1, 15)]
    assert res[1, RIGHT] == [(0, 0.5, 9), (0.5, 1, 8)]


def test_columns_are_needed():
    streets, _ = measured(LINE, [])
    with pytest.raises(ValueError, match="add_right_of_way"):
        streets.balance_right_of_way()
