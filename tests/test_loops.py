"""Tests of BDTopoFilter.drop_unnamed_loops, on small hand-made tables."""

import pandas as pd
import pytest

from urbanstreets import BDTopoFilter, BDTopoRouteSchema

SCHEMA = BDTopoRouteSchema()
S, T = SCHEMA.source, SCHEMA.target
NAME, ACCESS = SCHEMA.nom_rue, SCHEMA.acces_vl


def make_filter(rows: list[tuple]) -> BDTopoFilter:
    """A BDTopoFilter holding rows of (from, to, name, access), without reading
    files."""
    f = object.__new__(BDTopoFilter)
    f.schema = SCHEMA
    f.data = pd.DataFrame(rows, columns=[S, T, NAME, ACCESS]).astype(
        {S: "int64", T: "int64", NAME: "string", ACCESS: "string"}
    )
    return f


# a road 1-2 with a loop at node 2, as a turning loop at the end of a dead end
ROAD = (1, 2, "Rue des Lilas", "Libre")


@pytest.mark.parametrize(
    "access, kept",
    [
        ("Libre", True),
        ("A péage", True),
        ("Restreint aux ayants droit", True),  # serves residents
        (None, True),  # unknown access
        ("Physiquement impossible", False),
    ],
)
def test_unnamed_loop_by_access(access, kept):
    f = make_filter([ROAD, (2, 2, None, access)])
    f.drop_unnamed_loops()
    assert (len(f.data) == 2) is kept


def test_unnamed_loop_not_attached():
    # a loop on a node with no other arc is dropped, even open to cars
    f = make_filter([ROAD, (5, 5, None, "Libre")])
    f.drop_unnamed_loops()
    assert f.data[S].to_list() == [1]


def test_loop_attached_by_its_target_side():
    # the other arc reaches the loop node as its target
    f = make_filter([(2, 1, "Rue des Lilas", "Libre"), (2, 2, None, "Libre")])
    f.drop_unnamed_loops()
    assert len(f.data) == 2


def test_named_loop_kept():
    f = make_filter([ROAD, (2, 2, "Impasse des Lilas", "Physiquement impossible")])
    f.drop_unnamed_loops()
    assert len(f.data) == 2


def test_arcs_that_are_not_loops_kept():
    f = make_filter([ROAD, (2, 3, None, "Physiquement impossible")])
    f.drop_unnamed_loops()
    assert len(f.data) == 2


def test_no_car_mask():
    # after set_vl_acces, access is a boolean: False means no car access
    f = make_filter([ROAD, (2, 2, None, None), (1, 1, None, None), (3, 2, "Rue", None)])
    no_car = pd.Series([False, True, pd.NA, False], dtype="boolean")
    f.drop_unnamed_loops(no_car)
    # the loop at 2 is dropped, the loop at 1 has an unknown access and is kept
    assert sorted(zip(f.data[S], f.data[T], strict=True)) == [(1, 1), (1, 2), (3, 2)]


def test_rural_loop_dropped():
    # an unnamed rural loop is dropped even if cars can use it
    f = make_filter([ROAD, (2, 2, None, "Libre"), (2, 2, None, "Libre")])
    f.data["nature"] = ["Route à 1 chaussée", "Route empierrée", "Route à 1 chaussée"]
    f.drop_unnamed_loops()
    assert f.data["nature"].to_list() == ["Route à 1 chaussée"] * 2
