"""Cross-section profiles"""

import numpy as np
import pandas as pd
import pytest
from test_asymmetry import LEFT, LINE, RIGHT
from test_ground import measured
from test_sidewalks import sidewalks
from test_streets import SCHEMA

from urbanstreets import Streets
from urbanstreets.profiles import _without_short_runs
from urbanstreets.rightofway import intervals

PISTE = {"type": "Piste", "sens": True, "decalage": float("nan")}


def profiled(*args, **columns):
    streets = sidewalks(*args, **columns)
    streets.add_profiles()
    return streets


def profile(*args, **columns):
    """Profile of the first street, types and widths in decimetres"""
    row = profiled(*args, **columns).data.iloc[0]
    if pd.isna(row["profil"]):
        return None
    return row["profil"], list(row["profil_largeurs"])


@pytest.mark.parametrize(
    "columns, types, widths",
    [
        ({}, "s d= s", [35, 30, 35]),
        ({"nombre_de_voies": 2}, "s d< d> s", [20, 30, 30, 20]),
        ({"nombre_de_voies": 3}, "s d< d= d> s", [5, 30, 30, 30, 5]),
        ({"nombre_de_voies": 2, SCHEMA.dir_vl: True}, "s d> d> s", [20, 30, 30, 20]),
        # wider than its lanes: a space on both sides
        ({"nombre_de_voies": 1, "largeur_de_chaussee": 5.0}, "s x d= x s", None),
    ],
)
def test_lanes(columns, types, widths):
    base = {"nombre_de_voies": 1, "largeur_de_chaussee": None}
    found, size = profile(5, 5, **base | columns)
    assert found == types
    assert widths is None or size == widths
    # the widths of the sidewalks are in decimetres
    assert abs(sum(size) - 100) <= 1


@pytest.mark.parametrize(
    "column, lane, types",
    [
        ("amenagement_cyclable_gauche", PISTE, "s b> d< d> s"),
        ("amenagement_cyclable_droit", PISTE | {"sens": False}, "s d< d> b< s"),
        ("amenagement_cyclable_gauche", PISTE | {"type": "Mixte"}, "m d< d> s"),
        ("amenagement_cyclable_gauche", PISTE | {"decalage": 30.0}, "s d< d> s"),
        ("voie_bus_gauche", {"sens": True, "decalage": 5.0}, "s B> d< d> s"),
        # one of the lanes of the carriageway
        ("voie_bus_droit", {"sens": True, "decalage": float("nan")}, "s d= B> s"),
        ("tramway_gauche", {"voies": 2.0, "decalage": 6.0}, "s l d< d> s"),
        # among the cars
        ("tramway_gauche", {"voies": 2.0, "decalage": 1.0}, "s d< d> s"),
    ],
)
def test_lanes_beside_the_cars(column, lane, types):
    found, widths = profile(12, 12, nombre_de_voies=2, **{column: lane})
    assert found == types
    assert sum(widths) == 240
    assert len(widths) == len(types.split())


def test_lanes_are_in_the_order_of_their_distance():
    lanes = {
        "amenagement_cyclable_gauche": PISTE | {"decalage": 9.0},
        "voie_bus_gauche": {"sens": False, "decalage": 5.0},
    }
    assert profile(14, 14, nombre_de_voies=2, **lanes)[0] == "s b> B< d< d> s"


def test_narrow_street_has_narrow_lanes():
    found = profile(2.5, 2.5, state="cadastre", nombre_de_voies=2)
    assert found == ("d< d>", [25, 25])


def test_one_way_of_a_dual_carriageway_has_half_a_profile():
    way = {"id": 1, "cote": "droite", "debut": 0.0, "fin": 100.0, "decalage": 4.0}
    columns = {"double_chaussee": way, SCHEMA.dir_vl: True, "nombre_de_voies": 2}
    found = profile(None, None, parts=[(RIGHT, 0, 1, 9)], **columns)
    # the carriageway goes from 1 to 7 m
    assert found == ("t d> d> s", [10, 30, 30, 20])


def test_streets_closed_to_cars_squares_and_motorways():
    assert profile(5, 6, **{SCHEMA.acces_vl: False}) == ("f", [110])
    assert profile(5, 6, place_id=1) is None
    found = profile(5, 6, nature_detaillee="Bretelle", nombre_de_voies=2)
    assert found == ("x d< d> x", [20, 30, 30, 30])


def test_profiles_along_the_street(tmp_path):
    # the line is 100 m long: 3 m is too short for a profile
    parts = [(LEFT, 0, 0.4, 5), (LEFT, 0.4, 0.43, 7), (LEFT, 0.43, 0.9, 10)]
    streets = profiled(None, None, parts=[*parts, (RIGHT, 0, 1, 6)], nombre_de_voies=2)
    table = intervals(streets.data, "profil_largeurs")
    table = table[table["arc"].eq(0) & table["value"].notna()]
    assert [list(x) for x in table["value"]] == [[20, 30, 30, 30], [70, 30, 30, 30]]
    assert table[["start", "end"]].to_numpy().tolist() == [[0, 0.4], [0.4, 0.9]]
    # the longest one
    assert list(streets.data["profil_largeurs"].iloc[0]) == [70, 30, 30, 30]

    before = streets.data[["profil", "profil_largeurs"]].copy()
    streets.add_profiles()
    pd.testing.assert_frame_equal(streets.data[before.columns], before)
    streets.to_parquet(tmp_path / "streets.parquet")
    data = Streets.from_parquet(tmp_path / "streets.parquet").data
    assert sorted(data["profil"].dropna()) == sorted(before["profil"].dropna())


def test_short_runs_take_their_longest_neighbour():
    arc = np.array([0, 0, 0, 0, 1, 1, 1, 2])
    size = np.array([20, 3, 2, 30, 4, 9, 2, 1.0])
    key = np.array([0, 1, 2, 3, 4, -1, 5, 6])
    # 2 m go to the 30 m beside, then the 3 m too. A junction takes nothing
    found = _without_short_runs(arc, size, key)
    assert found.tolist() == [0, 3, 3, 3, 4, -1, 5, 6]


def test_sidewalks_are_needed():
    streets, _ = measured(LINE, [])
    with pytest.raises(ValueError, match="add_sidewalks"):
        streets.add_profiles()
