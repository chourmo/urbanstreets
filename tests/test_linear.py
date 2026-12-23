"""Tests of the linear values of merged arcs: rules along the arcs, scalar values."""

import numpy as np
import pandas as pd
import pyarrow as pa

from urbanstreets.filter import BDTopoFilter
from urbanstreets.utils import (
    align_arrow,
    any_true,
    linear_rules,
    longest_value,
    row_lists,
)


def frame(ids, values, starts, ends, dtype="string[pyarrow]") -> pd.DataFrame:
    return pd.DataFrame(
        {"id": ids, "v": values, "debut": starts, "fin": ends},
        index=range(100, 100 + len(ids)),
    ).astype({"id": "int64[pyarrow]", "v": dtype})


def rules(df, values=("v",), names=None) -> dict:
    """Run linear_rules and return {id: [(valeur, [debut, fin]), ...]}."""
    res = linear_rules(df, "id", list(values), "debut", "fin", names=names)
    lists = pa.array(res.array).to_pylist()
    return {
        i: [(r["valeur"], r["entre"]) for r in rows]
        for i, rows in zip(res.index, lists, strict=True)
    }


def test_value_stops_at_gap():
    # id 1: A on [0, 0.25], unknown on [0.25, 0.5], A again on [0.5, 1]
    df = frame(
        [1, 1, 1, 1],
        ["A", None, "A", "A"],
        [0.0, 0.25, 0.5, 0.75],
        [0.25, 0.5, 0.75, 1.0],
    )
    assert rules(df)[1] == [("A", [0.0, 0.25]), ("A", [0.5, 1.0])]


def test_changing_and_constant_values():
    df = frame(
        [1, 1, 1, 2, 2],
        ["A", "A", "B", "B", "B"],
        [0.0, 0.25, 0.5, 0.0, 0.5],
        [0.25, 0.5, 1.0, 0.5, 1.0],
    )
    res = rules(df)
    assert res[1] == [("A", [0.0, 0.5]), ("B", [0.5, 1.0])]
    # the same value on the whole arc: no rules
    assert 2 not in res


def test_gaps_at_both_ends_and_empty_id():
    df = frame(
        [1, 1, 1, 2, 2],
        [None, "A", None, None, None],
        [0.0, 0.25, 0.75, 0.0, 0.5],
        [0.25, 0.75, 1.0, 0.5, 1.0],
    )
    res = rules(df)
    assert res[1] == [("A", [0.25, 0.75])]
    # an id without any value has no rules
    assert 2 not in res


def test_numeric_values_keep_their_type():
    df = frame(
        [7, 7, 7], [2, None, 3], [0.0, 0.5, 0.75], [0.5, 0.75, 1.0], "int16[pyarrow]"
    )
    res = linear_rules(df, "id", ["v"], "debut", "fin")
    assert res.dtype.pyarrow_dtype.value_type.field("valeur").type == pa.int16()
    assert rules(df)[7] == [(2, [0.0, 0.5]), (3, [0.75, 1.0])]


def test_struct_values():
    df = frame([1, 1, 1], [None, None, None], [0.0, 0.5, 0.75], [0.5, 0.75, 1.0])
    df["h"] = pd.array([3.5, 3.5, None], dtype="float64[pyarrow]")
    df["w"] = pd.array([None, 2.0, None], dtype="float64[pyarrow]")
    res = rules(df, ["h", "w"], names=["hauteur", "largeur"])
    assert res[1] == [
        ({"hauteur": 3.5, "largeur": None}, [0.0, 0.5]),
        ({"hauteur": 3.5, "largeur": 2.0}, [0.5, 0.75]),
    ]


def test_longest_value():
    df = frame(
        [1, 1, 1, 2, 2, 3],
        ["A", "B", "A", None, "C", None],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    )
    df["length"] = [10.0, 25.0, 20.0, 100.0, 1.0, 5.0]
    res = longest_value(df, "id", "v", "length")
    # A: 30 m, B: 25 m; Na values are skipped; no value: no row
    assert res.to_dict() == {1: "A", 2: "C"}
    assert res.dtype == "string[pyarrow]"


def test_any_true():
    df = frame([1, 1, 2, 2, 3], [None] * 5, [0] * 5, [0] * 5)
    df["b"] = pd.array([None, True, False, None, None], dtype="bool[pyarrow]")
    res = any_true(df, "id", "b")
    assert res[1] is True or res[1] == True  # noqa: E712
    assert res[2] == False  # noqa: E712
    assert pd.isna(res[3])


def test_row_lists_and_align():
    df = frame([1, 1, 4], ["12", "20", "3B"], [0.0, 0.4, 0.0], [0.4, 1.0, 1.0])
    df["f"] = pd.array(["18", None, "7"], dtype="string[pyarrow]")
    res = row_lists(df, "id", {"debut": "v", "fin": "f"}, "debut", "fin")
    aligned = align_arrow(res, pd.Index([4, 2, 1])).to_pylist()
    assert aligned[0] == [{"debut": "3B", "fin": "7", "entre": [0.0, 1.0]}]
    assert aligned[1] is None
    assert aligned[2] == [
        {"debut": "12", "fin": "18", "entre": [0.0, 0.4]},
        {"debut": "20", "fin": None, "entre": [0.4, 1.0]},
    ]


def test_linear_positions():
    df = pd.DataFrame({"id": [1, 1, 1, 2, 3, 3], "l": [1.0, 2.0, 7.0, 5.0, 0.0, 0.0]})
    debut, fin = BDTopoFilter.linear_positions(df, "id", "l")
    np.testing.assert_allclose(debut, [0.0, 0.1, 0.3, 0.0, 0.0, 0.0])
    # an arc without length: every row on the whole arc
    np.testing.assert_allclose(fin, [0.1, 0.3, 1.0, 1.0, 1.0, 1.0])
    assert debut.dtype == fin.dtype == np.float64
    # a row starts exactly where the previous one ends
    assert (debut[1:3] == fin[0:2]).all()
