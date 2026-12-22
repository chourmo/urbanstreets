"""Tests of merge_linear_struct: ranges of values along merged arcs."""

import pandas as pd
import pyarrow as pa

from urbanstreets.utils import merge_linear_struct


def merge(ids, values, starts, ends, dtype="string[pyarrow]") -> dict:
    """Run merge_linear_struct and return {id: (debut, fin, valeur)} as lists."""
    df = pd.DataFrame(
        {"id": ids, "v": values, "debut": starts, "fin": ends},
        index=range(100, 100 + len(ids)),
    ).astype(
        {
            "id": "int64[pyarrow]",
            "v": dtype,
            "debut": "float32[pyarrow]",
            "fin": "float32[pyarrow]",
        }
    )
    res = merge_linear_struct(
        df, "id", "debut", "fin", "valeur", "v", drop_first_last_pos=False
    )
    rows = pa.array(res.array).to_pylist()
    return {
        i: (r["debut"], r["fin"], r["valeur"])
        for i, r in zip(res.index, rows, strict=True)
    }


def test_value_stops_at_gap():
    # id 1: A on [0, 0.25], unknown on [0.25, 0.5], A again on [0.5, 1]
    res = merge(
        [1, 1, 1, 1],
        ["A", None, "A", "A"],
        [0.0, 0.25, 0.5, 0.75],
        [0.25, 0.5, 0.75, 1.0],
    )
    assert res[1] == ([0.0, 0.5], [0.25, 1.0], ["A", "A"])


def test_continuous_and_changing_values():
    res = merge(
        [1, 1, 1, 2, 2],
        ["A", "A", "B", "B", "B"],
        [0.0, 0.25, 0.5, 0.0, 0.5],
        [0.25, 0.5, 1.0, 0.5, 1.0],
    )
    assert res[1] == ([0.0, 0.5], [0.5, 1.0], ["A", "B"])
    # same value on the next id: a new range
    assert res[2] == ([0.0], [1.0], ["B"])


def test_gaps_at_both_ends_and_empty_id():
    res = merge(
        [1, 1, 1, 2, 2],
        [None, "A", None, None, None],
        [0.0, 0.25, 0.75, 0.0, 0.5],
        [0.25, 0.75, 1.0, 0.5, 1.0],
    )
    assert res[1] == ([0.25], [0.75], ["A"])
    # an id without any value has no range
    assert 2 not in res


def test_numeric_gap():
    res = merge(
        [7, 7, 7],
        [2, None, 2],
        [0.0, 0.5, 0.75],
        [0.5, 0.75, 1.0],
        dtype="int16[pyarrow]",
    )
    assert res[7] == ([0.0, 0.75], [0.5, 1.0], [2, 2])
