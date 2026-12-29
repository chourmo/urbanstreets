"""Unique cleabs of the arcs, once the BD TOPO arcs are cut and merged"""

import pandas as pd
import pyarrow as pa
import pytest
import shapely
from test_dualcarriageways import avenue
from test_pipeline import (  # noqa: F401
    SCHEMA,
    bridge_cache,
    bus_cache,
    cache,
    dead_end_cache,
    departure_cache,
)
from test_roundabouts import triangle

from urbanstreets import BDTopoFilter, split_linear
from urbanstreets.cleabs import unique_cleabs
from urbanstreets.dualcarriageways import merge_dual_carriageways
from urbanstreets.roundabouts import merge_roundabout_branches
from urbanstreets.utils import to_arrow

TRONCONS = pa.list_(
    pa.struct([("cleabs", pa.int64()), ("entre", pa.list_(pa.float64()))])
)


def unique(arcs: list[list[tuple]], length: list[float]) -> list[int]:
    """unique_cleabs of arcs given by their [(cleabs, debut, fin), …]"""
    lists = [[{"cleabs": c, "entre": [d, f]} for c, d, f in a] for a in arcs]
    # an index that is not the position of the rows
    index = pd.Index(range(10, 10 + len(arcs)))
    cleabs = pd.Series([min(c for c, _, _ in a) for a in arcs], index)
    res = unique_cleabs(
        cleabs.astype("int64[pyarrow]"),
        pd.Series(pd.arrays.ArrowExtensionArray(pa.array(lists, TRONCONS)), index),
        pd.Series(length, index),
    )
    assert res.dtype == "int64[pyarrow]"
    assert res.index.equals(index)
    assert res.is_unique
    return res.tolist()


def test_nothing_cut():
    assert unique([[(5, 0, 0.5), (3, 0.5, 1)], [(4, 0, 1)]], [10, 10]) == [3, 4]


def test_cut_cleabs_left_to_the_whole_ones():
    # 1 is cut, each part merged with its neighbour: it names neither arc
    arcs = [[(7, 0, 0.5), (1, 0.5, 1)], [(1, 0, 0.5), (6, 0.5, 1)]]
    assert unique(arcs, [10, 10]) == [7, 6]


def test_longest_part():
    # a part alone keeps the cleabs, even shorter than the part merged elsewhere
    arcs = [[(7, 0, 0.5), (1, 0.5, 1)], [(1, 0, 1)]]
    assert unique(arcs, [100, 5]) == [7, 1]
    # two parts alone: the longest one, the first one on equal lengths
    assert unique([[(1, 0, 1)], [(1, 0, 1)]], [5, 10]) == [-1, 1]
    assert unique([[(1, 0, 1)], [(1, 0, 1)]], [10, 10]) == [1, -1]
    # the length of the part, not of the arc
    arcs = [[(1, 0, 0.1), (2, 0.1, 1)], [(1, 0, 1)], [(2, 0, 1)]]
    assert unique(arcs, [100, 50, 20]) == [2, 1, -1]


def test_parts_of_the_same_arc():
    # both parts back in one arc, as on a road cut then merged: not cut any more
    assert unique([[(1, 0, 0.4), (1, 0.4, 1)], [(2, 0, 1)]], [10, 10]) == [1, 2]


def longer_side() -> pd.DataFrame:
    """An avenue whose south carriageway goes on alone for 200 m, in one arc"""
    df = avenue()
    ends = {"s1": [(400, -10, 2), (0, -10, 0)], "east_s": [(400, -10, 2), (260, 0, 2)]}
    for key, points in ends.items():
        df.loc[df["cleabs"] == key, "geometry"] = shapely.LineString(points)
    return df


@pytest.mark.parametrize("step", ["roundabouts", "dual_carriageways"])
def test_steps_that_cut(step):
    # the merging step cuts an arc of the example, whose parts share a cleabs
    if step == "roundabouts":
        out, _ = merge_roundabout_branches(triangle(), SCHEMA)
    else:
        out, _ = merge_dual_carriageways(longer_side(), SCHEMA)
    codes = pd.factorize(out["cleabs"])[0] + 1
    assert pd.Series(codes).duplicated().any()
    arcs = [[(c, 0, 1)] for c in codes.tolist()]
    res = unique(arcs, out.geometry.length.tolist())
    # every BD TOPO arc still names one arc
    assert {x for x in res if x > 0} == set(codes.tolist())


@pytest.mark.parametrize("merge_arcs", [True, False])
@pytest.mark.parametrize(
    "name", ["cache", "bus_cache", "bridge_cache", "dead_end_cache", "departure_cache"]
)
def test_network(name, merge_arcs, request):
    folder = request.getfixturevalue(name)
    df = BDTopoFilter(folder, SCHEMA, merge_arcs=merge_arcs).data
    assert df["cleabs"].is_unique and df["cleabs"].notna().all()
    check_troncons(df)
    if name == "departure_cache" and not merge_arcs:
        assert df["cleabs"].lt(0).any()
    if not merge_arcs:
        return
    # the BD TOPO arcs of the parts are kept when an arc is split again
    split = split_linear(df, troncons=True)
    assert split.loc[split["cleabs"].lt(0), SCHEMA.troncons].notna().all()


def check_troncons(df: pd.DataFrame) -> None:
    """A cleabs is a BD TOPO arc of its arc, or a negative number with troncons"""
    has = df[SCHEMA.troncons].notna()
    assert has[df["cleabs"].lt(0)].all()
    lists = to_arrow(df.loc[has, SCHEMA.troncons].array).to_pylist()
    for own, troncons in zip(df.loc[has, "cleabs"], lists, strict=True):
        assert own < 0 or own in {t["cleabs"] for t in troncons}
