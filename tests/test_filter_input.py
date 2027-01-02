"""BDTopoFilter from a BDTopoParser in memory, or from its cache folder"""

import pandas as pd
import pytest
from test_pipeline import SCHEMA, write_gpkg

from urbanstreets import BDTopoFilter, BDTopoParser


def without_created(value):
    """A provenance without its timestamps, which change between two runs"""
    if isinstance(value, dict):
        return {k: without_created(v) for k, v in value.items() if k != "created"}
    if isinstance(value, list):
        return [without_created(v) for v in value]
    return value


@pytest.fixture(scope="module")
def parser(tmp_path_factory) -> BDTopoParser:
    gpkg = tmp_path_factory.mktemp("filter_input") / "bdtopo.gpkg"
    write_gpkg(gpkg)
    return BDTopoParser(str(gpkg), SCHEMA, metadata=True)


@pytest.fixture(scope="module")
def cache(parser, tmp_path_factory):
    folder = tmp_path_factory.mktemp("filter_input_cache")
    parser.to_parquet(folder)
    return folder


@pytest.mark.parametrize("merge_arcs", [True, False])
def test_parser_as_cache(parser, cache, merge_arcs):
    from_cache = BDTopoFilter(cache, SCHEMA, merge_arcs=merge_arcs)
    from_parser = BDTopoFilter(parser, SCHEMA, merge_arcs=merge_arcs)
    pd.testing.assert_frame_equal(from_parser.data, from_cache.data)
    assert without_created(from_parser.data.attrs) == without_created(
        from_cache.data.attrs
    )
    assert from_parser.cache_path is None
    assert from_parser.parser is parser


def test_parser_not_modified(parser):
    before = parser.data.copy()
    attrs = dict(parser.data.attrs)
    BDTopoFilter(parser, SCHEMA)
    pd.testing.assert_frame_equal(parser.data, before)
    assert parser.data.attrs == attrs


def test_wrong_type():
    with pytest.raises(TypeError, match="BDTopoParser"):
        BDTopoFilter(1, SCHEMA)


def test_length_and_display(parser):
    streets = BDTopoFilter(parser, SCHEMA, components=None)
    for data in (parser, streets):
        name = type(data).__name__
        assert len(data) == len(data.data) > 0
        assert repr(data) == f"{name}({len(data)} arcs, crs='EPSG:2154')"
