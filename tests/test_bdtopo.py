"""Parser and filter on a real BDTopo geopackage.

Run with `pixi run test-bdtopo`, with the path of a BDTopo geopackage
in the URBANSTREETS_BDTOPO environment variable. A whole region takes about
20 seconds.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shapely

from urbanstreets import BDTopoFilter, BDTopoParser, BDTopoRouteSchema
from urbanstreets.utils import from_geoparquet_safe

pytestmark = pytest.mark.bdtopo

SCHEMA = BDTopoRouteSchema()
S, T = SCHEMA.source, SCHEMA.target
TOLERANCE = 1  # metres


@pytest.fixture(scope="session")
def cache(tmp_path_factory) -> Path:
    gpkg = os.environ.get("URBANSTREETS_BDTOPO")
    if not gpkg:
        pytest.skip("URBANSTREETS_BDTOPO is not set")
    folder = tmp_path_factory.mktemp("bdtopo")
    BDTopoParser(gpkg, SCHEMA).to_parquet(folder)
    return folder


@pytest.fixture(scope="session")
def parsed(cache):
    return from_geoparquet_safe(cache / SCHEMA.parser_file, crs=None)


@pytest.fixture(scope="session")
def filtered(cache):
    return BDTopoFilter(cache, SCHEMA).data


def endpoints(geometry, index: int) -> np.ndarray:
    points = shapely.get_point(geometry.to_numpy(), index)
    return np.c_[shapely.get_x(points), shapely.get_y(points)]


@pytest.fixture(scope="session")
def node_coords(parsed) -> pd.DataFrame:
    """Node coordinates: first point of the arcs leaving it, last point of those
    reaching it."""
    nodes = pd.concat(
        [
            pd.DataFrame(endpoints(parsed.geometry, 0), columns=["x", "y"]).assign(
                node=parsed[S].to_numpy()
            ),
            pd.DataFrame(endpoints(parsed.geometry, -1), columns=["x", "y"]).assign(
                node=parsed[T].to_numpy()
            ),
        ]
    )
    return nodes.groupby("node")[["x", "y"]].first()


def test_geometries(filtered):
    assert len(filtered) > 0
    assert (filtered.geom_type == "LineString").all()
    assert not filtered.geometry.is_empty.any()
    assert filtered.geometry.is_valid.all()


def test_lines_join_their_nodes(filtered, node_coords):
    start = endpoints(filtered.geometry, 0) - node_coords.loc[filtered[S]].to_numpy()
    end = endpoints(filtered.geometry, -1) - node_coords.loc[filtered[T]].to_numpy()
    assert (np.hypot(*start.T) <= TOLERANCE).all()
    assert (np.hypot(*end.T) <= TOLERANCE).all()


def test_length_matches_geometry(filtered):
    diff = filtered.geometry.length.to_numpy() - filtered[SCHEMA.longueur].to_numpy()
    assert (np.abs(diff) <= TOLERANCE).all()


def test_unnamed_loops_are_accessible_and_attached(filtered):
    loop = filtered[S] == filtered[T]
    others = filtered.loc[~loop]
    unnamed = filtered.loc[loop & filtered[SCHEMA.nom_rue].isna()]
    assert unnamed[SCHEMA.acces_vl].fillna(True).all()
    attached = unnamed[S].isin(others[S]) | unnamed[S].isin(others[T])
    assert attached.all()


def test_linear_rules_are_sorted_ranges(filtered):
    """Rules of the lineaire column: ranges in [0, 1], sorted, without overlap"""
    lineaire = pa.array(filtered[SCHEMA.lineaire].array)
    assert lineaire.null_count < len(lineaire)
    for name in lineaire.type.names:
        rules = lineaire.field(name).drop_null()
        if len(rules) == 0:
            continue
        flat = rules.flatten().field(SCHEMA.rule_between)
        pairs = np.asarray(flat.flatten()).reshape(-1, 2)
        assert (pairs[:, 0] >= 0).all() and (pairs[:, 1] <= 1).all(), name
        assert (pairs[:, 0] <= pairs[:, 1]).all(), name
        # within an arc, a rule starts after the end of the previous one
        offsets = np.asarray(rules.offsets)
        first = np.zeros(len(pairs), dtype=bool)
        first[offsets[:-1][np.diff(offsets) > 0]] = True
        gap = pairs[1:, 0] - pairs[:-1, 1]
        assert (gap[~first[1:]] >= -1e-9).all(), name
