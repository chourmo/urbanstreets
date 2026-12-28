"""Unknown altitudes of the BD TOPO"""

import logging
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import shapely

from urbanstreets import BDTopoParser


def test_unknown_altitudes():
    lines = [
        shapely.LineString([(0, 0, 10), (10, 0, -1000), (20, 0, 12)]),
        shapely.LineString([(0, 5, -100), (10, 5, 0)]),
    ]
    parser = SimpleNamespace(
        data=gpd.GeoDataFrame({"cleabs": [1, 2]}, geometry=lines, crs=2154),
        logger=logging.getLogger(__name__),
    )

    BDTopoParser.unknown_altitudes(parser)

    z = shapely.get_coordinates(parser.data.geometry, include_z=True)[:, 2]
    np.testing.assert_array_equal(z, [10, np.nan, 12, -100, 0])
    assert parser.data.geometry.length.tolist() == [20, 10]
