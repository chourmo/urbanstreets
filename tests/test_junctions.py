import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from urbanstreets.junctions import JunctionOptions, corner_distances, plan

# a street along y meeting a street along x at (0, 0), its facades 3 m away on both
# sides; the one on the east is set back by 10 m from the axis of the other street
WEST, EAST = box(-8, 3.8, -3, 40), box(3, 9.8, 8, 40)


def walls(*shapes) -> gpd.GeoSeries:
    return gpd.GeoSeries(list(shapes), crs=2154)


@pytest.mark.parametrize("end", [0, 1])
def test_a_street_goes_back_to_its_farthest_corner(end):
    ends = [(0, 0), (0, 40)]
    lines = np.array([LineString(ends[::-1] if end else ends)])
    wanted = np.array([[end == 0], [end == 1]])

    res = corner_distances(
        lines, np.array([[3.0, 3.0]]), walls(WEST, EAST), wanted, JunctionOptions()
    )

    assert res[end, 0] == 10
    assert np.isnan(res[1 - end, 0])


def test_a_corner_needs_a_facade():
    lines = np.array([LineString([(0, 0), (0, 40)])])
    wanted = np.array([[True], [False]])
    options = JunctionOptions()

    # one side only: its corner; usual distance unknown or nothing to touch: none
    one = corner_distances(
        lines, np.array([[3.0, np.nan]]), walls(WEST), wanted, options
    )
    none = corner_distances(
        lines, np.array([[np.nan, np.nan]]), walls(WEST), wanted, options
    )

    assert one[0, 0] == 4
    assert np.isnan(none).all()


def crossroads(ring: bool) -> pd.DataFrame:
    """Cuts of a T junction, the two ways along x being a roundabout or not"""
    lines = np.array(
        [
            LineString([(-50, 0), (0, 0)]),
            LineString([(0, 0), (50, 0)]),
            LineString([(0, 0), (0, 40)]),
        ]
    )
    table = pd.DataFrame({"source": [1, 2, 2], "target": [2, 3, 4]})
    table[1] = table[-1] = 3.0
    table["half"] = 2.0
    table["left"], table["right"] = [4.0, 4.0, 3.0], [4.0, 4.0, 3.0]
    table["wall"] = table["built"] = table[["left", "right"]].min(axis=1)
    # no building on the north east corner
    shapes = walls(WEST, EAST, box(-50, 4, -3, 8), box(-50, -8, 50, -4))
    flags = np.array([ring, ring, False])
    return plan(lines, table, flags, JunctionOptions(), obstacles=shapes)[0]


def test_the_cut_of_a_street_is_at_its_corner_but_not_at_a_roundabout():
    assert crossroads(ring=False).loc[2, "cut_0"] == 10
    # half the crossing carriageway and the margin, further than its facades
    assert crossroads(ring=True).loc[2, "cut_0"] == 5
