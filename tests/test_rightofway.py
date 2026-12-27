import geopandas as gpd
import pandas as pd
import pyarrow as pa
from shapely.geometry import box
from test_pipeline import SCHEMA
from test_streets import make_data

from urbanstreets.rightofway import side_widths
from urbanstreets.streets import Streets


def measured_streets(data) -> Streets:
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    obstacles = gpd.GeoDataFrame(
        geometry=[box(-1, 5, 101, 8), box(39, 3, 61, 4)], crs=2154
    )
    streets = Streets(data)
    streets.add_facades(obstacles)
    return streets


def test_right_of_way_from_carriageway_to_facades():
    streets = measured_streets(make_data())

    res = streets.right_of_way(overlap=True)

    first = res[res["arc"] == streets.data.index[0]].set_index("emprise").geometry.area
    # 3 m carriageway; facades at 5 m and 3 m on the left, open on the right
    assert round(first["mini"]) == 300
    assert round(first["maxi"]) == 100 * 5 - 25 * 2 + 100 * 1.5
    flat = streets.right_of_way(overlap=False)
    total = flat[flat["emprise"] == "maxi"].geometry.area.sum()
    union = res[res["emprise"] == "maxi"].union_all().area
    assert abs(total - union) < 1

    # a square only keeps what the streets do not cover
    square = gpd.GeoDataFrame(
        {"toponyme": ["Place A"]}, geometry=[box(0, -20, 20, 0)], crs=2154
    )
    res = streets.right_of_way(places=square, overlap=False)
    place = res[res["emprise"] == "place"]
    assert place["nom_voie"].tolist() == ["Place A"]
    assert round(place.geometry.area.sum()) == 20 * 20 - 20 * 1.5


def test_side_widths_of_a_dual_carriageway():
    data = make_data()
    dual = [{"decalage": 4.0}] + [None] * 5
    data["double_chaussee"] = pd.arrays.ArrowExtensionArray(
        pa.array(dual, type=pa.struct([("decalage", pa.float64())]))
    )
    data[SCHEMA.dir_vl] = pd.array(
        [True, True, False, None, None, None], dtype="bool[pyarrow]"
    )
    streets = measured_streets(data)

    parts = side_widths(streets)

    first = parts[parts["arc"] == 0]
    assert set(first["side"]) == {-1}
    assert first["mini"].max() == 5.5
