"""Options in one object, from a TOML file or from a network"""

import json
import logging
import tomllib

import provenancehelpers as ph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.geometry import box
from test_ground import PAVED, Cover, measured

from urbanstreets import (
    BDTopoOptions,
    BDTopoRouteSchema,
    JunctionOptions,
    RightOfWayOptions,
    Streets,
)
from urbanstreets.bikepaths import BikePathOptions
from urbanstreets.roundabouts import RoundaboutOptions


def network_provenance(**parameters):
    steps = [ph.step("parser", {"rural": True, "schema": {}})]
    steps.append(ph.step("filter", {"length": 500, "schema": {}} | parameters))
    return ph.make_provenance("urbanstreets", format_version="0.9", steps=steps)


def test_some_options_change():
    options = BDTopoOptions(
        length=False, bus_ways=False, roundabouts={"max_length": 50}, bike_paths=True
    )
    assert options.length is None and options.bus_ways is False
    assert options.roundabouts == RoundaboutOptions(max_length=50)
    assert options.bike_paths == BikePathOptions()
    assert options != BDTopoOptions() and BDTopoOptions() == BDTopoOptions()


@pytest.mark.parametrize(
    "kind, values",
    [
        (BDTopoOptions, {"lenght": 3}),
        (BDTopoOptions, {"roundabouts": {"max": 3}}),
        (BDTopoOptions, {"schema": {"walk": 3}}),
        (RightOfWayOptions, {"bike_widths": {"Velorue": 3}}),
        (RightOfWayOptions, {"junctions": {"max": 3}}),
        (RightOfWayOptions, {"ground": {"images": 3}}),
    ],
)
def test_an_unknown_option_is_refused(kind, values, tmp_path):
    path = tmp_path / "options.toml"
    lines = []
    for name, value in values.items():
        if isinstance(value, dict):
            lines += [f"[{name}]", *(f"{x} = {y}" for x, y in value.items())]
        else:
            lines.append(f"{name} = {value}")
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="unknown options"):
        kind.from_toml(path)


def test_a_toml_file(tmp_path):
    path = tmp_path / "options.toml"
    path.write_text(
        "length = 500\ncomponents = false\ntramways = false\n"
        '[roundabouts]\nmax_length = 50\n[schema]\nroute_layer = "route"\n'
        'gare = ["a", "b"]\n'
    )
    options = BDTopoOptions.from_toml(path)
    assert options == BDTopoOptions(
        length=500,
        components=None,
        tramways=False,
        roundabouts={"max_length": 50},
        schema=BDTopoRouteSchema(route_layer="route", gare=("a", "b")),
    )
    # written with all the values, then read again
    options.to_toml(path)
    values = tomllib.loads(path.read_text())
    assert values["roundabouts"]["max_arcs"] == 20 and values["components"] is False
    assert BDTopoOptions.from_toml(path) == options


def test_every_field_of_the_schema_is_kept_in_a_file(tmp_path):
    default = BDTopoRouteSchema()
    values = json.loads(json.dumps(vars(default)))
    assert BDTopoOptions(schema=values).schema == default


def test_right_of_way_options(tmp_path):
    options = RightOfWayOptions(
        bike_widths={"Voie verte": 4}, junctions={"rest": 6}, ground={"classes": [3, 5]}
    )
    assert options.bike_widths["Voie verte"] == 4 and options.bike_widths["Piste"] == 2
    assert options.junctions == JunctionOptions(rest=6)
    path = tmp_path / "options.toml"
    for some in (options, RightOfWayOptions()):
        some.to_toml(path)
        assert RightOfWayOptions.from_toml(path) == some
    ground = options.make_ground(Cover(5, 7))
    assert ground.classes == (3, 5) and ground.reach == 25
    with pytest.raises(ValueError, match="classes"):
        RightOfWayOptions().make_ground(Cover(5, 7))


def test_the_options_of_a_network_from_its_file(tmp_path):
    walls = [box(-5, 1010, 105, 1015)]
    streets, obstacles = measured([((0, 1000), (100, 1000))], walls)
    streets.data.attrs["provenance"] = network_provenance()
    streets = Streets(streets.data)
    options = RightOfWayOptions(
        gap=8, tram_width=3.2, ground={"classes": [PAVED], "reach": 20}
    )
    streets.add_right_of_way(obstacles, options=options)
    path = tmp_path / "streets.parquet"
    streets.to_parquet(path)
    assert RightOfWayOptions.from_file(path) == RightOfWayOptions(gap=8, tram_width=3.2)

    streets.refine_right_of_way(options.make_ground(Cover(5, 7)), options=options)
    streets.to_parquet(path)
    assert RightOfWayOptions.from_file(path) == options
    with pytest.raises(ValueError, match="already"):
        streets.right_of_way(options=options, lane_width=2.5)


def test_a_network_of_a_former_version(tmp_path, caplog):
    path = tmp_path / "streets.parquet"
    given = {"bike_paths": True, "roundabouts": {"max_length": 50}, "tramways": False}
    table = pa.table({"cleabs": [1]})
    pq.write_table(ph.attach(table, network_provenance(**given)), path)

    with caplog.at_level(logging.WARNING, "urbanstreets"):
        options = BDTopoOptions.from_file(path)

    assert options == BDTopoOptions(rural=True, length=500, **given)
    # the defaults of this version may not be those of the file
    [record] = caplog.records
    assert "bike_paths, bus_ways, roundabouts, dual_carriageways:" in record.message
    with pytest.raises(ValueError, match="right-of-way"):
        RightOfWayOptions.from_file(path)
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="does not tell"):
        BDTopoOptions.from_file(path)
