"""Tests of the provenance of the networks."""

import dataclasses
import sqlite3

import provenancehelpers as ph
import pytest

from urbanstreets import BDTopoRouteSchema
from urbanstreets.provenance import (
    FORMAT_VERSION,
    add_step,
    filter_provenance,
    parse_bdtopo_name,
    parser_provenance,
    schema_changes,
    source,
)


def test_source_reads_ign_names(tmp_path):
    path = tmp_path / "BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg"
    res = source(path, "troncon_de_route")
    # not a geopackage: no last change
    assert res == {
        "file": "BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg",
        "edition": "2026-03-15",
    }
    # other names: the name only, never the folder
    assert source(tmp_path / "routes.gpkg", "troncon_de_route") == {
        "file": "routes.gpkg"
    }


@pytest.mark.parametrize(
    "last_change, modified",
    [
        ("2026-03-10T08:15:00.000Z", "2026-03-10T08:15:00.000Z"),
        ("not a date", None),
        (None, None),
    ],
)
def test_source_last_change(tmp_path, last_change, modified):
    path = tmp_path / "BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_contents (table_name TEXT, last_change TEXT)")
    con.execute(
        "INSERT INTO gpkg_contents VALUES (?, ?)", ("troncon_de_route", last_change)
    )
    con.commit()
    con.close()
    res = source(path, "troncon_de_route")
    assert res.get("modified") == modified
    # another layer: no last change
    assert "modified" not in source(path, "commune")


def test_schema_changes():
    assert schema_changes(BDTopoRouteSchema()) == {}
    schema = dataclasses.replace(BDTopoRouteSchema(), walk_max_speed=70)
    assert schema_changes(schema) == {"walk_max_speed": 70}


def test_parser_and_filter_provenance(tmp_path):
    schema = BDTopoRouteSchema()
    parsed = parser_provenance(tmp_path / "bdtopo.gpkg", schema, {"rural": False})
    assert ph.validate(parsed) == []
    assert parsed["producer"]["format_version"] == FORMAT_VERSION
    assert parsed["software"]["urbanstreets"] is not None
    assert [s["name"] for s in parsed["steps"]] == ["parser"]
    assert parsed["steps"][0]["parameters"] == {"rural": False, "schema": {}}

    prov = filter_provenance(parsed, schema, {"length": 1000})
    assert ph.validate(prov) == []
    assert prov["sources"] == parsed["sources"]
    assert [s["name"] for s in prov["steps"]] == ["parser", "filter"]
    assert prov["steps"][1]["parameters"] == {"length": 1000, "schema": {}}


def test_filter_of_an_old_cache():
    with pytest.warns(UserWarning, match="before urbanstreets 0.5"):
        prov = filter_provenance({"format": "0.4"}, BDTopoRouteSchema(), {})
    assert ph.validate(prov) == []
    assert prov["sources"] == []
    assert [s["name"] for s in prov["steps"]] == ["filter"]


def test_add_step(tmp_path):
    prov = parser_provenance(tmp_path / "a.gpkg", BDTopoRouteSchema(), {})
    attrs = {"source": "source", "provenance": prov}
    res = add_step(add_step(attrs, "a"), "b", {"x": 1})
    assert [s["name"] for s in res["provenance"]["steps"]] == ["parser", "a", "b"]
    assert res["provenance"]["steps"][-1]["parameters"] == {"x": 1}
    # attrs unchanged; attrs without a valid provenance are only copied
    assert attrs["provenance"] is prov and len(prov["steps"]) == 1
    assert add_step({"source": "source"}, "a") == {"source": "source"}
    old = {"provenance": {"format": "0.4"}}
    assert add_step(old, "a") == old


def test_parse_bdtopo_name():
    assert parse_bdtopo_name("BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg") == {
        "produit": "3-5",
        "format": "GPKG",
        "projection": "LAMB93",
        "zone": "R93",
        "edition": "2026-03-15",
    }
    assert parse_bdtopo_name("routes.gpkg") is None
