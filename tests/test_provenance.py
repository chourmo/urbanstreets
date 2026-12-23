"""Tests of the provenance of the networks."""

import dataclasses

from urbanstreets import BDTopoRouteSchema
from urbanstreets.provenance import add_step, schema_changes, source, versions


def test_source_reads_ign_names(tmp_path):
    path = tmp_path / "BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg"
    res = source(path, "troncon_de_route")
    assert res == {
        "fichier": "BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg",
        "produit": "3-5",
        "format": "GPKG",
        "projection": "LAMB93",
        "zone": "R93",
        "edition": "2026-03-15",
        # not a geopackage
        "derniere_modification": None,
    }
    # other names: the name only, never the folder
    res = source(tmp_path / "routes.gpkg", "troncon_de_route")
    assert res == {"fichier": "routes.gpkg", "derniere_modification": None}


def test_schema_changes():
    assert schema_changes(BDTopoRouteSchema()) == {}
    schema = dataclasses.replace(BDTopoRouteSchema(), walk_max_speed=70)
    assert schema_changes(schema) == {"walk_max_speed": 70}


def test_versions_and_steps():
    assert versions()["urbanstreets"] is not None
    attrs = {"source": "source", "provenance": {"format": "0.4"}}
    res = add_step(add_step(attrs, "a"), "b")
    assert res["provenance"]["etapes"] == ["a", "b"]
    # attrs unchanged, and attrs without provenance
    assert attrs == {"source": "source", "provenance": {"format": "0.4"}}
    assert add_step({"source": "source"}, "a") == {"source": "source"}
