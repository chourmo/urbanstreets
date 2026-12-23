"""Provenance of the networks: format version, versions, source, parameters.

The provenance is a dict stored in the "provenance" key of the GeoDataFrame attrs,
written in the parquet files with them.
"""

import dataclasses
import re
import sqlite3
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from urbanstreets.schema import BDTopoRouteSchema

# version of the output file format, changed with the columns or their values
FORMAT_VERSION = "0.4"

# packages whose version changes the network
PACKAGES = (
    "urbanstreets",
    "pandasgraph",
    "geometryhelpers",
    "stringhelpers",
    "listandstruct",
)

# BDTopo file names, as BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg
BDTOPO_NAME = re.compile(
    r"^BDT_(?P<produit>\d+-\d+)_(?P<format>[A-Z]+)_(?P<projection>[A-Z0-9]+)_"
    r"(?P<zone>[A-Z0-9]+)-ED(?P<edition>\d{4}-\d{2}-\d{2})"
)


def now() -> str:
    """The current UTC time, ISO 8601, to the second"""
    return datetime.now(UTC).isoformat(timespec="seconds")


def versions() -> dict[str, str | None]:
    """Installed versions of the packages that change the network"""
    res = {}
    for name in PACKAGES:
        try:
            res[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            res[name] = None
    return res


def source(path: str | Path, layer: str) -> dict[str, str | None]:
    """Source of a network: the name of the BDTopo geopackage (never its folder),
    the product version, format, projection, zone and edition date read from the
    name when it follows the IGN naming, and the last change of the layer in the
    geopackage (gpkg_contents), None if unknown"""
    path = Path(path)
    res: dict[str, str | None] = {"fichier": path.name}
    match = BDTOPO_NAME.match(path.stem)
    if match:
        res.update(match.groupdict())
    res["derniere_modification"] = _last_change(path, layer)
    return res


def _last_change(path: Path, layer: str) -> str | None:
    """last_change of a layer in the gpkg_contents table, None if not found"""
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT last_change FROM gpkg_contents WHERE table_name = ?", (layer,)
            ).fetchone()
        finally:
            con.close()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def schema_changes(schema: BDTopoRouteSchema) -> dict:
    """The fields of a schema that differ from the default schema"""
    default = BDTopoRouteSchema()
    return {
        f.name: getattr(schema, f.name)
        for f in dataclasses.fields(schema)
        if getattr(schema, f.name) != getattr(default, f.name)
    }


def add_step(attrs: dict, step: str) -> dict:
    """A copy of attrs with a step added to the steps of its provenance"""
    res = dict(attrs)
    if "provenance" in res:
        prov = dict(res["provenance"])
        prov["etapes"] = [*prov.get("etapes", []), step]
        res["provenance"] = prov
    return res
