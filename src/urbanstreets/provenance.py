"""Provenance of the networks, as a block of provenancehelpers.

While the data is in memory, the block is in the "provenance" key of the
GeoDataFrame attrs; ``utils.to_geoparquet_safe`` writes it in the "provenance"
key of the Parquet metadata, and ``utils.from_geoparquet_safe`` reads it back.
"""

import dataclasses
import re
import sqlite3
import warnings
from datetime import datetime
from pathlib import Path

import provenancehelpers as ph

from urbanstreets.schema import BDTopoRouteSchema

# version of the output file format, changed with the columns, their values or
# their metadata
FORMAT_VERSION = "0.10"

PRODUCER = "urbanstreets"

# other packages whose version changes the network
SOFTWARE = ("pandasgraph", "geometryhelpers", "stringhelpers", "listandstruct")

# BDTopo file names, as BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg
BDTOPO_NAME = re.compile(
    r"^BDT_(?P<produit>\d+-\d+)_(?P<format>[A-Z]+)_(?P<projection>[A-Z0-9]+)_"
    r"(?P<zone>[A-Z0-9]+)-ED(?P<edition>\d{4}-\d{2}-\d{2})"
)


def parse_bdtopo_name(name: str | Path) -> dict[str, str] | None:
    """Parts of a BD TOPO file name that follows the IGN naming.

    Use it on the ``file`` of the source of a provenance.

    Parameters
    ----------
    name : str or pathlib.Path
        A file name or path.

    Returns
    -------
    dict or None
        The ``produit``, ``format``, ``projection``, ``zone`` and ``edition``,
        None for another name.

    Examples
    --------
    >>> parse_bdtopo_name("BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg")["zone"]
    'R93'
    """
    match = BDTOPO_NAME.match(Path(name).stem)
    return match.groupdict() if match else None


def source(path: str | Path, layer: str) -> dict:
    """Source of a network: the name of the BDTopo geopackage (never its folder),
    its edition date when the name follows the IGN naming, and the last change of
    the layer in the geopackage (gpkg_contents) when known"""
    path = Path(path)
    parts = parse_bdtopo_name(path)
    return ph.source(
        path,
        edition=parts["edition"] if parts else None,
        modified=_last_change(path, layer),
    )


def _last_change(path: Path, layer: str) -> str | None:
    """last_change of a layer in the gpkg_contents table, None if not found or
    not an ISO 8601 time"""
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
    if not row or not isinstance(row[0], str):
        return None
    try:
        datetime.fromisoformat(row[0].replace("Z", "+00:00"))
    except ValueError:
        return None
    return row[0]


def schema_changes(schema: BDTopoRouteSchema) -> dict:
    """The fields of a schema that differ from the default schema"""
    default = BDTopoRouteSchema()
    return {
        f.name: getattr(schema, f.name)
        for f in dataclasses.fields(schema)
        if getattr(schema, f.name) != getattr(default, f.name)
    }


def parser_provenance(
    path: str | Path, schema: BDTopoRouteSchema, parameters: dict
) -> dict:
    """The provenance of the cache of BDTopoParser: the geopackage, and a step
    "parser" with the parameters and the schema changes"""
    return ph.make_provenance(
        PRODUCER,
        format_version=FORMAT_VERSION,
        software=SOFTWARE,
        sources=[source(path, schema.route_layer)],
        steps=[ph.step("parser", {**parameters, "schema": schema_changes(schema)})],
    )


def filter_provenance(
    parsed: dict | None, schema: BDTopoRouteSchema, parameters: dict
) -> dict:
    """The provenance of a network: the sources and steps of the parser cache,
    then a step "filter" with the parameters and the schema changes.

    A cache without a valid block (written before urbanstreets 0.5) gives a
    warning and a provenance without source."""
    if not isinstance(parsed, dict) or ph.validate(parsed):
        warnings.warn(
            "The parser cache has no valid provenance (written before urbanstreets "
            "0.5): the network will not name its source. Parse the BD TOPO again "
            "to get it.",
            stacklevel=3,
        )
        parsed = {"sources": [], "steps": []}
    return ph.make_provenance(
        PRODUCER,
        format_version=FORMAT_VERSION,
        software=SOFTWARE,
        sources=parsed["sources"],
        steps=[
            *parsed["steps"],
            ph.step("filter", {**parameters, "schema": schema_changes(schema)}),
        ],
    )


def add_step(attrs: dict, name: str, parameters: dict | None = None) -> dict:
    """A copy of attrs with a step added to its provenance, if it has a valid one"""
    res = dict(attrs)
    prov = res.get("provenance")
    if isinstance(prov, dict) and not ph.validate(prov):
        res["provenance"] = ph.add_step(prov, name, parameters)
    return res
