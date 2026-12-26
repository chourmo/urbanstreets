"""Tables to inspect the merging steps of the filter.

With ``BDTopoFilter(..., inspect=True)``, each merging step adds a table to
``BDTopoFilter.inspection``, keyed by the name of the step. A table has one row
per candidate of the step and one row per arc it dropped or added:

- ``etape``: name of the step (``bike_paths``, ``bus_ways``, ``roundabouts``,
  ``dual_carriageways``, ``roundabouts_2``);
- ``passe``: pass of the step (``dual``, ``eyes``, ``rings`` for the dual
  carriageways, the skip level for the bike paths and bus ways, missing otherwise);
- ``statut``: ``fusionne`` or ``refuse`` for a candidate, ``supprime`` or
  ``ajoute`` for an arc;
- ``raison``: the reason of a refusal, as in the counts of the log (for
  example ``too_far``, ``length``, ``ratio``), missing otherwise;
- ``longueur``: length of the candidate in metres (the longest of its two lines
  for a pair), or of the arc;
- ``cleabs``: the cleabs of the arcs of the candidate, joined by commas, or of
  the arc;
- ``geometry``: the lines of the candidate (a MultiLineString for a pair), or
  the arc.

The dropped and added arcs come from the arcs before and after the step,
compared by geometry: an arc only cut or moved appears as dropped and added.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

COLUMNS = ["etape", "passe", "statut", "raison", "longueur", "cleabs"]
"""Columns of an inspection table, before the geometry."""

MERGED = "fusionne"
REFUSED = "refuse"
DROPPED = "supprime"
ADDED = "ajoute"


def candidates(
    geometry,
    refused,
    cleabs,
    length=None,
    passe=None,
    crs=None,
) -> gpd.GeoDataFrame:
    """Table of the candidates of a step, without its name.

    Parameters
    ----------
    geometry : array-like of shapely geometries
        Lines of each candidate.
    refused : array-like
        Reason of the refusal of each candidate, missing (None or NA) when it
        was merged.
    cleabs : array-like
        Cleabs of the arcs of each candidate, a list or a scalar per candidate.
    length : array-like, optional
        Length of each candidate, the length of its geometry if None.
    passe : str or array-like, optional
        Pass of the step.
    crs : optional
        CRS of the geometries.
    """
    geometry = np.asarray(geometry, dtype=object)
    reason = pd.Series(np.asarray(refused, dtype=object)).astype("string")
    if length is None:
        length = shapely.length(geometry)
    data = pd.DataFrame(
        {
            "etape": pd.Series(pd.NA, index=reason.index, dtype="string"),
            "passe": pd.Series(passe, index=reason.index, dtype="string"),
            "statut": np.where(reason.isna(), MERGED, REFUSED),
            "raison": reason,
            "longueur": np.asarray(length, dtype="float64"),
            "cleabs": [_join(c) for c in cleabs],
        }
    )
    data["statut"] = data["statut"].astype("string")
    return gpd.GeoDataFrame(data, geometry=geometry, crs=crs)


def changes(before: gpd.GeoDataFrame, after: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Arcs dropped and added by a step, without its name.

    Parameters
    ----------
    before, after : geopandas.GeoDataFrame
        Arcs before and after the step, with a ``cleabs`` column: the arcs of
        before whose geometry is not in after are dropped, those of after not
        in before are added.
    """
    hb = _hashes(before.geometry)
    ha = _hashes(after.geometry)
    gone = before.loc[~np.isin(hb, ha)]
    new = after.loc[~np.isin(ha, hb)]
    parts = []
    for arcs, status in ((gone, DROPPED), (new, ADDED)):
        n = len(arcs)
        parts.append(
            gpd.GeoDataFrame(
                {
                    "etape": pd.Series(pd.NA, index=range(n), dtype="string"),
                    "passe": pd.Series(pd.NA, index=range(n), dtype="string"),
                    "statut": pd.Series(status, index=range(n), dtype="string"),
                    "raison": pd.Series(pd.NA, index=range(n), dtype="string"),
                    "longueur": shapely.length(np.asarray(arcs.geometry.array)),
                    "cleabs": [_join(c) for c in arcs["cleabs"].tolist()],
                },
                geometry=np.asarray(arcs.geometry.array),
                crs=after.crs,
            )
        )
    return pd.concat(parts, ignore_index=True)


def table(step: str, parts: list) -> gpd.GeoDataFrame:
    """The inspection table of a step.

    Parameters
    ----------
    step : str
        Name of the step.
    parts : list of geopandas.GeoDataFrame
        Tables of candidates and of changes, None or empty ones ignored.
    """
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        res = gpd.GeoDataFrame(
            {
                c: pd.Series(dtype="float64" if c == "longueur" else "string")
                for c in COLUMNS
            },
            geometry=gpd.GeoSeries([]),
        )
    else:
        res = pd.concat(parts, ignore_index=True)
    res["etape"] = pd.Series(step, index=res.index, dtype="string")
    return res[[*COLUMNS, res.geometry.name]]


def summary(inspection: dict) -> pd.DataFrame:
    """Counts of the rows of inspection tables.

    Parameters
    ----------
    inspection : dict of geopandas.GeoDataFrame
        Tables by step, as ``BDTopoFilter.inspection``.

    Returns
    -------
    pandas.DataFrame
        One row per step, pass, status and reason, with ``nombre``.
    """
    tables = [t for t in inspection.values() if len(t)]
    if not tables:
        return pd.DataFrame(columns=["etape", "passe", "statut", "raison", "nombre"])
    data = pd.concat([pd.DataFrame(t[COLUMNS[:4]]) for t in tables])
    return (
        data.fillna({"passe": "", "raison": ""})
        .groupby(["etape", "passe", "statut", "raison"], sort=False)
        .size()
        .rename("nombre")
        .reset_index()
    )


def _join(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return ",".join(str(v) for v in value if v is not None and not pd.isna(v))
    if pd.isna(value):
        return None
    return str(value)


def _hashes(geometry: gpd.GeoSeries) -> np.ndarray:
    wkb = shapely.to_wkb(np.asarray(geometry.array), output_dimension=3)
    return pd.util.hash_array(np.asarray(wkb, dtype=object))
