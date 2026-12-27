"""Tables to inspect the merging steps of the filter.

With ``BDTopoFilter(..., inspect=True)``, each merging step adds two tables to
``BDTopoFilter.inspection``, keyed by the name of the step (``bike_paths``,
``bus_ways``, ``roundabouts``, ``dual_carriageways``, ``roundabouts_2``) and by
this name followed by ``_nouveau``.

The table of a step has one row per cleabs that the step looked at, dropped or
added, with its geometry before the step:

- ``etape``: name of the step;
- ``passe``: pass of the candidate that gives the status (``dual``, ``eyes``,
  ``rings`` for the dual carriageways, the skip level for the bike paths and bus
  ways), missing otherwise;
- ``statut``: the first that applies of ``fusionne`` (in a merged candidate),
  ``refuse`` (in refused candidates only), ``modifie`` (dropped and added again:
  cut or moved), ``supprime`` and ``ajoute``;
- ``raison``: the reason of the refusal, as in the counts of the log (for
  example ``too_far``, ``length``, ``ratio``), when the status is ``refuse``;
- ``refus``: all the reasons of the refused candidates of the cleabs, joined by
  commas, even for a merged one;
- ``groupe``: number of the candidate that gives the status: the arcs of a pair
  or of a path share it;
- ``longueur``: length of the geometry in metres;
- ``cleabs``: the cleabs;
- ``geometry``: the lines of the arcs of the cleabs.

The table ``_nouveau`` has one row per cleabs with arcs added by the step, with
``etape``, ``statut`` (``modifie`` or ``ajoute``), ``longueur``, ``cleabs`` and
the new geometry.

The dropped and added arcs come from the arcs before and after the step,
compared by geometry.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

COLUMNS = [
    "etape",
    "passe",
    "statut",
    "raison",
    "refus",
    "groupe",
    "longueur",
    "cleabs",
]
"""Columns of the table of a step, before the geometry."""

NEW = "_nouveau"
"""Suffix of the table of the new geometries of a step."""

MERGED = "fusionne"
REFUSED = "refuse"
DROPPED = "supprime"
ADDED = "ajoute"
MODIFIED = "modifie"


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


def table(
    step: str, found: gpd.GeoDataFrame | None, before: gpd.GeoDataFrame, after
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The tables of a step: one row per cleabs, and the new geometries.

    Parameters
    ----------
    step : str
        Name of the step.
    found : geopandas.GeoDataFrame or None
        Table of the candidates of the step, see candidates.
    before, after : geopandas.GeoDataFrame
        Arcs before and after the step, with a ``cleabs`` column.

    Returns
    -------
    geopandas.GeoDataFrame
        One row per cleabs, with the columns COLUMNS and its lines before the
        step (after it for the cleabs that the step adds).
    geopandas.GeoDataFrame
        One row per cleabs with arcs added by the step, with the new lines.
    """
    diff = changes(before, after)
    gone = diff.loc[diff["statut"] == DROPPED]
    new = diff.loc[diff["statut"] == ADDED]
    gone_ids = pd.Index(gone["cleabs"].dropna().unique())
    new_ids = pd.Index(new["cleabs"].dropna().unique())

    best = pd.DataFrame(columns=["passe", "statut", "raison", "groupe"])
    refused = pd.Series(dtype="string")
    if found is not None and len(found):
        items = pd.DataFrame(found[["passe", "statut", "raison", "cleabs"]])
        items = items.assign(groupe=np.arange(len(items)))
        items["cleabs"] = items["cleabs"].str.split(",")
        # a candidate without arcs has no cleabs
        items = items.explode("cleabs").dropna(subset=["cleabs"])
        items = items.loc[items["cleabs"] != ""]
        # merged candidates first, then the first candidate
        items = items.assign(rank=(items["statut"] != MERGED).astype(int))
        items = items.sort_values(["rank", "groupe"], kind="stable")
        best = items.drop_duplicates("cleabs").set_index("cleabs")
        refused = (
            items.loc[items["statut"] == REFUSED]
            .drop_duplicates(["cleabs", "raison"])
            .groupby("cleabs")["raison"]
            .agg(",".join)
        )

    ids = pd.Index(best.index).union(gone_ids).union(new_ids)
    best = best.reindex(ids)
    status = best["statut"].astype("string")
    in_gone, in_new = ids.isin(gone_ids), ids.isin(new_ids)
    found_status = np.select(
        [in_gone & in_new, in_gone, in_new], [MODIFIED, DROPPED, ADDED], default=""
    )
    status = status.mask(status.isna(), pd.Series(found_status, index=ids))

    # lines of the cleabs before the step, after it for the new cleabs
    old = _lines(before, ids)
    lines = old.reindex(ids)
    missing = lines.isna()
    if missing.any():
        lines.loc[missing] = _lines(after, ids[missing.to_numpy()]).reindex(
            ids[missing.to_numpy()]
        )
    geometry = lines.to_numpy(dtype=object)

    res = gpd.GeoDataFrame(
        {
            "etape": pd.Series(step, index=range(len(ids)), dtype="string"),
            "passe": pd.array(best["passe"].to_numpy(), dtype="string"),
            "statut": pd.array(status.to_numpy(), dtype="string"),
            "raison": pd.array(
                best["raison"].where(status.to_numpy() == REFUSED).to_numpy(),
                dtype="string",
            ),
            "refus": pd.array(refused.reindex(ids).to_numpy(), dtype="string"),
            "groupe": pd.array(best["groupe"].to_numpy(), dtype="Int64"),
            "longueur": shapely.length(geometry),
            "cleabs": pd.array(ids.to_numpy(), dtype="string"),
        },
        geometry=geometry,
        crs=after.crs,
    )

    added = _lines(after.loc[_new_mask(before, after)], new_ids)
    geometry = added.to_numpy(dtype=object)
    new_table = gpd.GeoDataFrame(
        {
            "etape": pd.Series(step, index=range(len(added)), dtype="string"),
            "statut": pd.array(
                np.where(added.index.isin(gone_ids), MODIFIED, ADDED), dtype="string"
            ),
            "longueur": shapely.length(geometry),
            "cleabs": pd.array(added.index.to_numpy(), dtype="string"),
        },
        geometry=geometry,
        crs=after.crs,
    )
    return res, new_table


def _new_mask(before: gpd.GeoDataFrame, after: gpd.GeoDataFrame) -> np.ndarray:
    """The arcs of after whose geometry is not in before"""
    return ~np.isin(_hashes(after.geometry), _hashes(before.geometry))


def _lines(arcs: gpd.GeoDataFrame, ids: pd.Index) -> pd.Series:
    """One MultiLineString per cleabs of ids found in the arcs"""
    key = arcs["cleabs"].map(_join, na_action="ignore")
    keep = key.isin(ids).to_numpy(dtype=bool)
    codes, uniques = pd.factorize(key[keep])
    order = np.argsort(codes, kind="stable")
    geoms = np.asarray(arcs.geometry.array)[keep][order]
    parts, owner = shapely.get_parts(geoms, return_index=True)
    multi = (
        shapely.multilinestrings(parts, indices=codes[order][owner])
        if len(parts)
        else np.empty(0, dtype=object)
    )
    return pd.Series(multi, index=pd.Index(uniques, dtype=object), dtype=object)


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
    tables = [t for name, t in inspection.items() if not name.endswith(NEW) and len(t)]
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
