"""Split merged arcs into sub-arcs with simple values, from the lineaire column."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from urbanstreets.provenance import add_step
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import to_arrow


def _flat_rules(rules: pa.ListArray, between: str) -> tuple[np.ndarray, ...]:
    """Row, start and end of each rule of a list<struct> array, with its values"""
    row = pc.list_parent_indices(rules).to_numpy()
    flat = pc.list_flatten(rules)
    pairs = pc.list_flatten(flat.field(between)).to_numpy(zero_copy_only=False)
    pairs = pairs.reshape(-1, 2)
    return row, pairs[:, 0], pairs[:, 1], flat


def _find(row, debut, fin, sub_row, sub_mid) -> np.ndarray:
    """Index of the range (row, debut, fin) that contains the middle of each
    sub-arc, -1 if none. Ranges sorted by row and start, without overlap"""
    if len(row) == 0:
        return np.full(len(sub_row), -1)
    # rows are below 1e9 and positions in [0, 1]: a monotonic key
    key = row * 2.0 + debut
    idx = np.searchsorted(key, sub_row * 2.0 + sub_mid, side="right") - 1
    ok = idx >= 0
    safe = np.where(ok, idx, 0)
    ok &= (row[safe] == sub_row) & (fin[safe] > sub_mid)
    return np.where(ok, idx, -1)


def _take(values: pa.Array, idx: np.ndarray) -> pa.Array:
    return values.take(pa.array(idx, mask=idx < 0))


def _items_in_parts(
    lists: pa.ListArray, s_debut: np.ndarray, s_fin: np.ndarray, between: str
) -> pa.ListArray:
    """Items of lists of structs with positions (between), one list per sub-arc of
    an arc, read from the arc: keep the items inside each sub-arc, with positions
    along it, Na without item. Items start and end at the ends of the BDTopo arcs,
    as the break points, so an item is never across two sub-arcs"""
    r, d, f, flat = _flat_rules(lists, between)
    tol = 1e-9
    idx = np.flatnonzero((d >= s_debut[r] - tol) & (f <= s_fin[r] + tol))
    r, d, f = r[idx], d[idx], f[idx]
    width = s_fin[r] - s_debut[r]
    w = np.where(width > 0, width, 1.0)
    entre = np.column_stack(
        [
            np.clip((d - s_debut[r]) / w, 0, 1),
            np.where(width > 0, np.clip((f - s_debut[r]) / w, 0, 1), 1.0),
        ]
    )
    entre = pa.ListArray.from_arrays(
        pa.array(np.arange(0, 2 * len(idx) + 1, 2), type=pa.int32()),
        pa.array(entre.ravel()),
    )
    names = [flat.type.field(i).name for i in range(flat.type.num_fields)]
    names = [x for x in names if x != between]
    take = pa.array(idx, type=pa.int64())
    items = pa.StructArray.from_arrays(
        [flat.field(x).take(take) for x in names] + [entre],
        names=[*names, between],
    )
    counts = np.bincount(r, minlength=len(s_debut))
    offsets = pa.array(np.append(0, np.cumsum(counts)), type=pa.int32())
    return pa.ListArray.from_arrays(offsets, items, mask=pa.array(counts == 0))


def split_linear(
    df: gpd.GeoDataFrame,
    schema: BDTopoRouteSchema | None = None,
    arc: str = "arc",
    troncons: bool = False,
) -> gpd.GeoDataFrame:
    """Split the arcs whose values change along them into sub-arcs.

    Arcs are split at every start and end of the rules of the ``lineaire``
    column, and at the ends of every BD TOPO arc if ``troncons``. Each sub-arc
    gets the values of the rules that cover it (NA where a rule leaves a gap),
    the other values of its arc, its part of the geometry and its length; the
    restriction column gets the restrictions of the sub-arc. The address numbers
    of each side and the BD TOPO arcs (troncons) are kept on the sub-arc that
    contains them, with positions along the sub-arc. New nodes get ids after the
    largest node id. The polygon of a square (``emprise_place``) is on the first
    sub-arc. The ``lineaire`` column is NA on every sub-arc;
    ``vitesse_moyenne_vl`` and ``cleabs`` stay the values of the merged arc.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        Network written by BDTopoFilter, with merged arcs.
    schema : BDTopoRouteSchema, optional
        The schema of the data, the default schema if None.
    arc : str, default "arc"
        New column with the index label of the arc of each sub-arc.
    troncons : bool, default False
        Also split at the ends of the BD TOPO arcs, to get one sub-arc for each
        BD TOPO arc.

    Returns
    -------
    geopandas.GeoDataFrame
        Sub-arcs with a new RangeIndex, those of an arc in order along its
        geometry, with the attrs of df and ``split_linear`` added to the steps
        of the provenance. The result works with Streets.
    """
    sc = schema if schema is not None else BDTopoRouteSchema()
    between = sc.rule_between
    lineaire = to_arrow(df[sc.lineaire].array)
    split = ~lineaire.is_null().to_numpy(zero_copy_only=False)
    if troncons:
        lengths = pc.list_value_length(to_arrow(df[sc.troncons].array))
        split |= pc.fill_null(lengths, 0).to_numpy() > 1

    rows = np.flatnonzero(split)
    lin = lineaire.filter(pa.array(split))

    # break points of each arc: 0, 1 and the ends of every rule
    points_row = [np.arange(len(rows)), np.arange(len(rows))]
    points_pos = [np.zeros(len(rows)), np.ones(len(rows))]
    rules = {}
    for name in lin.type.names:
        field = lin.field(name)
        rules[name] = _flat_rules(field, between)
        r, d, f, _ = rules[name]
        points_row += [r, r]
        points_pos += [d, f]
    if troncons:
        t = to_arrow(df[sc.troncons].array).filter(pa.array(split))
        r, d, f, _ = _flat_rules(t, between)
        points_row += [r, r]
        points_pos += [d, f]
    p_row = np.concatenate(points_row)
    # break points closer than 1e-9 of the arc length are the same point
    p_pos = np.round(np.concatenate(points_pos), 9)
    order = np.lexsort((p_pos, p_row))
    p_row, p_pos = p_row[order], p_pos[order]
    keep = np.ones(len(p_row), dtype=bool)
    keep[1:] = (p_row[1:] != p_row[:-1]) | (p_pos[1:] != p_pos[:-1])
    p_row, p_pos = p_row[keep], p_pos[keep]

    # sub-arcs between consecutive break points of an arc
    same = p_row[1:] == p_row[:-1]
    s_row = p_row[:-1][same]
    s_debut = p_pos[:-1][same]
    s_fin = p_pos[1:][same]
    s_mid = (s_debut + s_fin) / 2

    parts = df.iloc[rows[s_row]].copy()
    first, last = np.ones((2, len(s_row)), dtype=bool)
    first[1:] = last[:-1] = s_row[1:] != s_row[:-1]

    # values of the rules covering each sub-arc, the arc value elsewhere
    for name, (r, d, f, flat) in rules.items():
        has_rules = ~lin.field(name).is_null().to_numpy(zero_copy_only=False)
        values = _take(flat.field(sc.rule_value), _find(r, d, f, s_row, s_mid))
        current = to_arrow(parts[name].array)
        mask = pa.array(has_rules[s_row])
        parts[name] = pd.arrays.ArrowExtensionArray(
            pc.if_else(mask, values.cast(current.type), current)
        )

    # address numbers and BDTopo arcs: on the sub-arc that contains them
    for name in sc.adresse:
        adresse = to_arrow(parts[name].array)
        lists = _items_in_parts(
            adresse.field(sc.adresse_numbers), s_debut, s_fin, between
        )
        ban = adresse.field("identifiant_voie_ban")
        parts[name] = pd.arrays.ArrowExtensionArray(
            pa.StructArray.from_arrays(
                [ban, lists],
                names=["identifiant_voie_ban", sc.adresse_numbers],
                mask=pc.and_(ban.is_null(), lists.is_null()),
            )
        )
    if sc.troncons in parts.columns:
        parts[sc.troncons] = pd.arrays.ArrowExtensionArray(
            _items_in_parts(to_arrow(parts[sc.troncons].array), s_debut, s_fin, between)
        )

    # the polygon of a square stays once
    if "emprise_place" in parts.columns:
        parts["emprise_place"] = parts["emprise_place"].where(first)

    # geometry and length of each sub-arc
    geometry = gh.line_substrings(parts.geometry, s_debut, s_fin)
    parts = parts.set_geometry(geometry.to_numpy(), crs=df.crs)
    parts[sc.longueur] = parts.geometry.length

    # nodes: the ends of the arc, new ids inside it
    inner = ~last
    start = max(df[sc.source].max(), df[sc.target].max()) + 1
    new_ids = np.full(len(s_row), -1, dtype="int64")
    new_ids[inner] = start + np.arange(inner.sum())
    source = parts[sc.source].to_numpy(dtype="int64").copy()
    target = parts[sc.target].to_numpy(dtype="int64").copy()
    target[inner] = new_ids[inner]
    after = np.flatnonzero(~first)
    source[after] = new_ids[after - 1]
    parts[sc.source] = pd.array(source, dtype=df[sc.source].dtype)
    parts[sc.target] = pd.array(target, dtype=df[sc.target].dtype)

    parts[sc.lineaire] = pd.arrays.ArrowExtensionArray(
        pa.nulls(len(parts), type=lineaire.type)
    )
    parts[arc] = df.index[rows[s_row]]

    whole = df.loc[~split].copy()
    whole[arc] = df.index[~split]
    res = pd.concat([whole, parts])
    order = np.lexsort((np.arange(len(res)), df.index.get_indexer(res[arc])))
    res = res.iloc[order].reset_index(drop=True)
    res = res[[c for c in res.columns if c != res.geometry.name] + [res.geometry.name]]
    res.attrs = add_step(df.attrs, "split_linear")
    return res
