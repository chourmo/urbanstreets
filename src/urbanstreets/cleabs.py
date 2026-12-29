"""One cleabs for each arc of the network, unique, once the BD TOPO arcs are cut
and merged."""

import numpy as np
import pandas as pd
import pyarrow as pa

from urbanstreets.utils import to_arrow


def unique_cleabs(
    cleabs: pd.Series, troncons: pd.Series, length: pd.Series
) -> pd.Series:
    """Unique cleabs of the arcs, from the BD TOPO arcs they are made of.

    The parser gives unique cleabs, but the merging steps cut some BD TOPO arcs:
    several arcs then hold a part of the same one. An arc gets, in this order:

    1. the smallest cleabs of the BD TOPO arcs that no other arc holds a part of;
    2. made of parts only, the smallest cleabs of which it has the longest part
       among such arcs, the first arc on equal lengths;
    3. without any, a negative number, -1, -2… in the order of the arcs.

    Parameters
    ----------
    cleabs : pandas.Series
        The smallest cleabs of the BD TOPO arcs of each arc.
    troncons : pandas.Series
        List of {cleabs, entre: [debut, fin]} of each arc, never NA.
    length : pandas.Series
        Length of each arc.

    Returns
    -------
    pandas.Series
        With the index and the dtype of cleabs.
    """
    lists = to_arrow(troncons.array)
    if isinstance(lists, pa.ChunkedArray):
        lists = lists.combine_chunks()
    rows = lists.flatten()
    between = np.asarray(rows.field("entre").flatten()).reshape(-1, 2)
    arc = np.repeat(np.arange(len(lists)), np.diff(np.asarray(lists.offsets)))
    parts = pd.DataFrame({"arc": arc, "cleabs": np.asarray(rows.field("cleabs"))})
    # the same BD TOPO arc in two arcs, not twice in the same one
    held = parts.drop_duplicates()
    shared = held["cleabs"][held["cleabs"].duplicated(keep=False)].unique()
    cut = parts["cleabs"].isin(shared)
    if not cut.any():
        return cleabs

    size = (between[:, 1] - between[:, 0]) * length.to_numpy("float64")[arc]
    parts["length"] = size
    whole = parts[~cut].groupby("arc")["cleabs"].min()
    left = parts[~parts["arc"].isin(whole.index)]
    left = left.groupby(["cleabs", "arc"], as_index=False)["length"].sum()
    left = left.sort_values(["cleabs", "length", "arc"], ascending=[True, False, True])
    longest = left.drop_duplicates("cleabs").groupby("arc")["cleabs"].min()

    res = pd.concat([whole, longest]).astype("Int64").reindex(range(len(cleabs)))
    none = res.isna().to_numpy()
    res[none] = -np.arange(1, none.sum() + 1)
    return pd.Series(res.astype(cleabs.dtype).array, cleabs.index, name=cleabs.name)
