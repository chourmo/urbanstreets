"""Streets that only follow each other are measured as one."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.geometry import union
from urbanstreets.segments import cut_parts, slopes


def walk(
    source: np.ndarray,
    target: np.ndarray,
    ring: np.ndarray,
    sides: np.ndarray | None = None,
) -> list:
    """Chains of streets joined at nodes of two streets, as (row, reversed). With
    sides, the flags of the left and right sides that each street has, a street and
    one way of a dual carriageway are not joined"""
    n = len(source)
    node = np.r_[source, target]
    ends = pd.DataFrame({"node": node, "key": np.r_[np.arange(n), np.arange(n)] * 2})
    ends.loc[n:, "key"] += 1
    degree = ends.groupby("node")["key"].transform("size")
    pair = ends[(degree == 2) & ~ring[ends["key"] // 2]]
    # not the nodes shared with a roundabout
    pair = pair[pair.groupby("node")["key"].transform("size") == 2].sort_values("node")
    keys = pair["key"].to_numpy()
    one, other = keys[::2], keys[1::2]
    if sides is not None:
        # both read along the chain, from one to the other
        before = np.where(one[:, None] % 2 == 1, sides[one // 2], sides[one // 2, ::-1])
        after = sides[other // 2]
        after = np.where(other[:, None] % 2 == 0, after, after[:, ::-1])
        same = (before == after).all(axis=1)
        one, other = one[same], other[same]
    joined = zip(one, other, strict=True)
    link = {a: b for a, b in joined if a // 2 != b // 2}
    link |= {b: a for a, b in link.items()}

    seen = np.zeros(n, dtype=bool)
    chains = []
    linked = np.unique(np.array(list(link), dtype=int) // 2)
    # open chains from one of their ends first, then the loops
    free = [k for row in linked for k in (2 * row, 2 * row + 1) if k not in link]
    for key in free + [2 * row for row in linked]:
        chain = []
        while key is not None and not seen[key // 2]:
            seen[key // 2] = True
            chain.append((int(key // 2), bool(key % 2)))
            key = link.get(key ^ 1)
        if len(chain) > 1:
            chains.append(chain)
        else:
            for row, _ in chain:
                seen[row] = False
    return chains


MEMBERS = ["row", "arc", "start", "line", "size", "back"]


def join_streets(
    lines: np.ndarray, table: pd.DataFrame, flags: pd.DataFrame | None, ring: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame | None, np.ndarray, pd.DataFrame]:
    """One line and row for the streets joined at nodes of two streets, when they have
    the same sides.

    table has one row by line, with ``source``, ``target``, the sides ``1`` and
    ``-1``, ``left`` and ``right`` (facades), ``half``, ``wall`` and ``built``.
    flags are the parts of the streets (``arc`` as row number, ``start``, ``end``
    from 0 to 1 and ``value``). The merged row keeps the other values of its
    longest street. Returns the lines, table, flags and ring, ``count`` being the
    number of streets of each row, and the members of the merged rows, in order:
    ``row`` in the new table, ``arc``, ``start`` (position of the street along the
    merged line, in metres), ``line``, ``size`` (its length) and ``back`` (read
    backwards), see split_streets.
    """
    n = len(lines)
    size = shapely.length(lines)
    table = table.assign(count=1)
    sides = table[[1, -1]].notna().to_numpy()
    chains = walk(table["source"].to_numpy(), table["target"].to_numpy(), ring, sides)
    if not chains:
        return lines, table, flags, ring, pd.DataFrame(columns=MEMBERS)

    # the streets of the chains, in their order; first is the first one of each
    index = np.array([row for chain in chains for row, _ in chain])
    back = np.array([reverse for chain in chains for _, reverse in chain])
    count = np.array([len(chain) for chain in chains])
    first = np.cumsum(count) - count
    number = np.repeat(np.arange(len(chains)), count)
    parts = np.split(size[index], first[1:])
    start = np.concatenate([np.r_[0, np.cumsum(x)[:-1]] for x in parts])
    whole = np.array([np.cumsum(x)[-1] for x in parts])
    kept = np.setdiff1d(np.arange(n), index)
    members = pd.DataFrame(
        {
            "row": number + len(kept),
            "arc": table["arc"].to_numpy()[index],
            "start": start,
            "line": lines[index],
            "size": size[index],
            "back": back,
        }
    )

    # the values of the longest street, then those of all of them
    old = table.iloc[index]
    rows = table.iloc[index[first + [int(np.argmax(x)) for x in parts]]].copy()
    for a, b, reduce in ((1, -1, np.fmax), ("left", "right", np.fmin)):
        x, y = old[a].to_numpy(float), old[b].to_numpy(float)
        rows[a] = reduce.reduceat(np.where(back, y, x), first)
        rows[b] = reduce.reduceat(np.where(back, x, y), first)
    last = first + count - 1
    source, target = old["source"].to_numpy(), old["target"].to_numpy()
    rows["source"] = np.where(back[first], target[first], source[first])
    rows["target"] = np.where(back[last], source[last], target[last])
    rows["half"] = np.fmax.reduceat(old["half"].to_numpy(float), first)
    rows["wall"] = np.fmin.reduceat(old["wall"].to_numpy(float), first)
    # not known when a street is open on one side
    rows["built"] = np.minimum.reduceat(old["built"].to_numpy(float), first)
    if "link" in old:
        rows["link"] = np.logical_and.reduceat(old["link"].to_numpy(bool), first)
    rows["count"] = count
    res = pd.concat([table.iloc[kept], rows], ignore_index=True)
    res = res.astype(table.dtypes.to_dict())

    if flags is not None:
        place = np.full(n, -1)
        place[kept] = np.arange(len(kept))
        arc = flags["arc"].to_numpy(int)
        single = flags.assign(arc=place[arc])[place[arc] >= 0]
        # position along the chain, in its direction
        place[:] = -1
        place[index] = np.arange(len(index))
        found = np.flatnonzero(place[arc] >= 0)
        found = found[np.argsort(place[arc[found]], kind="stable")]
        at, part = place[arc[found]], flags.iloc[found]
        low, high = part["start"].to_numpy(float), part["end"].to_numpy(float)
        low, high = (
            np.where(back[at], 1 - high, low),
            np.where(back[at], 1 - low, high),
        )
        long, total = size[index][at], whole[number[at]]
        part = part.assign(
            arc=number[at] + len(kept),
            start=(start[at] + low * long) / total,
            end=(start[at] + high * long) / total,
        )
        flags = pd.concat([single, part], ignore_index=True)
        flags = flags.sort_values(["arc", "start"])
    new_lines = gh.join_lines(gpd.GeoSeries(lines[index]), number, reverse=back)
    lines = np.r_[lines[kept], new_lines.to_numpy()]
    ring = np.r_[ring[kept], np.zeros(len(chains), dtype=bool)]
    return lines, res, flags, ring, members


def member_limits(
    limits: pd.DataFrame, arcs: np.ndarray, members: pd.DataFrame
) -> pd.DataFrame:
    """The limits of facade_polygons given back to the streets the rows are made of.

    arcs are the street of each row, members come from join_streets. Adds ``arc``, and
    turns ``side`` for a street read backwards."""
    row = limits["row"].to_numpy(int)
    arc, side = arcs[row], limits["side"].to_numpy()
    if len(members):
        # the members are sorted by row then start: a single increasing key
        parts = members.sort_values(["row", "start"])
        owner, start = parts["row"].to_numpy(int), parts["start"].to_numpy(float)
        back = parts["back"].to_numpy(bool)
        size = max(start.max(), limits["position"].max()) + 1
        found = np.searchsorted(
            owner * size + start, row * size + limits["position"].to_numpy(), "right"
        )
        found = np.maximum(found - 1, 0)
        mine = owner[found] == row
        arc = np.where(mine, parts["arc"].to_numpy(int)[found], arc)
        side = np.where(mine & back[found], -side, side)
    return limits.assign(arc=arc, side=side)


def arc_intervals(
    steps: pd.DataFrame, arcs: np.ndarray, sizes: np.ndarray, members: pd.DataFrame
) -> pd.DataFrame:
    """Parts of the rows of join_streets as parts of the streets they are made of.

    steps has the ``row``, ``side``, ``start`` and ``end`` (in metres along the row)
    and other columns, arcs and sizes are the street and the length of each row.
    Returns them with ``arc``, ``side`` turned for a street read backwards, and
    ``start`` and ``end`` from 0 to 1, sorted along the streets. ``slope`` is turned
    and by unit of these positions too, see segments."""
    row = steps["row"].to_numpy(int)
    alone = ~steps["row"].isin(members["row"]).to_numpy(bool)
    single = steps[alone].drop(columns="row")
    single.insert(0, "arc", arcs[row[alone]])
    single["slope"] = slopes(single) * sizes[row[alone]]
    for name in ("start", "end"):
        single[name] = single[name] / sizes[row[alone]]
    if alone.all():
        return single.sort_values(["arc", "side", "start"], ignore_index=True)
    parts = members[["row", "arc", "start", "size", "back"]]
    parts = parts.rename(columns={"start": "from"}).astype({"row": int})
    found = steps[~alone].astype({"row": int}).merge(parts, on="row")
    size, back = found["size"].to_numpy(float), found["back"].to_numpy(bool)
    origin = found["from"].to_numpy(float)
    found = cut_parts(
        found,
        np.clip(found["start"].to_numpy(float), origin, origin + size),
        np.clip(found["end"].to_numpy(float), origin, origin + size),
    )
    low = (found["start"].to_numpy() - origin) / size
    high = (found["end"].to_numpy() - origin) / size
    found["slope"] *= np.where(back, -size, size)
    found["start"] = np.where(back, 1 - high, low)
    found["end"] = np.where(back, 1 - low, high)
    found["side"] = np.where(back, -found["side"], found["side"])
    found = found[(high - low) * size > 1e-6][single.columns]
    res = pd.concat([single, found], ignore_index=True)
    return res.sort_values(["arc", "side", "start"], ignore_index=True)


def row_intervals(
    parts: pd.DataFrame, arcs: np.ndarray, sizes: np.ndarray, members: pd.DataFrame
) -> pd.DataFrame:
    """Parts of the streets as parts of the rows of join_streets, the inverse of
    arc_intervals; the streets that are in no row are left out"""
    alone = np.setdiff1d(np.arange(len(arcs)), members["row"].to_numpy(int))
    table = pd.DataFrame({"row": alone, "arc": arcs[alone], "from": 0.0})
    table = table.assign(size=sizes[alone], back=False)
    if len(members):
        chains = members.rename(columns={"start": "from"})[table.columns]
        table = pd.concat([table, chains], ignore_index=True)
    table = table.astype({"row": int, "arc": int, "size": float, "back": bool})
    found = parts.merge(table, on="arc")
    size, origin = found["size"].to_numpy(), found["from"].to_numpy(float)
    back = found["back"].to_numpy()
    low, high = found["start"].to_numpy(float), found["end"].to_numpy(float)
    found["start"] = origin + np.where(back, 1 - high, low) * size
    found["end"] = origin + np.where(back, 1 - low, high) * size
    found["side"] = np.where(back, -found["side"], found["side"])
    found["slope"] = slopes(found) * np.where(back, -1, 1) / size
    found = found.drop(columns=["arc", "from", "size", "back"])
    return found.sort_values(["row", "side", "start"], ignore_index=True)


def split_streets(
    polygons: np.ndarray,
    rows: np.ndarray,
    lines: np.ndarray,
    members: pd.DataFrame,
    half_width: float = 40.0,
) -> pd.DataFrame:
    """Polygons of the merged streets given back to the streets they are made of.

    Each polygon is cut across the merged line where two streets meet, and each
    piece goes to the street running through it, else to the closest one. A piece
    with several streets, as when they turn back beside each other, is shared
    between them, each point going to the closest one.

    Parameters
    ----------
    polygons : numpy.ndarray
        Polygons of merged rows.
    rows : numpy.ndarray
        Row of each polygon in the table of join_streets.
    lines : numpy.ndarray
        Merged lines, by row.
    members : pandas.DataFrame
        Members of the merged rows, see join_streets.
    half_width : float, default 40
        Length of the cuts on each side of the line, in metres.

    Returns
    -------
    pandas.DataFrame
        ``arc`` and ``geometry``, one row by street with a part of the polygons.
    """
    shapes = pd.DataFrame({"shape": np.arange(len(polygons)), "row": rows})
    shapes = shapes[~shapely.is_missing(polygons)]
    if not len(shapes):
        return pd.DataFrame(columns=["arc", "geometry"])
    # the joints: every street of a chain but its first one starts at one
    joints = members[members["row"].isin(shapes["row"]) & (members["start"] > 0)]
    line = lines[joints["row"].to_numpy(int)]
    start = joints["start"].to_numpy(float)
    point, before, after = (
        shapely.get_coordinates(shapely.line_interpolate_point(line, start + x))
        for x in (0.0, -1.0, 1.0)
    )
    along = after - before
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    across *= half_width / np.maximum(np.hypot(*across.T), 1e-9)[:, None]
    cuts = shapely.linestrings(np.stack([point - across, point + across], axis=1))
    number, local = np.unique(joints["row"].to_numpy(int), return_inverse=True)
    order = np.argsort(local, kind="stable")
    cutters = shapely.multilinestrings(cuts[order], indices=local[order])
    cutters = pd.Series(shapely.buffer(cutters, 0.001, cap_style="flat"), index=number)

    pieces = shapely.difference(
        polygons[shapes["shape"]], cutters.reindex(shapes["row"]).to_numpy()
    )
    parts, index = shapely.get_parts(pieces, return_index=True)
    pairs = pd.DataFrame(
        {"part": np.arange(len(parts)), "row": shapes["row"].to_numpy()[index]}
    ).merge(members, on="row")
    part, line = parts[pairs["part"]], pairs["line"].to_numpy()
    pairs["inside"] = shapely.length(shapely.intersection(line, part))
    pairs["away"] = shapely.distance(line, shapely.point_on_surface(part))
    through = pairs[pairs["inside"] > 1.0]
    through = through[through.groupby("part")["part"].transform("size") > 1]
    shared = gh.nearest_parts(
        gpd.GeoSeries(parts),
        gpd.GeoSeries(line[through.index]),
        through["part"],
        spacing=1.0,
    )
    found = shared.notna().to_numpy()
    best = pairs[~pairs["part"].isin(through["part"])]
    best = best.sort_values(["part", "inside", "away"], ascending=[True, False, True])
    best = best.drop_duplicates("part")
    owner = np.r_[best["arc"].to_numpy(), through["arc"].to_numpy()[found]]
    pieces = np.r_[parts[best["part"]], shared.to_numpy()[found]]
    codes, arcs = pd.factorize(owner)
    joined = union(pieces, codes, len(arcs))
    return pd.DataFrame({"arc": np.asarray(arcs), "geometry": joined})
