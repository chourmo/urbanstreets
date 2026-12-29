"""Streets that only follow each other are measured as one."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urbanstreets.geometry import union


def _walk(source: np.ndarray, target: np.ndarray, ring: np.ndarray) -> list:
    """Chains of streets joined at nodes of two streets, as (row, reversed)"""
    n = len(source)
    node = np.r_[source, target]
    ends = pd.DataFrame({"node": node, "key": np.r_[np.arange(n), np.arange(n)] * 2})
    ends.loc[n:, "key"] += 1
    degree = ends.groupby("node")["key"].transform("size")
    pair = ends[(degree == 2) & ~ring[ends["key"] // 2]]
    # not the nodes shared with a roundabout
    pair = pair[pair.groupby("node")["key"].transform("size") == 2].sort_values("node")
    keys = pair["key"].to_numpy()
    joined = zip(keys[::2], keys[1::2], strict=True)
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


MEMBERS = ["row", "arc", "start", "line"]


def merge_chains(
    lines: np.ndarray, table: pd.DataFrame, flags: pd.DataFrame | None, ring: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame | None, np.ndarray, pd.DataFrame]:
    """One line and row for the streets joined at nodes of two streets.

    table has one row by line, with ``source``, ``target``, the sides ``1`` and
    ``-1``, ``left`` and ``right`` (facades), ``half``, ``wall`` and ``built``.
    flags are the parts of the streets (``arc`` as row number, ``start``, ``end``
    from 0 to 1 and ``value``). The merged row keeps the other values of its
    longest street. Returns the lines, table, flags and ring, ``count`` being the
    number of streets of each row, and the members of the merged rows, in order:
    ``row`` in the new table, ``arc``, ``start`` (position of the street along the
    merged line, in metres) and ``line``, see split_chains.
    """
    n = len(lines)
    size = shapely.length(lines)
    table = table.assign(count=1)
    chains = _walk(table["source"].to_numpy(), table["target"].to_numpy(), ring)
    if not chains:
        return lines, table, flags, ring, pd.DataFrame(columns=MEMBERS)

    member = np.zeros(n, dtype=bool)
    rows, parts, members = [], [], []
    for number, chain in enumerate(chains):
        index = np.array([row for row, _ in chain])
        back = np.array([reverse for _, reverse in chain])
        member[index] = True
        offset = np.r_[0, np.cumsum(size[index])]
        members.append(
            pd.DataFrame(
                {
                    "row": number,
                    "arc": table["arc"].to_numpy()[index],
                    "start": offset[:-1],
                    "line": lines[index],
                }
            )
        )
        old = table.iloc[index]
        row = table.iloc[index[np.argmax(size[index])]].copy()
        for a, b in ((1, -1), ("left", "right")):
            x, y = old[a].to_numpy(float), old[b].to_numpy(float)
            reduce = np.fmax.reduce if a == 1 else np.fmin.reduce
            row[a] = reduce(np.where(back, y, x))
            row[b] = reduce(np.where(back, x, y))
        row["source"] = old["target" if back[0] else "source"].iloc[0]
        row["target"] = old["source" if back[-1] else "target"].iloc[-1]
        row["half"] = old["half"].max()
        row["wall"] = old["wall"].min()
        row["built"] = old["built"].to_numpy(float).min()
        if "link" in old:
            row["link"] = old["link"].all()
        row["count"] = len(chain)
        rows.append(row)
        if flags is not None:
            for place, (r, reverse) in enumerate(chain):
                part = flags[flags["arc"] == r]
                start, end = part["start"], part["end"]
                if reverse:
                    start, end = 1 - end, 1 - start
                parts.append(
                    part.assign(
                        arc=number,
                        start=(offset[place] + start * size[r]) / offset[-1],
                        end=(offset[place] + end * size[r]) / offset[-1],
                    )
                )

    kept = np.flatnonzero(~member)
    res = pd.concat([table.iloc[kept], pd.DataFrame(rows)], ignore_index=True)
    res = res.astype(table.dtypes.to_dict())
    if flags is not None:
        number = np.full(n, -1)
        number[kept] = np.arange(len(kept))
        single = flags.assign(arc=number[flags["arc"].to_numpy(int)])
        parts = [x.assign(arc=x["arc"] + len(kept)) for x in parts]
        flags = pd.concat([single[single["arc"] >= 0], *parts], ignore_index=True)
        flags = flags.sort_values(["arc", "start"])
    joined = [row for chain in chains for row, _ in chain]
    new_lines = gh.join_lines(
        gpd.GeoSeries(lines[joined]),
        np.repeat(np.arange(len(chains)), [len(chain) for chain in chains]),
        reverse=[reverse for chain in chains for _, reverse in chain],
    )
    lines = np.r_[lines[kept], new_lines.to_numpy()]
    ring = np.r_[ring[kept], np.zeros(len(chains), dtype=bool)]
    members = pd.concat(members, ignore_index=True)
    members["row"] += len(kept)
    return lines, res, flags, ring, members


def _nearest_parts(polygon, lines: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Part of the polygon closer to each line than to the others"""
    size = shapely.length(lines)
    count = np.maximum(np.ceil(size / step).astype(int), 1)
    row = np.repeat(np.arange(len(lines)), count)
    rank = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    # in the middle of each step, the ends are shared by two lines
    along = (rank + 0.5) * (size / count)[row]
    points = shapely.line_interpolate_point(lines[row], along)
    cells = shapely.get_parts(
        shapely.voronoi_polygons(shapely.multipoints(points), extend_to=polygon)
    )
    i, j = shapely.STRtree(points).query(cells, predicate="contains")
    areas = union(cells[i], row[j], len(lines))
    return shapely.intersection(polygon, areas)


def split_chains(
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
        Row of each polygon in the table of merge_chains.
    lines : numpy.ndarray
        Merged lines, by row.
    members : pandas.DataFrame
        Members of the merged rows, see merge_chains.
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
    shared = [
        (rows["arc"].to_numpy(), _nearest_parts(parts[number], line[rows.index]))
        for number, rows in through.groupby("part")
    ]
    best = pairs[~pairs["part"].isin(through["part"])]
    best = best.sort_values(["part", "inside", "away"], ascending=[True, False, True])
    best = best.drop_duplicates("part")
    owner = np.concatenate([best["arc"].to_numpy(), *(x for x, _ in shared)])
    pieces = np.concatenate([parts[best["part"]], *(x for _, x in shared)])
    codes, arcs = pd.factorize(owner)
    joined = union(pieces, codes, len(arcs))
    return pd.DataFrame({"arc": np.asarray(arcs), "geometry": joined})
