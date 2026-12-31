"""Right-of-way corrected by hand: limits drawn as lines, read as widths of the
streets, see Streets.apply_corrections."""

import logging
from collections.abc import Collection

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbanstreets.facades import right_of_way_streets
from urbanstreets.provenance import add_step
from urbanstreets.rightofway import side_minimum
from urbanstreets.steps import right_angles, step_limits, swept
from urbanstreets.utils import SIDES, to_arrow
from urbanstreets.widths import (
    CORRECTED,
    STATES,
    _overlay,
    _set_widths,
    has_widths,
    stored_states,
)

logger = logging.getLogger(__name__)

# distance between two rays, and farthest limit from the axis, in metres
STEP, REACH = 1.0, 45.0
# longest part of a side without ray between two parts of the same line, and at the end
# of a street, that takes the width beside it, in metres
GAP, END = 10.0, 3.0
# the point of a limit is closer to its street than to the others, up to this distance
CLOSEST = 0.5
# how much narrower than its carriageway a side may be, in metres: the widths and the
# axes of the BD TOPO are not more accurate
NARROW = 1.0
# smallest share of the rays of a line that makes a problem
SHARE = 0.1
# largest median distance to the estimate that is not worth a check, in metres
FAR = 5.0

# what is told of a line; the first ones stop it from being applied
BUILDING, CARRIAGEWAY, AXIS = "obstacle traversé", "chaussée rognée", "axe traversé"
OTHER_STREET = "autre tronçon"
NOTHING, FAR_FROM_ESTIMATE = "sans rue", "loin de l'estimation"
BLOCKING = (BUILDING, CARRIAGEWAY, AXIS, OTHER_STREET)
# what becomes of a line
APPLIED, TO_CHECK, LOST = "appliquée", "à revoir", "perdue"
OUTSIDE = "hors secteur"
# distance to the closest street from which a line is out of the network, in metres
AWAY = 200.0


def limit_lines(streets) -> gpd.GeoDataFrame:
    """Limits of the stored widths as lines, see Streets.limit_lines"""
    data = streets.data
    parts = stored_states(streets)
    lines = shapely.force_2d(data.geometry.to_numpy())
    # one line by side and state, with redents at right angles
    parts = parts.sort_values(["arc", "side", "start"], ignore_index=True)
    before = parts.shift()
    new = (parts[["arc", "side", "state"]] != before[["arc", "side", "state"]]).any(
        axis=1
    )
    new |= parts["start"] - before["end"] > 1e-6
    parts["line"] = new.cumsum() - 1
    arc = parts["arc"].to_numpy(int)
    cut = gh.line_substrings(
        gpd.GeoSeries(lines[arc]), parts["start"].to_numpy(), parts["end"].to_numpy()
    )
    rays = gh.perpendicular_rays(cut, 2.0, 1.0, fit=True, tangent=1.0, geometry=False)
    rays = rays[rays["side"].to_numpy() == parts["side"].to_numpy()[rays["row"]]]
    row = rays["row"].to_numpy(int)
    group = parts["line"].to_numpy()[row]
    value = parts["value"].to_numpy()[row]
    axis, normal = rays[["x", "y"]].to_numpy(), rays[["dx", "dy"]].to_numpy()
    _, corners, group = right_angles(axis, value, normal, group)
    kept, group = np.unique(group, return_inverse=True)
    shapes = shapely.linestrings(corners, indices=group)
    res = parts.drop_duplicates("line").set_index("line").loc[kept]
    arc = res["arc"].to_numpy(int)
    res = pd.DataFrame(
        {
            "arc": data.index.to_numpy()[arc],
            "cote": res["side"].map(SIDES).to_numpy(),
            "etat": res["state"].to_numpy(),
        }
    )
    for name in ("cleabs", "nom_voie"):
        if name in data:
            res[name] = data[name].iloc[arc].to_numpy()
    return gpd.GeoDataFrame(res, geometry=shapely.simplify(shapes, 0.05), crs=data.crs)


def _bdtopo_arcs(data: pd.DataFrame, arc: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """cleabs of the BD TOPO arc under positions along the streets, from 0 to 1"""
    res = data["cleabs"].iloc[arc].to_numpy(dtype=object, na_value=None)
    if "troncons" not in data or not len(arc):
        return res
    lists = to_arrow(data["troncons"].array)
    if not pa.types.is_list(lists.type) and not pa.types.is_large_list(lists.type):
        return res
    flat = pc.list_flatten(lists)
    table = pd.DataFrame(
        {
            "arc": pc.list_parent_indices(lists).to_numpy(),
            "start": pc.list_element(pc.struct_field(flat, "entre"), 0).to_numpy(False),
            "cleabs": pc.struct_field(flat, "cleabs").to_numpy(False),
        }
    )
    asked = pd.DataFrame({"arc": arc, "start": ratio, "row": np.arange(len(arc))})
    asked = asked.astype({"arc": "int64"}).sort_values("start")
    table = table.astype({"arc": "int64"}).sort_values("start")
    found = pd.merge_asof(asked, table, on="start", by="arc").sort_values("row")
    names = found["cleabs"].to_numpy()
    return np.where(pd.isna(names), res, names)


def _first(shapes: np.ndarray, rays: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Distance of the first shape along each ray, infinite without one, and its row
    number, -1 without one"""
    if not len(shapes) or not len(rays):
        return np.full(len(rays), np.inf), np.full(len(rays), -1)
    hits = gh.RayCaster(gpd.GeoSeries(shapes)).first(rays)
    distance = hits["distance"].fillna(np.inf).to_numpy(float)
    return distance, hits["obstacle"].fillna(-1).to_numpy(int)


def _rays(streets, parts: pd.DataFrame, drawn: np.ndarray) -> pd.DataFrame:
    """The rays from the axes to the drawn lines: ``arc``, ``side``, ``position`` and
    ``size`` of the arc, ``line`` (row in drawn) and ``distance``"""
    lines = shapely.force_2d(streets.data.geometry.to_numpy())
    ground = right_of_way_streets(streets) & streets._level().eq(0).to_numpy(bool)
    sides = parts.groupby(["arc", "side"]).agg(
        low=("start", "min"), high=("end", "max")
    )
    ground[parts["arc"].to_numpy(int)] = True
    near = shapely.STRtree(lines).query(drawn, predicate="dwithin", distance=REACH)[1]
    near = np.intersect1d(near, parts["arc"].to_numpy(int))
    size = shapely.length(lines)
    rays = gh.perpendicular_rays(
        *(gpd.GeoSeries(lines[near]), STEP, REACH),
        fit=True,
        tangent=1.0,
        geometry=False,
    )
    rays["arc"] = near[rays["row"].to_numpy(int)]
    rays["size"] = size[rays["arc"]]
    # only where the side has a width: neither in the junctions, nor on the other side
    # of a dual carriageway
    rays = rays.join(sides, on=["arc", "side"])
    ratio = rays["position"] / rays["size"]
    inside = (ratio >= rays["low"] - 1e-3) & (ratio <= rays["high"] + 1e-3)
    rays = rays[inside].reset_index(drop=True)

    distance, line = _first(drawn, rays)
    rays = rays.assign(distance=distance, line=line)[line >= 0].reset_index(drop=True)
    # a line belongs to the closest street, on this side of the others
    normal = rays[["dx", "dy"]].to_numpy() / REACH
    point = rays[["x", "y"]].to_numpy() + rays[["distance"]].to_numpy() * normal
    others = np.flatnonzero(ground)
    tree = shapely.STRtree(lines[others])
    points = shapely.points(point)
    i, j = tree.query_nearest(points, all_matches=False)
    own = shapely.distance(points, lines[rays["arc"].to_numpy(int)])
    nearest = np.full(len(rays), np.inf)
    nearest[i] = shapely.distance(points[i], lines[others[j]])
    return rays[own <= nearest + CLOSEST].reset_index(drop=True)


def _runs(rays: pd.DataFrame) -> np.ndarray:
    """Number of the part of a side each ray belongs to: rays of one line that follow
    each other. The rays are sorted"""
    gap = rays["position"].diff().to_numpy() > GAP
    other = (rays[["arc", "side", "line"]].diff() != 0).any(axis=1).to_numpy()
    return np.cumsum(gap | other) - 1


def _drawn_parts(rays: pd.DataFrame, state: np.ndarray) -> pd.DataFrame:
    """Steps of the sides, from the sorted rays and the state of each line"""
    run = _runs(rays)
    origin = rays[["x", "y"]].to_numpy()
    normal = rays[["dx", "dy"]].to_numpy() / REACH
    limit, position = rays["distance"].to_numpy(), rays["position"].to_numpy()
    weight = swept(origin, normal, limit, run)
    # no minimum: the drawn line is right
    value = step_limits(limit, run, position, weight, np.full(len(rays), -np.inf))
    first = np.r_[True, run[1:] != run[:-1]]
    last = np.r_[first[1:], True]
    size = rays["size"].to_numpy()
    low, high = (rays[x].to_numpy() * size for x in ("low", "high"))
    # half a step around the rays at the ends, up to the end of the side when close
    start = np.where(first, position - STEP / 2, np.nan)
    start = np.where(first & (position - low < END), low, np.maximum(start, low))
    end = np.where(last, position + STEP / 2, np.nan)
    end = np.where(last & (high - position < END), high, np.minimum(end, high))
    middle = (position + np.r_[position[0], position[:-1]]) / 2
    new = np.flatnonzero(first | np.r_[True, value[1:] != value[:-1]])
    stop = np.r_[new[1:], len(rays)] - 1
    res = pd.DataFrame(
        {
            "arc": rays["arc"].to_numpy(int)[new],
            "side": rays["side"].to_numpy(int)[new],
            "start": np.where(first[new], start[new], middle[new]),
            "end": np.where(last[stop], end[stop], middle[np.r_[new[1:], 0]]),
            "value": value[new],
            "state": state[rays["line"].to_numpy(int)[new]],
        }
    )
    res[["start", "end"]] = res[["start", "end"]].div(size[new], axis=0)
    # two lines close to each other along a side: each part ends where the next starts
    res = res.sort_values(["arc", "side", "start"], ignore_index=True)
    after = res.groupby(["arc", "side"])["start"].shift(-1, fill_value=np.inf)
    res["end"] = np.minimum(res["end"], after)
    return res[res["end"] - res["start"] > 1e-6]


def _former_arcs(drawn: gpd.GeoDataFrame) -> list[set]:
    """cleabs of the BD TOPO arcs each line was applied to before"""
    if "cleabs" not in drawn:
        return [set()] * len(drawn)
    values = drawn["cleabs"].astype("string").fillna("")
    return [set(x.split()) for x in values]


def apply_corrections(
    streets,
    drawn: gpd.GeoDataFrame,
    obstacles: gpd.GeoDataFrame | None,
    snap: float,
    accepted: Collection[str],
) -> gpd.GeoDataFrame:
    """Replace the widths by those of drawn lines, see Streets.apply_corrections"""
    if not has_widths(streets):
        raise ValueError("call add_right_of_way before")
    for name, other in (("drawn", drawn), ("obstacles", obstacles)):
        if other is not None and other.crs != streets.data.crs:
            raise ValueError(f"{name} and streets must have the same CRS")
    unknown = set(accepted) - set(BLOCKING)
    if unknown:
        raise ValueError(f"accepted: unknown problems {sorted(unknown)}")
    shapes = shapely.force_2d(drawn.geometry.to_numpy())
    if not np.isin(shapely.get_type_id(shapes), (-1, 1, 5)).all():
        raise ValueError("drawn must contain lines")
    state = np.full(len(drawn), CORRECTED, dtype=object)
    if "etat" in drawn:
        values = drawn["etat"].astype("string").fillna(CORRECTED)
        if not values.isin(STATES[1:]).all():
            raise ValueError(f"etat of the lines: {' or '.join(STATES[1:])}")
        state = values.to_numpy(dtype=object)

    data = streets.data
    parts = stored_states(streets)
    rays = _rays(streets, parts, shapes)
    rays = rays.sort_values(["arc", "side", "position"], ignore_index=True)
    arc, side = rays["arc"].to_numpy(int), rays["side"].to_numpy(int)
    ratio = (rays["position"] / rays["size"]).to_numpy()
    distance = rays["distance"].to_numpy()

    # against the buildings: on the wall when it is close, never behind it
    behind, read = np.zeros(len(rays), dtype=bool), distance
    if obstacles is not None:
        walls = shapely.force_2d(obstacles.geometry.to_numpy())
        near = shapely.STRtree(walls).query(shapes, "dwithin", distance=REACH)[1]
        wall = _first(walls[np.unique(near)], rays)[0]
        behind = wall < distance - snap
        on_wall = np.abs(wall - distance) <= snap
        if BUILDING not in accepted:
            # a corner cut by a line that is right elsewhere
            on_wall |= behind
        read = np.where(on_wall, wall, distance)
    # half the carriageway and what is known beside it, without the bike lanes
    minimum = side_minimum(streets, bike_widths={})
    mini = np.where(side == 1, minimum[1][0][arc], minimum[-1][0][arc])
    narrow = distance < mini - NARROW
    asked = pd.DataFrame({"arc": arc, "side": side, "start": ratio})
    former = _value_at(parts, asked)

    table = pd.DataFrame(
        {
            "line": rays["line"].to_numpy(int),
            BUILDING: behind,
            CARRIAGEWAY: narrow,
            "ecart": distance - former,
        }
    )
    groups = table.groupby("line")
    share = groups[[BUILDING, CARRIAGEWAY]].mean().reindex(range(len(drawn)))
    problems = {x: (share[x] > SHARE).to_numpy(bool) for x in (BUILDING, CARRIAGEWAY)}
    gap = groups["ecart"].median().reindex(range(len(drawn)))
    count = groups.size().reindex(range(len(drawn)), fill_value=0).to_numpy()
    # a line on both sides of an axis it follows, not of a street it only passes by
    pairs = table.assign(arc=arc).groupby(["line", "arc"]).size().reset_index(name="n")
    pairs = pairs[pairs["n"] > SHARE * count[pairs["line"].to_numpy(int)]]
    lines = shapely.force_2d(data.geometry.to_numpy())
    crossed = shapely.intersects(
        shapes[pairs["line"].to_numpy(int)], lines[pairs["arc"].to_numpy(int)]
    )
    problems[AXIS] = np.isin(np.arange(len(drawn)), pairs["line"][crossed])

    # the BD TOPO arcs beside the lines, and those of the edition before
    names = [set() for _ in range(len(drawn))]
    if "cleabs" in data:
        under = pd.DataFrame(
            {"line": table["line"], "cleabs": _bdtopo_arcs(data, arc, ratio)}
        )
        # a few rays on the next arc do not count
        under["cleabs"] = under["cleabs"].astype("Int64").astype("string")
        under = under.value_counts().rename("rays").reset_index()
        under = under[under["rays"] * STEP >= END]
        for line, values in under.groupby("line")["cleabs"]:
            # the negative ids are only those of this network
            names[line] = {x for x in values if not x.startswith("-")}
    old = _former_arcs(drawn)
    problems[OTHER_STREET] = np.array(
        [bool(a) and bool(b) and not a & b for a, b in zip(names, old, strict=True)],
        dtype=bool,
    )
    problems[NOTHING] = count == 0
    problems[FAR_FROM_ESTIMATE] = (gap.abs() > FAR).to_numpy(bool)

    stopped = np.zeros(len(drawn), dtype=bool)
    for name in BLOCKING:
        if name not in accepted:
            stopped |= problems[name]
    applied = ~stopped & (count > 0)
    used = applied[table["line"].to_numpy(int)]
    if used.any():
        rays = rays.assign(distance=read)[used].reset_index(drop=True)
        new = _drawn_parts(rays, state)
        _set_widths(streets, _overlay(parts, new, ["value", "state"]))
    streets.attrs = add_step(
        streets.attrs, "apply_corrections", {"lines": int(applied.sum())}
    )

    res = drawn.copy()
    res["etat"] = state
    # the network may only cover a part of the lines
    near = shapely.STRtree(lines).query(shapes, predicate="dwithin", distance=AWAY)[0]
    outside = ~np.isin(np.arange(len(drawn)), near)
    status = np.select(
        [applied, outside, count == 0], [APPLIED, OUTSIDE, LOST], TO_CHECK
    )
    problems[NOTHING] = problems[NOTHING] & ~outside
    res["statut"] = pd.array(status, dtype="string")
    listed = [
        ", ".join(name for name, flags in problems.items() if flags[i])
        for i in range(len(drawn))
    ]
    res["problemes"] = pd.array([x or None for x in listed], dtype="string")
    res["cleabs"] = pd.array(
        [" ".join(sorted(x or y)) or None for x, y in zip(names, old, strict=True)],
        dtype="string",
    )
    res["longueur_lue"] = count * STEP
    res["ecart_estimation"] = gap.round(2).to_numpy()
    logger.info(
        "corrections: %d lines applied, %d to check, %d without street, %d outside",
        *((status == x).sum() for x in (APPLIED, TO_CHECK, LOST, OUTSIDE)),
    )
    return res


def _value_at(parts: pd.DataFrame, asked: pd.DataFrame) -> np.ndarray:
    """Width of the parts at positions (``start``) along the sides"""
    asked = asked.assign(row=np.arange(len(asked))).sort_values("start")
    known = parts[["arc", "side", "start", "value"]].astype(
        {"arc": "int64", "side": "int64"}
    )
    found = pd.merge_asof(
        asked.astype({"arc": "int64", "side": "int64"}),
        known.sort_values("start"),
        on="start",
        by=["arc", "side"],
    )
    return found.sort_values("row")["value"].to_numpy(float)
