"""Islands: the areas enclosed by streets, without obstacle, that are a square or
lie between a street and its service lane (contre-allée)."""

import numpy as np
import pandas as pd
import pyarrow as pa
import shapely

from urbanstreets.thresholds import PARALLEL_DISTANCE
from urbanstreets.utils import PLACE_NAME

PLACE = "Place"
SERVICE_LANE = "Contre-allée"
ISLAND_TYPE = pa.struct(
    [("id", pa.int64()), ("type", pa.string()), ("ecart", pa.float64())]
)
# columns of the islands on the left and on the right of the geometry
ISLAND_COLUMNS = ("ilot_gauche", "ilot_droit")

# area of the islands that make a square, in m²: a smaller one only guides the
# traffic of a junction, a larger one is a park or a field
PLACE_AREA = (500.0, 5000.0)
# smallest compactness of the island of a square, 1 for a disc
COMPACT = 0.4
# smallest share of the outline of a square along public streets with a name
PUBLIC = 0.5
# share of the outline from which a part of a street is a whole side
SIDE = 0.2
# sides that are parallel: largest spread of the gap between them, in metres
SPREAD = 5.0
# positions along the shorter side where the gap is measured
SAMPLES = np.linspace(0.15, 0.85, 8)
# importance of the main street and of its service lane
MAIN, LANE = 4, 5


def _sides(lines: np.ndarray, pairs: pd.DataFrame, outline: np.ndarray) -> pd.DataFrame:
    """The sides of the islands: the connected parts of their outline made of one
    name, importance and kind of direction, long enough"""
    keys = ["face", "name", "importance", "oneway"]
    group = pairs.groupby(keys, sort=True).ngroup().to_numpy()
    order = np.argsort(group, kind="stable")
    merged = shapely.line_merge(
        shapely.multilinestrings(
            lines[pairs["line"].to_numpy()[order]], indices=group[order]
        )
    )
    parts, at = shapely.get_parts(merged, return_index=True)
    sides = pairs[keys].iloc[order].iloc[np.unique(group[order], return_index=True)[1]]
    sides = sides.iloc[at].reset_index(drop=True)
    sides["geometry"] = parts
    sides["length"] = shapely.length(parts)
    return sides[sides["length"] > SIDE * outline[sides["face"].to_numpy()]]


def _parallel(sides: pd.DataFrame) -> pd.DataFrame:
    """Pairs of parallel sides of an island, with the median gap between them: the
    sides of one name, or one with a name and one without"""
    sides = sides.reset_index(drop=True).rename_axis("side").reset_index()
    pairs = sides.merge(sides, on="face", suffixes=("_0", "_1"))
    name_0, name_1 = pairs["name_0"], pairs["name_1"]
    # the other pairs are not used: not measured
    wanted = ((name_0 == name_1) & (name_0 != "")) | ((name_0 == "") != (name_1 == ""))
    pairs = pairs[(pairs["side_0"] < pairs["side_1"]) & wanted].reset_index(drop=True)
    first, second = pairs["geometry_0"].to_numpy(), pairs["geometry_1"].to_numpy()
    longer = (pairs["length_0"] > pairs["length_1"]).to_numpy()
    short = np.where(longer, second, first)
    long = np.where(longer, first, second)
    gaps = np.stack(
        [
            shapely.distance(
                shapely.line_interpolate_point(short, x, normalized=True), long
            )
            for x in SAMPLES
        ]
    )
    pairs["ecart"] = np.median(gaps, axis=0)
    kept = (pairs["ecart"] <= PARALLEL_DISTANCE) & (gaps.std(axis=0) <= SPREAD)
    return pairs[kept]


def _on_left(lines: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """True when the face is on the left of the line, both arrays aligned, the
    line being on the outline of the face"""
    half = shapely.length(lines) / 2
    before = shapely.get_coordinates(shapely.line_interpolate_point(lines, half))
    after = shapely.get_coordinates(shapely.line_interpolate_point(lines, half + 0.1))
    tangent = after - before
    tangent /= np.maximum(np.hypot(*tangent.T), 1e-12)[:, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    probe = shapely.points((before + after) / 2 + 0.05 * normal)
    return shapely.contains(faces, probe)


def find_islands(
    lines: np.ndarray,
    names: pd.Series,
    importance: np.ndarray,
    oneway: np.ndarray,
    public: np.ndarray,
    ground: np.ndarray,
    obstacles: np.ndarray,
) -> list[pd.arrays.ArrowExtensionArray]:
    """The islands on the left and on the right of each line.

    lines are the streets, one value per line in the other arrays but obstacles:
    name, importance (1 the highest), one way, open to all, on the ground.

    Returns the two struct columns {id, type, ecart}, NA without island: a square
    is on all the lines around it, a service lane on the two parallel sides, with
    the median gap between them in metres.
    """
    lines = shapely.force_2d(lines)
    empty = [
        pd.arrays.ArrowExtensionArray(pa.nulls(len(lines), ISLAND_TYPE))
        for _ in ISLAND_COLUMNS
    ]
    floor = np.flatnonzero(ground)
    faces = shapely.get_parts(shapely.polygonize(lines[floor]))
    # without obstacle, and no street passing over or under
    free = np.ones(len(faces), dtype=bool)
    free[shapely.STRtree(obstacles).query(faces, predicate="intersects")[0]] = False
    faces = faces[free]
    tree = shapely.STRtree(lines[np.flatnonzero(~ground)])
    # only the faces touching such a street are shrunk, to leave out its ends
    touched = np.unique(tree.query(faces, predicate="intersects")[0])
    inner = shapely.buffer(faces[touched], -1.0)
    crossed = touched[np.unique(tree.query(inner, predicate="intersects")[0])]
    faces = np.delete(faces, crossed)
    if not len(faces):
        return empty

    area, outline = shapely.area(faces), shapely.length(faces)
    face, line = shapely.STRtree(lines[floor]).query(
        shapely.boundary(faces), predicate="covers"
    )
    line = floor[line]
    names = names.astype("string").fillna("").to_numpy(str)
    pairs = pd.DataFrame(
        {
            "face": face,
            "line": line,
            "name": names[line],
            "importance": importance[line],
            "oneway": oneway[line],
        }
    )

    sides = _sides(lines, pairs, outline)
    twins = _parallel(sides)
    high = twins[["importance_0", "importance_1"]].min(axis=1)
    low = twins[["importance_0", "importance_1"]].max(axis=1)
    same = twins["name_0"] == twins["name_1"]
    lane = same & (high <= MAIN) & (low == LANE)
    # parallel carriageways and unnamed service lanes are not squares
    carriageways = same & (high == low) & twins["oneway_0"] & twins["oneway_1"]
    anonymous = (twins["name_0"] == "") != (twins["name_1"] == "")
    anonymous &= (high <= MAIN) & (low == LANE)

    size = shapely.length(lines[line])
    along = np.bincount(
        face,
        weights=size * (public[line] & (names[line] != "")),
        minlength=len(faces),
    )
    place = (area >= PLACE_AREA[0]) & (area <= PLACE_AREA[1])
    place &= 4 * np.pi * area >= COMPACT * outline**2
    place &= along >= PUBLIC * outline
    # one street around the island, not named as a square: a housing estate
    named = pairs[pairs["name"] != ""]
    count = named.groupby("face")["name"].nunique()
    count = count.reindex(range(len(faces)), fill_value=0).to_numpy()
    square = named["name"].str.match(PLACE_NAME, case=False).fillna(False)
    square = np.isin(np.arange(len(faces)), named.loc[square.astype(bool), "face"])
    place &= (count > 1) | square
    place[twins.loc[lane | carriageways | anonymous, "face"].to_numpy()] = False

    rows = [pairs.loc[place[face], ["face", "line"]].assign(type=PLACE, ecart=np.nan)]
    lanes = twins[lane].sort_values("ecart").drop_duplicates("face")
    for end in ("0", "1"):
        # the lines of the face that make this side
        side = lanes[["face", f"geometry_{end}", "ecart"]].merge(
            pairs[["face", "line"]], on="face"
        )
        on = shapely.covers(
            side[f"geometry_{end}"].to_numpy(), lines[side["line"].to_numpy()]
        )
        rows.append(side.loc[on, ["face", "line", "ecart"]].assign(type=SERVICE_LANE))
    found = pd.concat(rows, ignore_index=True)
    if not len(found):
        return empty
    found["id"] = pd.factorize(found["face"], sort=True)[0]
    left = _on_left(lines[found["line"].to_numpy()], faces[found["face"].to_numpy()])

    columns = []
    for mask in (left, ~left):
        side = found[mask].drop_duplicates("line").set_index("line")
        side = side.reindex(range(len(lines)))
        values = [
            pa.array(side["id"], pa.int64(), from_pandas=True),
            pa.array(side["type"], pa.string(), from_pandas=True),
            pa.array(side["ecart"], pa.float64(), from_pandas=True),
        ]
        columns.append(
            pd.arrays.ArrowExtensionArray(
                pa.StructArray.from_arrays(
                    values,
                    fields=list(ISLAND_TYPE),
                    mask=pa.array(side["id"].isna().to_numpy()),
                )
            )
        )
    return columns


def square_cores(lines: np.ndarray, left, right) -> list:
    """Convex hulls of the islands that are squares, from the lines and their two
    island columns"""
    found = []
    for column in (left, right):
        values = pa.array(column.array, ISLAND_TYPE)
        place = pd.Series(values.field("type").to_pandas()).eq(PLACE).fillna(False)
        at = np.flatnonzero(place.to_numpy(bool) & values.is_valid().to_numpy(False))
        ids = values.field("id").to_pandas().to_numpy()[at]
        found.append(pd.DataFrame({"id": ids, "line": at}))
    found = pd.concat(found).sort_values("id", kind="stable")
    if not len(found):
        return []
    group = pd.factorize(found["id"])[0]
    around = shapely.multilinestrings(
        shapely.force_2d(lines[found["line"].to_numpy()]), indices=group
    )
    return list(shapely.convex_hull(around))
