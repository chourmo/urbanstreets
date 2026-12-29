"""Islands: the areas enclosed by streets, without obstacle, that are a square or
lie between a street and its service lane (contre-allée)."""

import geometryhelpers as gh
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely

from urbanstreets.geometry import components
from urbanstreets.thresholds import PARALLEL_DISTANCE
from urbanstreets.utils import ESTATE_NAME, PLACE_NAME

PLACE = "Place"
SERVICE_LANE = "Contre-allée"
ISLAND_TYPE = pa.struct(
    [("id", pa.int64()), ("type", pa.string()), ("ecart", pa.float64())]
)
# columns of the islands on the left and on the right of the geometry
ISLAND_COLUMNS = ("ilot_gauche", "ilot_droit")
# a service lane, or the short link between it and its main street
LINK = "Raccord"
LANE_COLUMN = "contre_allee"
LANE_TYPE = pa.struct(
    [
        ("role", pa.string()),
        ("principale", pa.int64()),
        ("cote", pa.string()),
        ("ecart", pa.float64()),
    ]
)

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
# a service lane runs beside its main street: largest angle between them, in
# degrees, measured every STEP metres, and smallest share of its length so
BESIDE_ANGLE, STEP, BESIDE = 10.0, 2.0, 0.4
# without a name it may be a car park or a lay-by: a larger share, and a smallest
# length beside the main street, in metres, with the lanes it continues
UNNAMED_BESIDE, UNNAMED_LENGTH = 0.5, 60.0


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
    sides of one name, or one of them without a name"""
    sides = sides.reset_index(drop=True).rename_axis("side").reset_index()
    pairs = sides.merge(sides, on="face", suffixes=("_0", "_1"))
    name_0, name_1 = pairs["name_0"], pairs["name_1"]
    # the other pairs are not used: not measured
    wanted = (name_0 == name_1) | (name_0 == "") | (name_1 == "")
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


def _beside(lanes: np.ndarray, mains: np.ndarray) -> np.ndarray:
    """Length of the longest stretch of each lane that runs beside its main street,
    both arrays aligned: same direction, not beyond the ends of the main street.
    The arms of a junction, that only leave the main street, have none."""
    count = np.maximum((shapely.length(lanes) / STEP).astype(int), 1)
    pair = np.repeat(np.arange(len(lanes)), count)
    first = np.repeat(np.cumsum(count) - count, count)
    along = (np.arange(len(pair)) - first + 0.5) * STEP
    lanes, mains = lanes[pair], mains[pair]
    across = shapely.line_locate_point(
        mains, shapely.line_interpolate_point(lanes, along)
    )

    ways = [
        gh.line_vectors(gpd.GeoSeries(lines), at - STEP, at + STEP)
        for lines, at in ((lanes, along), (mains, across))
    ]
    angle = gh.angle_diff(
        *(gh.bearing(way["dx"], way["dy"]) for way in ways), symmetric=True
    ).to_numpy()
    good = (angle <= BESIDE_ANGLE) & (across > 0)
    good &= across < shapely.length(mains) - 1e-6
    # the runs of good positions, a new one at each lane
    run = np.cumsum(np.r_[True, (np.diff(pair) != 0) | (np.diff(good) != 0)])
    runs = pd.DataFrame({"pair": pair[good], "run": run[good]})
    longest = runs.value_counts().groupby("pair").max() * STEP
    return longest.reindex(range(len(count)), fill_value=0.0).to_numpy(float)


def _service_lanes(twins: pd.DataFrame) -> pd.Series:
    """True for the pairs of sides that are a main street and its service lane, of
    the same name or without a name, really beside each other"""
    high = twins[["importance_0", "importance_1"]].min(axis=1)
    low = twins[["importance_0", "importance_1"]].max(axis=1)
    pairs = twins[(high <= MAIN) & (low == LANE)]
    second = (pairs["importance_1"] == LANE).to_numpy()
    lane = np.where(second, pairs["geometry_1"], pairs["geometry_0"])
    main = np.where(second, pairs["geometry_0"], pairs["geometry_1"])
    name = np.where(second, pairs["name_1"], pairs["name_0"])
    street = np.where(second, pairs["name_0"], pairs["name_1"])
    beside, length = _beside(lane, main), shapely.length(lane)
    named = (name != "") & (name == street) & (beside >= BESIDE * length)

    # without a name, the length is that of all the lanes following each other
    unnamed = np.flatnonzero((name == "") & (beside >= UNNAMED_BESIDE * length))
    found = named.copy()
    if len(unnamed):
        ends = shapely.get_coordinates(
            [shapely.get_point(lane[unnamed], end) for end in (0, -1)]
        ).round(2)
        node = np.unique(ends, axis=0, return_inverse=True)[1].reshape(2, -1)
        group = components(node[0], node[1], node.max() + 1)[node[0]]
        total = np.bincount(group, weights=beside[unnamed])[group]
        found[unnamed] = total >= UNNAMED_LENGTH
    return pd.Series(found, pairs.index).reindex(twins.index, fill_value=False)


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
    same = (twins["name_0"] == twins["name_1"]) & (twins["name_0"] != "")
    lane = _service_lanes(twins)
    # not squares either: the other pairs of a street and a lane of this name
    # parallel carriageways and unnamed service lanes are not squares
    beside = same & (high <= MAIN) & (low == LANE)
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
    place[twins.loc[lane | beside | carriageways | anonymous, "face"].to_numpy()] = (
        False
    )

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


def service_lanes(
    lines: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    names: pd.Series,
    importance: np.ndarray,
    cars: np.ndarray,
    cleabs: pd.Series | None,
    left,
    right,
) -> pd.arrays.ArrowExtensionArray:
    """The service lanes and their links to the main street, from the two island
    columns: struct {role, principale, cote, ecart}, NA for the other lines.

    principale is the cleabs of the nearest main street of the island, cote its
    side where the lane is, ecart the gap between them. cars are the lines open to
    cars, the only ones that may be a link."""
    lines = shapely.force_2d(lines)
    found = []
    for column, side in ((left, "gauche"), (right, "droite")):
        values = pa.array(column.array, ISLAND_TYPE)
        lane = pd.Series(values.field("type").to_pandas()).eq(SERVICE_LANE)
        lane = lane.fillna(False).to_numpy(bool)
        at = np.flatnonzero(lane & values.is_valid().to_numpy(False))
        table = pd.DataFrame({"line": at, "side": side})
        table["id"] = values.field("id").to_pandas().to_numpy()[at]
        table["ecart"] = values.field("ecart").to_pandas().to_numpy()[at]
        found.append(table)
    found = pd.concat(found, ignore_index=True).astype({"id": "int64"})
    low = importance[found["line"].to_numpy()] >= LANE
    lanes, mains = found[low].drop(columns="side"), found[~low]
    if not len(lanes):
        return pd.arrays.ArrowExtensionArray(pa.nulls(len(lines), LANE_TYPE))

    pairs = lanes.merge(mains[["line", "side", "id"]], on="id", suffixes=("", "_main"))
    middle = shapely.line_interpolate_point(
        lines[pairs["line"].to_numpy()], 0.5, normalized=True
    )
    pairs["far"] = shapely.distance(middle, lines[pairs["line_main"].to_numpy()])
    pairs = pairs.sort_values(["line", "far"], kind="stable")
    rows = pairs.drop_duplicates("line").assign(role=SERVICE_LANE)
    # the short ends of the lane that join the main street, seen as its side too
    short, near = lines[rows["line"].to_numpy()], lines[rows["line_main"].to_numpy()]
    gaps = [shapely.distance(shapely.get_point(short, end), near) for end in (0, -1)]
    size = shapely.length(short)
    ends = (size <= PARALLEL_DISTANCE) & (np.minimum(*gaps) < 1e-3)
    ends &= np.abs(gaps[0] - gaps[1]) > size / 2
    rows.loc[ends, "role"] = LINK

    # the links: an end on a lane, the other on a main street of the same island
    names = names.astype("string").fillna("").to_numpy(str)
    other = cars & (shapely.length(lines) <= PARALLEL_DISTANCE)
    other[found["line"].to_numpy()] = False
    links = np.flatnonzero(other)
    ends = pd.DataFrame(
        {
            "link": np.r_[links, links],
            "node": np.r_[source[links], target[links]],
            "opposite": np.r_[target[links], source[links]],
        }
    )

    def nodes(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        at = table["line"].to_numpy()
        both = pd.concat([table[columns]] * 2, ignore_index=True)
        return both.assign(node=np.r_[source[at], target[at]]).drop_duplicates()

    links = ends.merge(nodes(lanes, ["line", "id", "ecart"]), on="node")
    links = links.merge(
        nodes(mains, ["line", "side", "id"]),
        left_on=["opposite", "id"],
        right_on=["node", "id"],
        suffixes=("", "_main"),
    )
    # a link with another name is the end of the street that crosses the lane
    name = names[links["link"].to_numpy()]
    links = links[(name == "") | (name == names[links["line_main"].to_numpy()])]
    # several main streets may meet at the end of the link: first that of the lane
    main = rows.set_index("line")["line_main"].reindex(links["line"]).to_numpy()
    links["other"] = links["line_main"].to_numpy() != main
    links = links.drop(columns="line").rename(columns={"link": "line"})
    links = links.sort_values(["line", "other", "ecart", "line_main"], kind="stable")
    rows = pd.concat([rows, links.drop_duplicates("line").assign(role=LINK)])

    rows = rows.set_index("line")
    main = pd.Series(pd.NA, rows.index, dtype="Int64")
    if cleabs is not None:
        main[:] = cleabs.iloc[rows["line_main"].to_numpy()].astype("Int64").array
    rows = rows.assign(main=main).reindex(range(len(lines)))
    return pd.arrays.ArrowExtensionArray(
        pa.StructArray.from_arrays(
            [
                pa.array(rows["role"], pa.string(), from_pandas=True),
                pa.array(rows["main"], pa.int64(), from_pandas=True),
                pa.array(rows["side"], pa.string(), from_pandas=True),
                pa.array(rows["ecart"], pa.float64(), from_pandas=True),
            ],
            fields=list(LANE_TYPE),
            mask=pa.array(rows["role"].isna().to_numpy()),
        )
    )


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


def _importance(streets) -> np.ndarray:
    """Importance of the streets, 1 the highest, 6 when unknown: a service lane
    is found only with it"""
    values = pd.to_numeric(streets._column("importance"), errors="coerce")
    return values.fillna(6).to_numpy(float)


def island_columns(streets, obstacles: np.ndarray) -> list:
    """The columns of add_islands, in the order of the rows"""
    names = streets._column("nom_voie")
    used = streets.is_full_acces("vl").to_numpy(bool) | names.notna().to_numpy()
    rows = np.flatnonzero(used)
    direction = streets.data[streets.dir_vl]
    oneway = direction.notna()
    if streets.bidi is not None:
        oneway &= direction.ne(streets.bidi).fillna(False)
    # the streets of a housing estate do not make a square
    estate = names.str.match(ESTATE_NAME, case=False).fillna(False)
    public = streets.is_public_acces("vl").to_numpy(bool) & ~estate.to_numpy(bool)
    found = find_islands(
        streets.geometry.to_numpy()[rows],
        names.iloc[rows],
        _importance(streets)[rows],
        oneway.to_numpy(bool)[rows],
        public[rows],
        streets._level().eq(0).to_numpy(bool)[rows],
        obstacles,
    )
    # back to all the rows, NA for the other ways
    at = np.full(len(streets.data), -1)
    at[rows] = np.arange(len(rows))
    indices = pa.array(at, mask=at < 0)
    return [
        pd.arrays.ArrowExtensionArray(pa.array(column, ISLAND_TYPE).take(indices))
        for column in found
    ]


def add_islands(streets, obstacles: np.ndarray) -> None:
    """Add the columns of the islands and of the service lanes, see
    Streets.add_islands"""
    columns = island_columns(streets, obstacles)
    for name, column in zip(ISLAND_COLUMNS, columns, strict=True):
        streets.data[name] = column
    streets.data[LANE_COLUMN] = service_lanes(
        streets.geometry.to_numpy(),
        streets.data[streets.source].to_numpy("int64"),
        streets.data[streets.target].to_numpy("int64"),
        streets._column("nom_voie"),
        _importance(streets),
        streets.is_full_acces("vl").to_numpy(bool),
        streets.data.get("cleabs"),
        *(streets.data[name] for name in ISLAND_COLUMNS),
    )
