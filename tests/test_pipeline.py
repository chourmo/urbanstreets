"""End to end test: a small synthetic BDTopo geopackage through BDTopoParser,
BDTopoFilter and Streets.

The geopackage is written by the test, with the layers, columns and value formats
of BDTopo (troncon_de_route and the zone layers). Coordinates are in Lambert 93,
in metres from an origin, with Z.

                R              (o)
                :               H
                :               #
                F ============= G ----- J ----- K ~ ~ ~ T
                |               |       |      (o)
    M - - A --- B ----- C ----- D - X - E ------------------- V
          :                             :
          + . . . . . . . . . . . . . . +

    = pedestrian street, # stairs, : and ~ paths, (o) loops; 100 m between columns
    of nodes

- M-A: unnamed rural Route empierrée dead end, dropped by the filter
- A-B-C-D-E: avenue; B-C and C-D have the same attributes but another width,
  a bike lane on C-D, a height restriction on B-C and other address numbers:
  merged into one arc B-D
- B-F: one way bretelle, closed to walk and bikes; F-G: pedestrian street,
  closed to cars
- D-G: steep street, one way against the geometry, with a contraflow for bikes
  without marking: both ways for bikes
- E-J: bus lane, car speed 0; G-J: car speed 0, open in BDTopo, so restricted
  for cars, and J-K is a pocket behind it, restricted too
- G-H: stairs, closed to bikes, without commune; a closed unnamed loop at H, dropped
- K: unnamed turning loop, open to cars, kept, restricted as it is in the pocket;
  K-T: path in a port, no walk
- F-R: path in a cemetery, restricted walk
- A-E: bike path, below the avenue
- E-V: rural road at 80 km/h, open to walk and bikes
- V-Y: canal street, with a bike path 10 m on its right, joined in its middle by a
  path: the bike path becomes a lane of the street (a similar path between V and
  Y), the street is split where the path joins it
- D-X-E: the end of the avenue is in another commune: not merged at X
- dropped by the parser: an arc not in service, a DFCI track, a rural unnamed
  path; dropped by the filter: an isolated road, out of the commune layer
"""

import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import pytest
import shapely

from urbanstreets import (
    BDTopoFilter,
    BDTopoOptions,
    BDTopoParser,
    BDTopoRouteSchema,
    Streets,
    inspection,
    split_linear,
)
from urbanstreets.utils import from_geoparquet_safe, to_arrow, to_geoparquet_safe

SCHEMA = BDTopoRouteSchema()
S, T = SCHEMA.source, SCHEMA.target
CRS = "EPSG:2154"
X0, Y0 = 890_000, 6_250_000
TOLERANCE = 1e-6  # metres

# nodes (x, y, z), in metres from (X0, Y0)
NODES = {
    "M": (-200, 0, 10),
    "A": (0, 0, 10),
    "B": (100, 0, 10),
    "C": (200, 0, 10),
    "D": (300, 0, 10),
    "E": (400, 0, 10),
    "F": (100, 100, 10),
    "G": (300, 100, 20),
    "H": (300, 200, 40),
    "J": (400, 100, 20),
    "K": (500, 100, 20),
    "T": (650, 100, 20),
    "R": (100, 200, 10),
    "V": (700, 0, 10),
    "X": (350, 0, 10),
    "Y": (1000, 0, 10),
    "P": (2000, 0, 0),
    "Q": (2100, 0, 0),
}

AVENUE = {
    "importance": "3",
    "nombre_de_voies": 2,
    "largeur_de_chaussee": 7.0,
    "vitesse_moyenne_vl": 40,
    "nom_voie_ban_gauche": "Avenue de la Gare",
    "nom_voie_ban_droite": "Avenue de la Gare",
    "identifiant_voie_ban_gauche": "99001_0001",
    "identifiant_voie_ban_droite": "99001_0001",
    "liens_vers_route_nommee": "ROUTNOMM0000000000000001",
}
PATH = {
    "nature": "Sentier",
    "importance": "6",
    "nombre_de_voies": None,
    "largeur_de_chaussee": None,
    "vitesse_moyenne_vl": 0,
    "acces_vehicule_leger": "Physiquement impossible",
    "sens_de_circulation": "Sans objet",
}


def named(name: str, ban_id: str) -> dict:
    return {
        "nom_voie_ban_gauche": name,
        "nom_voie_ban_droite": name,
        "identifiant_voie_ban_gauche": ban_id,
        "identifiant_voie_ban_droite": ban_id,
    }


# arcs: (key, nodes or (x, y, z) points, BDTopo values different from the default)
ARCS = [
    ("dead_end", "MA", {"nature": "Route empierrée", "urbain": False}),
    ("avenue_ab", "AB", AVENUE),
    # a height restriction and address numbers on B-C, other numbers on C-D
    (
        "avenue_bc",
        "BC",
        AVENUE
        | {
            "restriction_de_hauteur": 3.5,
            "borne_debut_gauche": "1",
            "borne_fin_gauche": "9",
            "borne_debut_droite": "2",
            "borne_fin_droite": "10",
        },
    ),
    (
        "avenue_cd",
        "CD",
        AVENUE
        | {
            "largeur_de_chaussee": 9.0,
            "borne_debut_gauche": "11B",
            "borne_fin_gauche": "19",
            "amenagement_cyclable_droit": "Bande cyclable",
            "sens_amenagement_cyclable_droit": "Sens direct",
        },
    ),
    # no BDTopo speed: the collaborative speed is used
    (
        "avenue_de",
        "DX",
        AVENUE | {"vitesse_moyenne_vl": None, "vitesse_collaborative": 45},
    ),
    # the avenue in the next commune, with its own BAN street: not merged with
    # avenue_de
    (
        "next_commune",
        "XE",
        AVENUE
        | {
            "vitesse_moyenne_vl": None,
            "vitesse_collaborative": 45,
            "insee": "99003",
            "identifiant_voie_ban_gauche": "99003_0001",
            "identifiant_voie_ban_droite": "99003_0001",
        },
    ),
    (
        "one_way",
        "BF",
        named("Rue du Marché", "99001_0002")
        | {"nature": "Bretelle", "sens_de_circulation": "Sens direct"},
    ),
    (
        "pedestrian",
        "FG",
        named("Rue des Écoles", "99001_0003")
        | {"acces_vehicule_leger": "Physiquement impossible", "vitesse_moyenne_vl": 0},
    ),
    (
        "steep",
        "DG",
        named("Montée du Fort", "99001_0004")
        | {
            "sens_de_circulation": "Sens inverse",
            "nature_de_la_restriction": "Double sens cyclable non matérialisé",
        },
    ),
    (
        "bus_lane",
        "EJ",
        named("Boulevard des Bus", "99001_0005")
        | {
            "importance": "4",
            "acces_vehicule_leger": "Restreint aux ayants droit",
            "vitesse_moyenne_vl": 0,
            "reserve_aux_bus": "Double sens",
        },
    ),
    (
        "zero_speed",
        "GJ",
        named("Rue de l'Usine", "99001_0006") | {"vitesse_moyenne_vl": 0},
    ),
    ("pocket", "JK", named("Impasse de l'Usine", "99001_0007")),
    (
        "turning_loop",
        [(500, 100, 20), (550, 150, 20), (550, 50, 20), (500, 100, 20)],
        {"vitesse_moyenne_vl": 10},
    ),
    ("stairs", "GH", PATH | {"nature": "Escalier", "insee": None}),
    (
        "closed_loop",
        [(300, 200, 40), (350, 250, 40), (250, 250, 40), (300, 200, 40)],
        PATH,
    ),
    ("port_path", "KT", PATH | named("Sentier du Port", "99001_0008")),
    ("cemetery_path", "FR", PATH | named("Allée du Cimetière", "99001_0009")),
    (
        "bike_path",
        [(0, 0, 10), (0, -100, 10), (400, -100, 10), (400, 0, 10)],
        PATH | {"nature_de_la_restriction": "Piste cyclable"},
    ),
    ("isolated", "PQ", named("Route isolée", "99002_0001") | {"insee": None}),
    (
        "fast_road",
        "EV",
        named("Route de la Plage", "99001_0011")
        | {"urbain": False, "vitesse_moyenne_vl": 80},
    ),
    # a bike path along the canal street, joined by a path in its middle: the bike
    # path becomes a bike lane on the right of the street, the street is split
    # where the path joins it, and the path is extended to it
    ("canal", "VY", named("Rue du Canal", "99001_0012")),
    (
        "canal_bike_a",
        [(700, 0, 10), (710, -10, 10), (850, -10, 10)],
        PATH | {"nature_de_la_restriction": "Piste cyclable"},
    ),
    (
        "canal_bike_b",
        [(850, -10, 10), (990, -10, 10), (1000, 0, 10)],
        PATH | {"nature_de_la_restriction": "Piste cyclable"},
    ),
    (
        "canal_path",
        [(850, -10, 10), (850, -60, 10)],
        PATH | named("Allée du Canal", "99001_0013"),
    ),
    # dropped by the parser
    (
        "in_project",
        [(100, 0, 10), (100, -50, 10)],
        named("Rue Future", "99001_0010") | {"etat_de_l_objet": "En projet"},
    ),
    (
        "dfci",
        [(400, 0, 10), (400, -300, 10)],
        {"nature": "Chemin", "urbain": False, "piste_dfci": True},
    ),
    ("rural_path", [(-200, 0, 10), (-200, -300, 10)], PATH | {"urbain": False}),
]

DEFAULT = {
    "nature": "Route à 1 chaussée",
    "importance": "5",
    "position_par_rapport_au_sol": "0",
    "nombre_de_voies": 1,
    "largeur_de_chaussee": 4.0,
    "itineraire_vert": False,
    "urbain": True,
    "vitesse_moyenne_vl": 30,
    "acces_vehicule_leger": "Libre",
    "acces_pieton": None,
    "nature_de_la_restriction": None,
    "periode_de_fermeture": None,
    "restriction_de_hauteur": None,
    "restriction_de_poids_total": None,
    "restriction_de_poids_par_essieu": None,
    "restriction_de_largeur": None,
    "restriction_de_longueur": None,
    "matieres_dangereuses_interdites": False,
    "borne_debut_gauche": None,
    "borne_debut_droite": None,
    "borne_fin_gauche": None,
    "borne_fin_droite": None,
    "liens_vers_route_nommee": None,
    "liens_vers_itineraire_autre": None,
    "delestage": None,
    "nom_collaboratif_gauche": None,
    "nom_collaboratif_droite": None,
    "nom_voie_ban_gauche": None,
    "nom_voie_ban_droite": None,
    "identifiant_voie_ban_gauche": None,
    "identifiant_voie_ban_droite": None,
    "sens_amenagement_cyclable_gauche": None,
    "sens_amenagement_cyclable_droit": None,
    "amenagement_cyclable_gauche": None,
    "amenagement_cyclable_droit": None,
    "vitesse_collaborative": None,
    "sens_de_circulation": "Double sens",
    "reserve_aux_bus": None,
    "etat_de_l_objet": "En service",
    "piste_dfci": None,
}

# column types of BDTopo, for the columns that are not strings
INTEGERS = ["nombre_de_voies", "vitesse_moyenne_vl", "vitesse_collaborative"]
FLOATS = [
    "largeur_de_chaussee",
    "restriction_de_hauteur",
    "restriction_de_poids_total",
    "restriction_de_poids_par_essieu",
    "restriction_de_largeur",
    "restriction_de_longueur",
]
BOOLEANS = [
    "itineraire_vert",
    "urbain",
    "matieres_dangereuses_interdites",
    "delestage",
    "piste_dfci",
]


def cleabs(i: int) -> int:
    return 1000 + i


def line(points) -> shapely.LineString:
    if isinstance(points, str):
        points = [NODES[n] for n in points]
    return shapely.LineString([(X0 + x, Y0 + y, z) for x, y, z in points])


def zone(xmin, ymin, xmax, ymax) -> shapely.MultiPolygon:
    return shapely.MultiPolygon(
        [shapely.box(X0 + xmin, Y0 + ymin, X0 + xmax, Y0 + ymax)]
    )


def roads() -> gpd.GeoDataFrame:
    rows = []
    for i, (_, _, values) in enumerate(ARCS):
        row = DEFAULT | values
        insee = row.pop("insee", "99001")
        row["insee_commune_gauche"] = row["insee_commune_droite"] = insee
        row["cleabs"] = f"TRONROUT{cleabs(i):016d}"
        rows.append(row)

    df = pd.DataFrame(rows)
    df[INTEGERS] = df[INTEGERS].astype("Int32")
    df[FLOATS] = df[FLOATS].astype("Float64")
    df[BOOLEANS] = df[BOOLEANS].astype("boolean")
    strings = df.columns.difference(INTEGERS + FLOATS + BOOLEANS)
    df[strings] = df[strings].astype(object)
    gdf = gpd.GeoDataFrame(df, geometry=[line(a[1]) for a in ARCS], crs=CRS)
    return add_metadata(gdf)


def add_metadata(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The metadata columns of BDTopo, read by BDTopoParser(metadata=True), with
    the types of the geopackage: date and time, or date only. avenue_ab has no
    modification date and an appearance date."""
    n = len(df)
    first = np.array([a[0] for a in ARCS]) == "avenue_ab"
    df["fictif"] = False
    df["date_creation"] = pd.to_datetime(["2006-07-04 10:21:57.819"] * n)
    df["date_modification"] = pd.to_datetime(
        np.where(first, None, "2025-12-23 21:43:08.476")
    )
    # date only: a DATE field of the geopackage, written from date32 by pyarrow
    date = pd.ArrowDtype(pa.date32())
    df["date_d_apparition"] = pd.Series(
        pd.to_datetime(np.where(first, "2010-01-01", None)).date, dtype=date
    )
    df["date_de_confirmation"] = pd.Series([None] * n, dtype=date)
    df["date_de_mise_en_service"] = pd.Series([None] * n, dtype=date)
    df["sources"] = None
    df["methode_d_acquisition_planimetrique"] = "Photogrammétrie"
    df["precision_planimetrique"] = 2.5
    df["methode_d_acquisition_altimetrique"] = "Z corrigé"
    df["precision_altimetrique"] = 1.5
    df["source_voie_ban_gauche"] = "commune"
    df["source_voie_ban_droite"] = None
    return df


def zones(rows: list[dict]) -> gpd.GeoDataFrame:
    df = pd.DataFrame(rows).assign(etat_de_l_objet="En service")
    geometry = df.pop("geometry")
    return gpd.GeoDataFrame(df.astype(object), geometry=list(geometry), crs=CRS)


def write_gpkg(path: Path, changes: dict[str, dict] | None = None) -> None:
    """BD TOPO layers, with the values of changes for some arcs, by key"""
    route = roads()
    for key, values in (changes or {}).items():
        cle = f"TRONROUT{key_cleabs(key):016d}"
        for col, value in values.items():
            route.loc[route["cleabs"] == cle, col] = value
    layers = {
        SCHEMA.route_layer: route,
        "cimetiere": zones(
            [{"nature": "Militaire", "geometry": zone(50, 50, 150, 250)}]
        ),
        "zone_d_activite_ou_d_interet": zones(
            [
                # not a restricted nature
                {
                    "nature": "Mairie",
                    "nature_detaillee": None,
                    "geometry": zone(150, 150, 280, 280),
                }
            ]
        ),
        "equipement_de_transport": zones(
            [
                {
                    "nature": "Port",
                    "nature_detaillee": None,
                    "toponyme": None,
                    "geometry": zone(480, 40, 700, 160),
                }
            ]
        ),
        # too small: zones under 1 ha are not read
        "aerodrome": zones([{"nature": "Aérodrome", "geometry": zone(0, 0, 50, 50)}]),
        # without etat_de_l_objet, as in BDTopo; the isolated road is out of it
        SCHEMA.commune_layer: gpd.GeoDataFrame(
            {SCHEMA.commune_code: ["99001"]},
            geometry=[zone(-300, -400, 800, 400)],
            crs=CRS,
        ),
    }
    for layer, gdf in layers.items():
        # pyarrow writes the date32 columns as DATE fields, as in BD TOPO
        gdf.to_file(path, layer=layer, driver="GPKG", engine="pyogrio", use_arrow=True)


def arc(df: pd.DataFrame, key: str) -> pd.Series:
    """The row of an arc of ARCS, by the smallest cleabs of a merged arc"""
    i = [a[0] for a in ARCS].index(key)
    rows = df.loc[df["cleabs"] == cleabs(i)]
    assert len(rows) == 1, f"{key}: {len(rows)} rows"
    return rows.iloc[0]


def key_cleabs(key: str) -> int:
    return cleabs([a[0] for a in ARCS].index(key))


def kept(df: pd.DataFrame) -> set[str]:
    """Keys of the arcs of ARCS in df, a merged arc giving the key of its cleabs, a
    part without a cleabs of its own the one of its first BD TOPO arc"""
    keys = {cleabs(i): a[0] for i, a in enumerate(ARCS)}
    own = df["cleabs"].tolist()
    if min(own, default=0) < 0:
        lists = to_arrow(df[SCHEMA.troncons].array).to_pylist()
        own = [t[0]["cleabs"] if c < 0 else c for c, t in zip(own, lists, strict=True)]
    return {keys[c] for c in own}


def values(s: pd.Series) -> list:
    return [None if pd.isna(x) else x for x in s]


# ------------------------------------------------------------------------------------
# fixtures


@pytest.fixture(scope="module")
def cache(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("pipeline")
    gpkg = folder / "bdtopo.gpkg"
    write_gpkg(gpkg)
    BDTopoParser(str(gpkg), SCHEMA).to_parquet(folder / "cache")
    return folder / "cache"


@pytest.fixture(scope="module")
def bridge_cache(tmp_path_factory) -> Path:
    # the bike paths along the canal street on a bridge
    folder = tmp_path_factory.mktemp("bridge")
    gpkg = folder / "bdtopo.gpkg"
    level = {SCHEMA.position_sol: "1"}
    write_gpkg(gpkg, {"canal_bike_a": level, "canal_bike_b": level})
    BDTopoParser(str(gpkg), SCHEMA).to_parquet(folder / "cache")
    return folder / "cache"


@pytest.fixture(scope="module")
def dead_end_cache(tmp_path_factory) -> Path:
    # the path that joins the bike paths along the canal street is a dead end
    # street: its end is an entry, without a road path to the canal street close to
    # the bike paths; its other end is on the avenue
    folder = tmp_path_factory.mktemp("dead_end")
    gpkg = folder / "bdtopo.gpkg"
    street = {k: DEFAULT[k] for k in PATH} | {"nature": "Route à 1 chaussée"}
    street["acces_vehicule_leger"] = "Libre"
    street["sens_de_circulation"] = "Double sens"
    route = [(850, -10, 10), (850, -200, 10), (400, -200, 10), (400, 0, 10)]
    street["geometry"] = shapely.LineString([(X0 + x, Y0 + y, z) for x, y, z in route])
    write_gpkg(gpkg, {"canal_path": street})
    BDTopoParser(str(gpkg), SCHEMA).to_parquet(folder / "cache")
    return folder / "cache"


@pytest.fixture(scope="module")
def bus_cache(tmp_path_factory) -> Path:
    # the dedicated ways along the canal street are roads reserved to buses
    folder = tmp_path_factory.mktemp("bus")
    gpkg = folder / "bdtopo.gpkg"
    bus = {k: DEFAULT[k] for k in PATH} | {
        "acces_vehicule_leger": "Restreint aux ayants droit",
        "vitesse_moyenne_vl": 0,
        "reserve_aux_bus": "Double sens",
        "nature_de_la_restriction": None,
    }
    write_gpkg(gpkg, {"canal_bike_a": bus, "canal_bike_b": bus})
    BDTopoParser(str(gpkg), SCHEMA).to_parquet(folder / "cache")
    return folder / "cache"


@pytest.fixture(scope="module")
def departure_cache(tmp_path_factory) -> Path:
    # the second bike path along the canal street leaves it at x = 990 and goes
    # to the end of the path that joins it, 60 m from the street
    folder = tmp_path_factory.mktemp("departure")
    gpkg = folder / "bdtopo.gpkg"
    geom = line([(850, -10, 10), (990, -10, 10), (990, -60, 10), (850, -60, 10)])
    write_gpkg(gpkg, {"canal_bike_b": {"geometry": geom}})
    BDTopoParser(str(gpkg), SCHEMA).to_parquet(folder / "cache")
    return folder / "cache"


@pytest.fixture(scope="module")
def metadata_cache(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("metadata")
    gpkg = folder / "bdtopo.gpkg"
    write_gpkg(gpkg)
    BDTopoParser(str(gpkg), SCHEMA, metadata=True).to_parquet(folder / "cache")
    return folder / "cache"


@pytest.fixture(scope="module")
def parsed(cache) -> gpd.GeoDataFrame:
    return from_geoparquet_safe(cache / SCHEMA.parser_file, crs=None)


@pytest.fixture(scope="module")
def unmerged(cache) -> gpd.GeoDataFrame:
    return BDTopoFilter(cache, SCHEMA, merge_arcs=False).data


@pytest.fixture(scope="module")
def streets_file(cache, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("streets") / "streets.parquet"
    BDTopoFilter(cache, SCHEMA).to_parquet(path)
    return path


@pytest.fixture(scope="module")
def filtered(streets_file) -> gpd.GeoDataFrame:
    return from_geoparquet_safe(streets_file, crs=None)


@pytest.fixture(scope="module")
def streets(streets_file) -> Streets:
    return Streets.from_parquet(streets_file)


# ------------------------------------------------------------------------------------
# parser


def test_parser_filters(parsed):
    assert kept(parsed) == {a[0] for a in ARCS} - {"in_project", "dfci", "rural_path"}


def test_parser_values(parsed):
    assert parsed.crs == CRS
    assert parsed["cleabs"].min() == cleabs(0)
    avenue = arc(parsed, "avenue_ab")
    assert avenue[SCHEMA.nom_rue] == "Avenue de la Gare"
    assert list(avenue["liens_vers_route_nommee"]) == [1]
    assert arc(parsed, "avenue_de")[SCHEMA.vitesse_vl] == 45
    assert arc(parsed, "avenue_ab")[SCHEMA.acces_vl] == "Libre"
    # communes from the commune layer, when missing on both sides
    for col in ["commune_gauche", "commune_droite"]:
        assert arc(parsed, "stairs")[col] == "99001"
        assert pd.isna(arc(parsed, "isolated")[col])
    # same node ids at the ends of continuous arcs
    assert arc(parsed, "avenue_ab")[T] == arc(parsed, "avenue_bc")[S]


def test_zone_files(cache):
    restricted = from_geoparquet_safe(cache / SCHEMA.restricted_file, crs=None)
    no_access = from_geoparquet_safe(cache / SCHEMA.no_acces_file, crs=None)
    assert len(restricted) == 1
    assert len(no_access) == 1


# ------------------------------------------------------------------------------------
# filter, before the merge


def test_filter_drops(unmerged, parsed):
    assert kept(parsed) - kept(unmerged) == {
        "dead_end",
        "closed_loop",
        "isolated",
        "canal_bike_a",
        "canal_bike_b",
    }


def test_access(unmerged):
    def access(key: str) -> list:
        row = arc(unmerged, key)
        cols = [SCHEMA.acces_vl, SCHEMA.acces_transit, SCHEMA.acces_pieton]
        return values(row[cols])

    # car, transit, walk
    assert access("avenue_ab") == [True, True, True]
    assert access("pedestrian") == [False, False, True]
    assert access("one_way") == [True, True, False]  # bretelle
    assert access("fast_road") == [True, True, True]
    # a car speed of 0 restricts cars, and the streets behind, not walk
    assert access("zero_speed") == [None, None, True]
    assert access("pocket") == [None, None, True]
    assert access("bus_lane") == [False, True, True]
    assert access("bike_path") == [False, False, False]
    assert access("cemetery_path") == [False, False, None]
    assert access("port_path") == [False, False, False]

    assert arc(unmerged, "bike_path")[SCHEMA.acces_velo]
    assert arc(unmerged, "fast_road")[SCHEMA.acces_velo]
    assert not arc(unmerged, "one_way")[SCHEMA.acces_velo]
    assert not arc(unmerged, "stairs")[SCHEMA.acces_velo]
    assert arc(unmerged, "stairs")[SCHEMA.acces_pieton]
    # behind the street with a car speed of 0 too
    assert pd.isna(arc(unmerged, "turning_loop")[SCHEMA.acces_vl])


def test_directions(unmerged):
    assert arc(unmerged, "one_way")[SCHEMA.dir_vl]
    assert not arc(unmerged, "steep")[SCHEMA.dir_vl]
    # contraflow for bikes without marking
    assert pd.isna(arc(unmerged, "steep")[SCHEMA.dir_velo])
    assert arc(unmerged, "steep")[SCHEMA.nature_detaillee] == "Double sens"
    assert pd.isna(arc(unmerged, "avenue_ab")[SCHEMA.dir_vl])
    assert pd.isna(arc(unmerged, "one_way")[SCHEMA.dir_pieton])


def test_speeds(unmerged):
    def speed(key: str):
        return arc(unmerged, key)[SCHEMA.vitesse_vl]

    assert speed("avenue_ab") == 40
    assert speed("avenue_de") == 45
    # raw speeds of the BDTopo rules: urban roads of importance 5 and 4
    assert speed("zero_speed") == 40
    assert speed("bus_lane") == 45
    assert speed("pocket") == 30
    assert pd.isna(speed("pedestrian"))
    open_ = unmerged[SCHEMA.acces_transit].ne(False).fillna(True)
    assert (unmerged.loc[open_, SCHEMA.vitesse_vl] >= 10).all()


# ------------------------------------------------------------------------------------
# filter, merged arcs


def test_merge(filtered, unmerged):
    assert kept(filtered) == kept(unmerged) - {"avenue_cd"}
    merged = arc(filtered, "avenue_bc")
    assert len(filtered) == len(unmerged) - 1
    assert merged[SCHEMA.longueur] == pytest.approx(200)

    # one value for the arc: the longest one, the first one on equal lengths
    assert merged["largeur_de_chaussee"] == 7.0
    assert merged["nombre_de_voies"] == 2
    # bike lanes of each side: {type, sens}, sens True along the geometry
    assert merged["amenagement_cyclable_droit"] == {
        "type": "Bande",
        "sens": True,
        "decalage": None,
    }
    assert pd.isna(merged["amenagement_cyclable_gauche"])
    # the smallest restriction, Na without restriction
    assert merged[SCHEMA.restriction]["hauteur"] == 3.5
    assert merged[SCHEMA.restriction]["largeur"] is None
    assert pd.isna(arc(filtered, "avenue_ab")[SCHEMA.restriction])

    # the details of the values that change along the arc
    lineaire = merged[SCHEMA.lineaire]
    assert lineaire["largeur_de_chaussee"] == [
        {"valeur": 7.0, "entre": [0.0, 0.5]},
        {"valeur": 9.0, "entre": [0.5, 1.0]},
    ]
    assert lineaire["amenagement_cyclable_droit"] == [
        {
            "valeur": {"type": "Bande", "sens": True, "decalage": None},
            "entre": [0.5, 1.0],
        }
    ]
    hauteur = [r["valeur"]["hauteur"] for r in lineaire[SCHEMA.restriction]]
    assert hauteur == [3.5]
    assert lineaire[SCHEMA.restriction][0]["entre"] == [0.0, 0.5]
    # a value on the whole arc has no details
    assert lineaire["nombre_de_voies"] is None
    assert pd.isna(arc(filtered, "avenue_ab")[SCHEMA.lineaire])

    # address numbers of each numbered BDTopo arc, with their positions
    left = merged["adresse_gauche"]
    assert left["identifiant_voie_ban"] == "99001_0001"
    assert left["numeros"] == [
        {"debut": "1", "fin": "9", "entre": [0.0, 0.5]},
        {"debut": "11B", "fin": "19", "entre": [0.5, 1.0]},
    ]
    assert merged["adresse_droite"]["numeros"] == [
        {"debut": "2", "fin": "10", "entre": [0.0, 0.5]}
    ]
    assert arc(filtered, "avenue_ab")["adresse_gauche"]["numeros"] is None
    assert pd.isna(arc(filtered, "turning_loop")["adresse_gauche"])

    # BDTopo arcs of the arc, in order along it; NA for its own cleabs alone
    assert merged[SCHEMA.troncons] == [
        {"cleabs": key_cleabs("avenue_bc"), "entre": [0.0, 0.5]},
        {"cleabs": key_cleabs("avenue_cd"), "entre": [0.5, 1.0]},
    ]
    assert pd.isna(arc(filtered, "avenue_ab")[SCHEMA.troncons])
    # without a merge, only the part of a cut arc without a cleabs has troncons
    assert (unmerged[SCHEMA.troncons].notna() == unmerged["cleabs"].lt(0)).all()

    # not merged across communes
    assert {"avenue_de", "next_commune"} <= kept(filtered)
    assert arc(filtered, "next_commune")["commune_gauche"] == "99003"
    assert arc(filtered, "next_commune")["adresse_gauche"]["identifiant_voie_ban"] == (
        "99003_0001"
    )


def test_split_linear(filtered):
    split = split_linear(filtered)
    # the merged avenue B-D is split in two, every other arc is kept
    assert len(split) == len(filtered) + 1
    provenance = split.attrs.pop("provenance")
    assert split.attrs == {k: v for k, v in filtered.attrs.items() if k != "provenance"}
    steps = [s["name"] for s in provenance["steps"]]
    assert steps == ["parser", "filter", "split_linear"]
    assert len(filtered.attrs["provenance"]["steps"]) == 2
    assert split[SCHEMA.lineaire].isna().all()
    merged = arc(filtered, "avenue_bc").name
    parts = split.loc[split["arc"] == merged]
    assert len(parts) == 2
    bc, cd = parts.iloc[0], parts.iloc[1]
    assert bc[SCHEMA.longueur] == pytest.approx(100)
    assert cd[SCHEMA.longueur] == pytest.approx(100)
    assert parts.geometry.has_z.all()
    # simple values of each part
    assert (bc["largeur_de_chaussee"], cd["largeur_de_chaussee"]) == (7.0, 9.0)
    assert pd.isna(bc["amenagement_cyclable_droit"])
    assert cd["amenagement_cyclable_droit"] == {
        "type": "Bande",
        "sens": True,
        "decalage": None,
    }
    assert bc[SCHEMA.restriction]["hauteur"] == 3.5
    assert pd.isna(cd[SCHEMA.restriction])
    assert bc["nombre_de_voies"] == cd["nombre_de_voies"] == 2
    # address numbers on their part, with positions along it
    assert bc["adresse_gauche"]["numeros"] == [
        {"debut": "1", "fin": "9", "entre": [0.0, 1.0]}
    ]
    assert cd["adresse_gauche"]["numeros"] == [
        {"debut": "11B", "fin": "19", "entre": [0.0, 1.0]}
    ]
    assert cd["adresse_droite"]["numeros"] is None
    assert cd["adresse_droite"]["identifiant_voie_ban"] == "99001_0001"
    # each part keeps its BDTopo arcs
    assert bc[SCHEMA.troncons] == [
        {"cleabs": key_cleabs("avenue_bc"), "entre": [0.0, 1.0]}
    ]
    assert cd[SCHEMA.troncons] == [
        {"cleabs": key_cleabs("avenue_cd"), "entre": [0.0, 1.0]}
    ]
    # nodes: the ends of the merged arc, a new node between the parts
    whole = filtered.loc[merged]
    assert (bc[S], cd[T]) == (whole[S], whole[T])
    assert bc[T] == cd[S]
    assert bc[T] > max(filtered[S].max(), filtered[T].max())
    # the split network works for Streets
    graph = Streets(split).graph_for_mode("vl")
    assert graph is not None


def test_split_troncons(filtered):
    split = split_linear(filtered, troncons=True)
    # one sub-arc for each BDTopo arc
    lengths = filtered[SCHEMA.troncons].list.len().fillna(1)
    assert len(split) == lengths.sum()
    parts = split[SCHEMA.troncons].dropna()
    assert len(parts) and parts.list.len().eq(1).all()
    entre = parts.list[0].struct.field("entre")
    assert all(list(x) == [0.0, 1.0] for x in entre)
    assert split[SCHEMA.longueur].sum() == pytest.approx(
        filtered[SCHEMA.longueur].sum()
    )


def test_file_layout(streets_file, filtered):
    import json

    import pyarrow.parquet as pq

    geo = json.loads(pq.read_schema(streets_file).metadata[b"geo"])
    assert "covering" in geo["columns"]["geometry"]
    assert "bbox" not in filtered.columns
    # a subset of the columns of a file with struct columns
    sub = from_geoparquet_safe(streets_file, columns=[S, T, SCHEMA.longueur])
    assert list(sub.columns) == [S, T, SCHEMA.longueur, "geometry"]
    assert sub.attrs == filtered.attrs
    # the arcs of an area, for Streets too
    xmin, ymin, xmax, ymax = filtered.total_bounds
    box = (xmin, ymin, (xmin + xmax) / 2, ymax)
    area = from_geoparquet_safe(streets_file, bbox=box)
    assert 0 < len(area) < len(filtered)
    assert len(area) == len(filtered.cx[box[0] : box[2], box[1] : box[3]])
    assert len(Streets.from_parquet(streets_file, bbox=box).data) == len(area)


def test_provenance(filtered, parsed, streets_file):
    import provenancehelpers as ph

    prov = filtered.attrs["provenance"]
    assert ph.validate(prov) == []
    assert prov["producer"]["name"] == "urbanstreets"
    assert prov["producer"]["format_version"] == "0.11"
    software = prov["software"]
    assert set(software) >= {"urbanstreets", "pandasgraph", "geometryhelpers"}
    # the file name only, never its folder; the test name is not an IGN name
    (source,) = prov["sources"]
    assert source["file"] == "bdtopo.gpkg"
    assert "edition" not in source
    assert source["modified"] is not None
    parser, filter_ = prov["steps"]
    assert parser["name"] == "parser"
    assert parser["parameters"]["rural"] is False
    assert parser["parameters"]["schema"] == {}
    assert filter_["name"] == "filter"
    # all the thresholds
    default = BDTopoOptions().to_dict()
    parameters = filter_["parameters"]
    assert parameters == {x: default[x] for x in parameters}
    assert parameters["roundabouts"]["max_length"] == 100
    assert BDTopoOptions.from_file(streets_file) == BDTopoOptions()
    assert parsed.attrs["provenance"]["sources"] == prov["sources"]
    assert parsed.attrs["provenance"]["steps"] == [parser]
    # in the file: the provenance key of the Parquet metadata, read by
    # provenancehelpers, not in the attrs written by geopandas
    assert ph.read_provenance(streets_file) == prov
    import json

    import pyarrow.parquet as pq

    attrs = json.loads(pq.read_schema(streets_file).metadata[b"PANDAS_ATTRS"])
    assert "provenance" not in attrs
    columns = ph.read_columns(streets_file)
    assert columns["longueur"] == {"description": "Longueur 2D de l'arc", "unit": "m"}
    assert set(columns) == set(filtered.columns) | {"bbox"}


def endpoints(geometry: gpd.GeoSeries, index: int) -> np.ndarray:
    points = shapely.get_point(geometry.to_numpy(), index)
    return np.c_[shapely.get_x(points), shapely.get_y(points)]


def test_geometries(filtered, parsed):
    assert filtered.crs == CRS
    assert (filtered.geom_type == "LineString").all()
    assert filtered.geometry.is_valid.all()
    assert filtered.geometry.has_z.all()
    diff = filtered.geometry.length.to_numpy() - filtered[SCHEMA.longueur].to_numpy()
    assert (np.abs(diff) <= TOLERANCE).all()

    # the ends of the lines are at their nodes
    nodes = (
        pd.concat(
            [
                pd.DataFrame(endpoints(parsed.geometry, 0), columns=["x", "y"]).assign(
                    node=parsed[S].to_numpy()
                ),
                pd.DataFrame(endpoints(parsed.geometry, -1), columns=["x", "y"]).assign(
                    node=parsed[T].to_numpy()
                ),
            ]
        )
        .groupby("node")[["x", "y"]]
        .first()
    )
    ends = pd.concat(
        [
            pd.DataFrame(endpoints(filtered.geometry, 0), columns=["x", "y"]).assign(
                node=filtered[S].to_numpy()
            ),
            pd.DataFrame(endpoints(filtered.geometry, -1), columns=["x", "y"]).assign(
                node=filtered[T].to_numpy()
            ),
        ]
    )
    # every end of a node at the same place, the nodes of the parser not moved (new
    # nodes split a road where a path is reconnected)
    spread = ends.groupby("node")[["x", "y"]].agg(lambda x: x.max() - x.min())
    assert (spread.to_numpy() <= TOLERANCE).all()
    old = ends.loc[ends["node"].isin(nodes.index)]
    diff = old[["x", "y"]].to_numpy() - nodes.loc[old["node"]].to_numpy()
    assert (np.hypot(*diff.T) <= TOLERANCE).all()


# ------------------------------------------------------------------------------------
# Streets


@pytest.mark.parametrize("mode", ["vl", "tc", "walk", "velo", "vae"])
@pytest.mark.parametrize("restricted", [False, True])
def test_modes(streets, mode, restricted):
    df = streets.df_for_mode(mode, travel_time=True, restricted=restricted)
    assert len(df) > 0
    assert df["travel_time"].notna().all()
    assert df["reverse_travel_time"].notna().all()
    assert (df["travel_time"] > 0).all()
    graph = streets.graph_for_mode(mode, restricted=restricted)
    assert graph is not None


def test_mode_streets(streets):
    def keys(mode: str, restricted: bool = False) -> set[str]:
        df = streets.df_for_mode(mode, restricted=restricted)
        return kept(streets.data.loc[df.index])

    assert "bus_lane" not in keys("vl")
    assert "bus_lane" in keys("tc")
    assert "zero_speed" not in keys("vl")
    assert {"zero_speed", "pocket"} <= keys("vl", restricted=True)
    assert "bike_path" in keys("velo")
    assert "bike_path" not in keys("walk")
    assert "cemetery_path" not in keys("walk")
    assert "cemetery_path" in keys("walk", restricted=True)


def test_slope(streets):
    walk = streets.df_for_mode("walk", travel_time=True)
    steep = walk.loc[arc(streets.data, "steep").name]
    # uphill along the geometry, 10 % slope
    assert steep["travel_time"] > steep["reverse_travel_time"]


def test_strokes(streets):
    strokes = streets.strokes()
    data = streets.data
    assert len(strokes) == len(data)
    # the avenue is straight: one stroke
    avenue = [arc(data, k).name for k in ["avenue_ab", "avenue_bc", "avenue_de"]]
    assert strokes.loc[avenue].nunique() == 1


def test_cache_before_0_4(cache, parsed, tmp_path):
    # a cache of urbanstreets 0.3: from and to, BDTopo names of the car access
    # and communes
    old = parsed.rename(
        columns={
            S: "from",
            T: "to",
            "acces_vl": "acces_vehicule_leger",
            "commune_gauche": "insee_commune_gauche",
            "commune_droite": "insee_commune_droite",
        }
    )
    to_geoparquet_safe(old, tmp_path / SCHEMA.parser_file)
    for file in (SCHEMA.restricted_file, SCHEMA.no_acces_file):
        shutil.copy(cache / file, tmp_path / file)
    with pytest.raises(ValueError, match="before urbanstreets 0.4"):
        BDTopoFilter(tmp_path, SCHEMA)


def test_no_cache(tmp_path):
    with pytest.raises(FileNotFoundError, match="BDTopoParser"):
        BDTopoFilter(tmp_path, SCHEMA)


# ------------------------------------------------------------------------------------
# metadata columns


def test_parser_metadata(metadata_cache):
    df = from_geoparquet_safe(metadata_cache / SCHEMA.parser_file)
    assert set(SCHEMA.metadata_columns) <= set(df.columns)

    # dates without time, NA if missing
    row = arc(df, "avenue_ab")
    assert pd.isna(row["date_modification"])
    assert pd.Timestamp(row["date_d_apparition"]) == pd.Timestamp("2010-01-01")
    other = arc(df, "avenue_bc")
    assert pd.Timestamp(other["date_creation"]) == pd.Timestamp("2006-07-04")
    assert pd.Timestamp(other["date_modification"]) == pd.Timestamp("2025-12-23")
    assert pd.isna(other["date_d_apparition"])
    assert other["methode_d_acquisition_planimetrique"] == "Photogrammétrie"
    assert other["precision_altimetrique"] == 1.5


def test_filter_keeps_metadata_unmerged(metadata_cache):
    df = BDTopoFilter(metadata_cache, SCHEMA, merge_arcs=False).data
    assert set(SCHEMA.metadata_columns) <= set(df.columns)


# ------------------------------------------------------------------------------------
# paths and graphs


def test_filter_path_types(cache, unmerged):
    df = BDTopoFilter(str(cache), SCHEMA, merge_arcs=False).data
    assert len(df) == len(unmerged)
    with pytest.raises(TypeError):
        BDTopoFilter(1, SCHEMA)


def test_undirected_graph_and_degrees(streets):
    graph = streets.undirected_graph()
    assert isinstance(graph, pg.PandasGraph)

    degrees = streets.undirected_degrees()
    assert degrees.index.equals(streets.data.index)
    # the degree of a node: its number of arc ends
    data = streets.data
    ends = pd.concat([data[S], data[T]]).value_counts()
    assert degrees[f"{S}_degrees"].tolist() == data[S].map(ends).tolist()
    assert degrees[f"{T}_degrees"].tolist() == data[T].map(ends).tolist()


def test_times_cache_the_lengths(streets_file):
    for time in ["car_time", "transit_time", "walk_time", "bike_time"]:
        s = Streets.from_parquet(streets_file)
        s.length = None
        assert getattr(s, time)().notna().any()
        assert s.length == "longueur"

    s = Streets.from_parquet(streets_file)
    s.length = None
    assert isinstance(s.undirected_graph(), pg.PandasGraph)
    assert s.length == "longueur"


# ------------------------------------------------------------------------------------
# bike paths along a road


def rows(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """The rows made of an arc of ARCS, or of a part of it cut by a merging step"""
    own = df["cleabs"] == key_cleabs(key)
    part = df["cleabs"].lt(0) & df[SCHEMA.troncons].map(
        lambda x: key_cleabs(key) in {t["cleabs"] for t in x}, na_action="ignore"
    ).eq(True)
    return df.loc[own | part]


def test_bike_paths(unmerged):
    # the bike path along the canal street is dropped, the one below the avenue
    # (a 100 m detour) is kept
    assert rows(unmerged, "canal_bike_a").empty
    assert rows(unmerged, "canal_bike_b").empty
    assert len(rows(unmerged, "bike_path")) == 1
    # the street is split where the path joins it, both parts get the lane on the
    # right, both ways, 10 m from the street
    canal = rows(unmerged, "canal").sort_values(SCHEMA.source)
    assert len(canal) == 2
    assert (
        values(canal["amenagement_cyclable_droit"])
        == [{"type": "Piste", "sens": None, "decalage": 10.0}] * 2
    )
    assert canal["amenagement_cyclable_gauche"].isna().all()
    assert canal[SCHEMA.dir_velo].isna().all()
    split = set(canal[S]) & set(canal[T])
    assert len(split) == 1
    lengths = sorted(canal.geometry.length.round(6))
    assert lengths == [150.0, 150.0]
    assert canal.geometry.has_z.all()
    # the path is extended to the split node
    path = rows(unmerged, "canal_path").iloc[0]
    assert split <= {path[S], path[T]}
    end = shapely.get_coordinates(path.geometry)
    assert [X0 + 850, Y0] in end.tolist()


def test_bike_paths_merged(filtered):
    # the split parts are not merged again: the path joins them
    canal = rows(filtered, "canal")
    assert len(canal) == 2
    assert (canal[SCHEMA.longueur] == 150).all()
    # equal lengths: the first one keeps the cleabs, the other gets a number
    assert canal["cleabs"].tolist() == [key_cleabs("canal"), -1]
    assert pd.isna(canal[SCHEMA.troncons].iloc[0])
    whole = [{"cleabs": key_cleabs("canal"), "entre": [0.0, 1.0]}]
    assert canal[SCHEMA.troncons].iloc[1] == whole


def test_bike_paths_off(cache):
    df = BDTopoFilter(cache, SCHEMA, merge_arcs=False, bike_paths=False).data
    assert len(rows(df, "canal_bike_a")) == 1
    assert len(rows(df, "canal")) == 1
    assert rows(df, "canal")["amenagement_cyclable_droit"].isna().all()


def test_bike_paths_options(cache):
    # the bike path is 10 m from the street: refused under 5 m
    df = BDTopoFilter(
        cache, SCHEMA, merge_arcs=False, bike_paths={"max_distance": 5}
    ).data
    assert len(rows(df, "canal_bike_a")) == 1
    assert len(rows(df, "canal")) == 1


def test_bike_paths_few_lanes(cache):
    # the bike path runs along less than the whole street: no lane, so the path
    # gets no lane on half of its length and is refused
    df = BDTopoFilter(cache, SCHEMA, merge_arcs=False, bike_paths={"cover": 1.0}).data
    assert len(rows(df, "canal_bike_a")) == 1
    assert len(rows(df, "canal")) == 1
    options = {"cover": 1.0, "path_cover": 0.0}
    df = BDTopoFilter(cache, SCHEMA, merge_arcs=False, bike_paths=options).data
    assert rows(df, "canal_bike_a").empty


def test_bike_paths_other_level(bridge_cache):
    # the street is on another level than the bike paths over 300 m: refused, unless
    # level_length is longer
    df = BDTopoFilter(bridge_cache, SCHEMA, merge_arcs=False).data
    assert len(rows(df, "canal_bike_a")) == 1
    assert len(rows(df, "canal")) == 1
    options = {"level_length": 400}
    df = BDTopoFilter(bridge_cache, SCHEMA, merge_arcs=False, bike_paths=options).data
    assert rows(df, "canal_bike_a").empty


def test_bike_paths_skip(dead_end_cache):
    # each bike path alone has no road path: transferred with its neighbour, past
    # the entry of the dead end street, on the second pass only
    df = BDTopoFilter(dead_end_cache, SCHEMA, merge_arcs=False).data
    assert rows(df, "canal_bike_a").empty
    assert rows(df, "canal_bike_b").empty
    options = {"skip": 0, "facing": False}
    df = BDTopoFilter(dead_end_cache, SCHEMA, merge_arcs=False, bike_paths=options)
    assert len(rows(df.data, "canal_bike_a")) == 1
    assert len(rows(df.data, "canal_bike_b")) == 1


def test_bike_paths_without_snap(cache):
    # no connectors and no free end joined: the bike paths along the canal end on
    # its nodes, and are still dropped
    df = BDTopoFilter(cache, SCHEMA, merge_arcs=False, bike_paths={"snap": 0}).data
    assert rows(df, "canal_bike_a").empty
    assert len(rows(df, "canal")) == 2


def test_bus_ways(bus_cache):
    # the bus ways along the canal street become a bus lane on its right, both
    # ways, 10 m from the street; not with bus_ways=False
    df = BDTopoFilter(bus_cache, SCHEMA, merge_arcs=False).data
    assert rows(df, "canal_bike_a").empty
    assert rows(df, "canal_bike_b").empty
    canal = rows(df, "canal")
    assert len(canal) == 2
    assert (
        values(canal["voie_bus_droit"])
        == [{"type": "Bus", "sens": None, "decalage": 10.0}] * 2
    )
    assert canal["voie_bus_gauche"].isna().all()
    assert canal["amenagement_cyclable_droit"].isna().all()
    df = BDTopoFilter(bus_cache, SCHEMA, merge_arcs=False, bus_ways=False).data
    assert len(rows(df, "canal_bike_a")) == 1
    assert rows(df, "canal")["voie_bus_droit"].isna().all()


def test_inspection(bus_cache):
    # the tables of the steps, without changing the network
    plain = BDTopoFilter(bus_cache, SCHEMA, merge_arcs=False)
    assert plain.inspection is None
    topo = BDTopoFilter(bus_cache, SCHEMA, merge_arcs=False, inspect=True)
    pd.testing.assert_frame_equal(topo.data, plain.data)
    steps = ["bike_paths", "bus_ways", "roundabouts", "dual_carriageways"]
    steps.append("roundabouts_2")
    assert set(topo.inspection) == set(steps) | {f"{s}_nouveau" for s in steps}
    bus = topo.inspection["bus_ways"]
    merged = bus.loc[bus["statut"] == "fusionne", "cleabs"]
    assert str(key_cleabs("canal_bike_a")) in set(merged)
    # one row per cleabs, in each table
    assert all(t["cleabs"].is_unique for t in topo.inspection.values())
    assert (bus["etape"] == "bus_ways").all()
    assert bus.crs == topo.data.crs
    assert inspection.summary(topo.inspection)["nombre"].sum() == sum(
        len(topo.inspection[s]) for s in steps
    )


def test_bus_lane_type(bus_cache):
    # the type of the bus lanes is a string, as the type of the bike lanes
    df = BDTopoFilter(bus_cache, SCHEMA).data
    for col in ["voie_bus_droit", "amenagement_cyclable_droit"]:
        assert pa.array(df[col]).type.field("type").type == pa.string()


def test_partial_transfer(departure_cache):
    # the bike path that leaves the street is cut 40 m from it: the part along
    # the street is transferred with the first bike path, the rest is joined to
    # the end of the street
    df = BDTopoFilter(departure_cache, SCHEMA, merge_arcs=False).data
    assert rows(df, "canal_bike_a").empty
    canal = rows(df, "canal")
    assert len(canal) == 2
    assert all(v["type"] == "Piste" for v in canal["amenagement_cyclable_droit"])
    left = rows(df, "canal_bike_b")
    assert len(left) == 1
    end = shapely.get_coordinates(left.geometry.iloc[0])
    assert [X0 + 1000, Y0] in end.tolist()
    assert [X0 + 990, Y0 - 40] in end.round(6).tolist()
    # without the cut, the bike paths are not transferred
    options = {"departure_length": 0, "facing": False}
    df = BDTopoFilter(departure_cache, SCHEMA, merge_arcs=False, bike_paths=options)
    assert len(rows(df.data, "canal_bike_a")) == 1
    assert rows(df.data, "canal")["amenagement_cyclable_droit"].isna().all()


def test_bus_lane_on_open_road(tmp_path):
    # a one way street open to cars with buses against it: a bus lane on the arc
    gpkg = tmp_path / "bdtopo.gpkg"
    changes = {"sens_de_circulation": "Sens inverse", "reserve_aux_bus": "Sens direct"}
    write_gpkg(gpkg, {"avenue_ab": changes})
    BDTopoParser(str(gpkg), SCHEMA).to_parquet(tmp_path / "cache")
    df = BDTopoFilter(tmp_path / "cache", SCHEMA, merge_arcs=False).data
    row = df.loc[df["cleabs"] == key_cleabs("avenue_ab")].iloc[0]
    assert row[SCHEMA.acces_vl] and row[SCHEMA.acces_transit]
    assert row[SCHEMA.dir_vl] == False  # noqa: E712
    assert pd.isna(row[SCHEMA.dir_transit])
    assert row["voie_bus_droit"]["type"] == "Bus"
