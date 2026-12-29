import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Polygon, box
from test_pipeline import SCHEMA, write_gpkg
from test_streets import make_data

from urbanstreets.facades import junction_setbacks, links
from urbanstreets.parser import BDTopoParser
from urbanstreets.streets import Streets
from urbanstreets.utils import street_names

STATE = "etat_de_l_objet"
LEVEL = "position_par_rapport_au_sol"


def layer(path, name, columns, geometries):
    gpd.GeoDataFrame(columns, geometry=geometries, crs=2154).to_file(path, layer=name)


def test_obstacles_keep_what_bounds_a_street(tmp_path):
    path = tmp_path / "bdtopo.gpkg"
    write_gpkg(path)
    house = Polygon([(0, 0, 5), (1, 0, 5), (1, 1, 5)])
    layer(
        path,
        "batiment",
        {
            "construction_legere": [False, True, False],
            STATE: ["En service", "En service", "En ruine"],
            "origine_du_batiment": ["Cadastre"] * 3,
            "precision_planimetrique": [1.5] * 3,
            "hauteur": [6.0] * 3,
        },
        [house] * 3,
    )
    line = LineString([(0, 0, 1), (9, 0, 1)])
    layer(
        path,
        "troncon_de_voie_ferree",
        {
            LEVEL: ["0", "0", "-1", "0"],
            "nature": ["Voie de service", "Tramway", "LGV", "Métro"],
            STATE: ["En service"] * 4,
        },
        [line] * 4,
    )
    layer(
        path,
        "surface_hydrographique",
        {LEVEL: ["0", "-1"], STATE: ["En service"] * 2},
        [house] * 2,
    )
    layer(path, "limite_terre_mer", {"type_de_limite": ["Limite"]}, [line])

    parser = BDTopoParser(str(path), SCHEMA)
    # the house is a small building, left out by default
    assert "batiment" not in parser.obstacles().type_obstacle.tolist()
    result = parser.obstacles(min_building_area=0)
    assert result.type_obstacle.tolist() == [
        "batiment",
        "troncon_de_voie_ferree",
        "surface_hydrographique",
        "limite_terre_mer",
    ]
    assert result.hauteur.iloc[0] == 6
    assert not result.has_z.any()
    assert result.crs == "EPSG:2154"
    assert len(parser.obstacles(bbox=box(100, 100, 200, 200).bounds)) == 0

    # the built layer alone, with the columns asked
    built = parser.buildings(min_area=0)
    assert built.columns.tolist() == [
        "type_obstacle",
        "origine_du_batiment",
        "precision_planimetrique",
        "hauteur",
        "geometry",
    ]
    assert built.type_obstacle.tolist() == ["batiment"]
    assert not built.has_z.any()
    bare = parser.buildings(min_area=0, columns=[])
    assert bare.columns.tolist() == ["type_obstacle", "geometry"]
    assert bare.crs == "EPSG:2154"
    assert len(parser.buildings()) == 0
    assert len(parser.buildings(bbox=box(100, 100, 200, 200).bounds)) == 0


def test_facade_rays_on_urban_streets_open_to_cars():
    data = make_data()
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    data["position_par_rapport_au_sol"] = [None, -1, 1, None, None, None]
    wall = gpd.GeoDataFrame(geometry=[box(-1, 5, 101, 8)], crs=2154, index=[7])

    rays = Streets(data).facade_rays(wall)

    # row 1 is a tunnel, row 2 a bridge, row 4 is closed to cars
    assert set(rays["arc"]) == set(data.index[[0, 3, 5]])
    first = rays[rays["arc"] == data.index[0]]
    left, right = first[first["side"] == 1], first[first["side"] == -1]
    assert len(left) == len(right) == 21
    assert left["distance"].round(6).eq(5).all()
    assert left["obstacle"].eq(7).all()
    assert right["distance"].isna().all()


def test_public_spaces_are_named_squares_with_a_real_outline(tmp_path):
    path = tmp_path / "bdtopo.gpkg"
    write_gpkg(path)
    layer(
        path,
        "zone_d_activite_ou_d_interet",
        {
            "nature": ["Espace public"] * 4,
            "toponyme": ["Place A", "place B", "Jardin C", "Place D"],
            STATE: ["En service"] * 4,
        },
        [box(0, 0, 20, 20), box(0, 0, 5, 5), box(0, 0, 20, 20), box(30, 0, 50, 20)],
    )
    parser = BDTopoParser.__new__(BDTopoParser)
    parser.path, parser.schema = path, SCHEMA

    places = parser.public_spaces()

    # the symbolic square of 25 m² too
    names = ["Place A", "place B", "Jardin C", "Place D"]
    assert places["toponyme"].tolist() == names
    assert places["type_espace"].tolist() == ["Place", "Place", "Parc", "Place"]
    places = parser.public_spaces(min_area=100)
    assert places["toponyme"].tolist() == ["Place A", "Jardin C", "Place D"]


def test_facade_rays_flag_squares_by_name_and_polygon():
    data = make_data()
    data["nom_voie"] = pd.array(
        ["Rue A", "Placette B", None, None, None, "Allée C"], dtype="string[pyarrow]"
    )
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    wall = gpd.GeoDataFrame(geometry=[box(-1, 5, 101, 8)], crs=2154)
    square = gpd.GeoDataFrame(geometry=[box(0, -20, 20, -3)], crs=2154)

    rays = Streets(data).facade_rays(wall, places=square)

    of = {row: rays[rays["arc"] == data.index[row]] for row in (0, 1, 5)}
    assert of[1]["place"].eq("nom").all()
    assert of[5]["place"].isna().all()
    # within 5 m of the square: the first 20 m and 4 m beyond it
    flagged = of[0][of[0]["place"].eq("polygone").fillna(False)]
    assert sorted(flagged["position"].unique()) == [0, 5, 10, 15, 20]


def test_a_square_not_open_to_all_is_a_housing_estate():
    data = make_data()
    data["nom_voie"] = pd.array(
        ["Square A", "Square B", "Place C", None, None, None], dtype="string[pyarrow]"
    )
    public = np.array([False, True, False, True, True, True])

    names = street_names(data, public)

    assert names.isna().tolist() == [True, False, False, True, True, True]


def test_a_cours_with_traffic_is_a_street():
    data = make_data()
    data["nom_voie"] = pd.array(
        ["Cours A", "Cours A", "Cours B", "Place C", "Cours D", None],
        dtype="string[pyarrow]",
    )
    data["importance"] = [3, 3, 5, 3, 5, 3]
    data["commune_gauche"] = "Ville"

    names = street_names(data)

    assert names.isna().tolist() == [True, True, False, False, False, True]
    # without the importance every cours is a square
    names = street_names(data.drop(columns="importance"))
    assert names.isna().tolist() == [False] * 5 + [True]


def test_add_facades_smooths_and_writes_linear_rules():
    data = make_data()
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    # a wall at 5 m, a facade at 3 m on a part, a single post at 2 m
    obstacles = gpd.GeoDataFrame(
        geometry=[box(-1, 5, 101, 8), box(39, 3, 61, 4), box(79, 2, 81, 2.5)],
        crs=2154,
    )
    streets = Streets(data)

    streets.add_facades(obstacles)

    row = streets.data.iloc[0]
    # node 1 is a dead end, node 2 joins three streets
    assert row["recul_debut"] == 0 and row["recul_fin"] == 5
    assert row["facade_gauche"] == 5 and pd.isna(row["facade_droite"])
    assert pd.isna(row["place"])
    rules = row["lineaire"]["facade_gauche"]
    assert [r["valeur"] for r in rules] == [5, 3, 5]
    np.testing.assert_allclose(
        [r["entre"] for r in rules], [[0, 0.375], [0.375, 0.625], [0.625, 1]]
    )
    assert row["lineaire"]["facade_droite"] is None
    # a second call keeps the other fields of lineaire
    square = gpd.GeoDataFrame(geometry=[box(-10, -20, 20, -3)], crs=2154)
    streets.add_facades(obstacles, places=square)
    row = streets.data.iloc[0]
    assert pd.isna(row["place"])
    assert [r["valeur"] for r in row["lineaire"]["place"]] == ["polygone"]
    assert [r["valeur"] for r in row["lineaire"]["facade_gauche"]] == [5, 3, 5]


def test_junction_setback_follows_the_widest_other_street():
    data = make_data()
    data["largeur_de_chaussee"] = [6.0, 8.0, None, None, None, None]
    streets = Streets(data)

    setbacks = junction_setbacks(streets, streets.geometry.length, 5.0)

    # node 2: street 0 (6 m), street 1 (8 m) and street 3
    assert setbacks["recul_fin"].iloc[0] == 9
    assert setbacks["recul_debut"].iloc[1] == 8
    assert setbacks["recul_debut"].iloc[0] == 0


def test_facades_quality_of_each_side():
    data = make_data()
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    wall = gpd.GeoDataFrame(
        {
            "type_obstacle": ["batiment"],
            "origine_du_batiment": ["Cadastre"],
            "precision_planimetrique": [3.0],
        },
        geometry=[box(-1, 5, 101, 8)],
        crs=2154,
    )
    streets = Streets(data)

    streets.add_facades(wall)

    row = streets.data.iloc[0]
    assert row["part_ouverte_gauche"] == 0 and row["part_ouverte_droite"] == 1
    assert row["obstacle_gauche"] == "Cadastre" and row["precision_gauche"] == 3
    assert pd.isna(row["obstacle_droite"]) and row["part_couverte"] == 0
    res = streets.right_of_way()
    assert res.loc[res["arc"] == data.index[0], "part_ouverte_droite"].eq(1).all()


def test_a_street_shorter_than_its_setbacks_is_measured_in_its_middle():
    data = make_data()
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    # both ends of street 1 are junctions, rays at 0 and 5 m fall in the setbacks
    data.loc[data.index[1], "geometry"] = LineString([(100, 0), (108, 0)])
    wall = gpd.GeoDataFrame(geometry=[box(99, 5, 109, 8)], crs=2154)
    streets = Streets(data)

    streets.add_facades(wall)

    row = streets.data.iloc[1]
    assert row["facade_gauche"] == 5 and row["part_ouverte_gauche"] == 0


def test_service_roads_hang_on_the_network_by_less_than_two_nodes():
    data = make_data()
    data[SCHEMA.urbain] = True
    data["acces_vl"] = data["acces_vl"].fillna(False) | True
    named = [True] * len(data)
    named[-1] = False
    data["nom_voie"] = ["rue" if x else None for x in named]
    data["importance"] = "5"
    streets = Streets(data)
    # the last street, alone among the candidates, on one or two other streets
    source, target = data[streets.source].iloc[-1], data[streets.target].iloc[-1]
    others = data.iloc[:-1]
    used = np.r_[others[streets.source].to_numpy(), others[streets.target].to_numpy()]
    expected = np.isin([source, target], used).sum() < 2

    assert streets.service_roads().tolist() == [False] * (len(data) - 1) + [expected]


def test_a_short_road_closed_to_cars_between_two_streets_is_measured():
    data = make_data()
    data[SCHEMA.urbain] = True
    data["nature"] = "Route à 1 chaussée"
    streets = Streets(data)
    source = data[streets.source]
    target = data[streets.target]
    closed = data.index == data.index[1]
    nodes = np.r_[source[~closed].to_numpy(), target[~closed].to_numpy()]
    joined = bool(source[closed].isin(nodes).all() and target[closed].isin(nodes).all())

    found = links(streets, pd.Series(~closed, index=data.index), longest=1000)

    assert found[closed].tolist() == [joined]
    assert not found[~closed].any()
