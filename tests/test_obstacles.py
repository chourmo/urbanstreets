import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Polygon, box
from test_pipeline import SCHEMA, write_gpkg
from test_streets import make_data

from urbanstreets.facades import facade_distances, links, right_of_way_streets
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
            "cleabs": [f"TRONFERR{x:016d}" for x in range(4)],
            "nombre_de_voies": [1] * 4,
            "cpx_toponyme": [None] * 4,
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


def test_right_of_way_streets_are_urban_and_open_to_cars():
    data = make_data()
    data[SCHEMA.urbain] = data[SCHEMA.urbain].fillna(False) | True
    data[LEVEL] = [None, -1, 1, None, None, None]

    # row 1 is a tunnel, row 2 a bridge, row 4 is closed to cars
    flags = right_of_way_streets(Streets(data))

    assert np.flatnonzero(flags).tolist() == [0, 2, 3, 5]


def test_distance_to_the_facades_is_measured_in_the_middle():
    # a wall at 5 m on the left, closer near the ends only, and a post on the right
    walls = [box(-1, 5, 101, 8), box(0, 2, 28, 3), box(72, 2, 100, 3)]
    walls = gpd.GeoSeries([*walls, box(49, -4, 51, -3)], crs=2154)
    lines = [[(0, 0), (100, 0)], [(100, 0), (0, 0)], [(40, 0), (44, 0)]]
    # under a building
    lines = gpd.GeoSeries(
        [LineString(x) for x in [*lines, [(0, 6), (100, 6)]]],
        index=[7, 8, 9, 10],
        crs=2154,
    )

    found = facade_distances(lines, walls)

    # the rays that touch nothing do not count
    assert found.loc[7].tolist() == [5, 3]
    # the sides are those of the line
    assert found.loc[8].tolist() == [3, 5]
    # a street shorter than the step, open on the right
    assert found.loc[9, 1] == 5 and np.isnan(found.loc[9, -1])
    assert found.loc[10].isna().all()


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
