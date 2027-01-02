import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, box
from test_pipeline import SCHEMA, write_gpkg, zone, zones

from urbanstreets import BDTopoFilter, BDTopoParser, Streets

CLEABS = 9_000_000


def station(x, y, name, nature):
    return {
        "nature": nature,
        "nature_detaillee": None,
        "toponyme": name,
        "geometry": MultiPolygon([box(x - 2, y - 2, x + 2, y + 2)]),
    }


@pytest.fixture(scope="module")
def gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("rail") / "bdtopo.gpkg"
    write_gpkg(path)
    # (nature, tracks, level, points): the tram ends on a node of the roads
    rows = [
        ("Tramway", 2, "0", [(0, 0, 1), (300, 0, 1)]),
        ("Tramway", 2, "1", [(300, 0, 1), (500, 0, 1)]),
        ("Tramway", 1, "0", [(700, 0, 1), (500, 0, 1)]),
        ("LGV", 2, "0", [(0, 20, 1), (700, 20, 1)]),
        ("Voie de service", 1, "0", [(700, 20, 1), (900, 20, -1000)]),
        # a loop at the end of the tram
        ("Tramway", 1, "0", [(0, 0, 1), (-50, 30, 1), (-50, -30, 1), (0, 0, 1)]),
        ("Sans objet", 1, "0", [(0, 90, 1), (700, 90, 1)]),
    ]
    nature, tracks, level, points = zip(*rows, strict=True)
    gpd.GeoDataFrame(
        {
            "cleabs": [f"TRONFERR{CLEABS + i:016d}" for i in range(len(rows))],
            "nature": nature,
            "nombre_de_voies": tracks,
            "position_par_rapport_au_sol": level,
            "cpx_toponyme": [None, None, None, "Ligne A", None, None, None],
            "etat_de_l_objet": "En service",
        },
        geometry=[LineString(x) for x in points],
        crs=2154,
    ).to_file(path, layer=SCHEMA.rail_layer)
    zones(
        [
            # in the middle of the first arc, with the LGV at 20 m
            station(150, 3, "Port", "Station de tramway"),
            # 4 m from the node of two arcs
            station(504, 0, None, "Station de tramway"),
            station(400, 22, "Gare", "Gare voyageurs uniquement"),
            station(400, 300, "Loin", "Gare voyageurs uniquement"),
            # the zone of write_gpkg
            station(0, 0, None, "Port") | {"geometry": zone(480, 40, 700, 160)},
        ]
    ).to_file(path, layer=SCHEMA.station_layer)
    return path


@pytest.fixture(scope="module")
def network(gpkg, tmp_path_factory):
    path = tmp_path_factory.mktemp("rail") / "streets.parquet"
    BDTopoFilter(BDTopoParser(str(gpkg), SCHEMA), SCHEMA).to_parquet(path)
    return Streets.from_parquet(path)


def rails(data):
    res = data[data["nature"].eq("Ferroviaire").fillna(False)]
    return res.sort_values("cleabs", ignore_index=True)


def test_natures(network):
    data = rails(network.data)
    kinds = data["nature_detaillee"].value_counts().to_dict()
    # the tram is cut at its two stations and keeps its loop
    assert kinds == {"Tramway": 4, "LGV": 2, "Voie de service": 1}
    assert data["nom_voie"].dropna().unique().tolist() == ["Ligne A"]
    assert data["cleabs"].is_unique
    assert (data["source"] == data["target"]).sum() == 1


def test_never_merged_through_a_station(network):
    data = rails(network.data)
    tram = data[data["nature_detaillee"].eq("Tramway")]
    # 0-150, 150-500 through a change of level, 500-700, and the loop
    assert {150, 200, 350} <= set(tram.length.round())
    merged = tram[tram.length.round() == 350].iloc[0]
    assert {merged["gare_debut"], merged["gare_fin"]} == {"Port", "Station de tramway"}
    level = merged["lineaire"]["position_par_rapport_au_sol"]
    assert [x["valeur"] for x in level] == [1]
    lgv = data[data["nature_detaillee"].eq("LGV")]
    assert sorted(lgv.length.round()) == [300, 400]
    # the station is the same node on both sides
    ends = pd.concat([data["gare_debut"], data["gare_fin"]]).value_counts()
    assert ends.to_dict() == {"Port": 2, "Station de tramway": 2, "Gare": 2}


def test_gare_follows_the_geometry(network):
    data = rails(network.data)
    for column, end in (("gare_debut", 0), ("gare_fin", -1)):
        at = data[data[column].eq("Port").fillna(False)]
        points = shapely.get_point(at.geometry.to_numpy(), end)
        assert shapely.get_x(points).tolist() == [150] * len(at)


def test_railways_are_not_joined_to_roads(network):
    rail = network.railways()
    nodes = [
        set(network.data.loc[x, ["source", "target"]].to_numpy().ravel())
        for x in (rail, ~rail)
    ]
    assert not nodes[0] & nodes[1]


def test_streets_do_not_change(gpkg, network, tmp_path):
    path = tmp_path / "bdtopo.gpkg"
    write_gpkg(path)
    alone = BDTopoFilter(BDTopoParser(str(path), SCHEMA), SCHEMA).data
    data = network.data[~network.railways()]
    data = data.sort_values("cleabs", ignore_index=True)
    alone = alone.sort_values("cleabs", ignore_index=True)
    # the arcs without a cleabs of their own are only numbered otherwise
    assert (
        data["cleabs"]
        .where(data["cleabs"] > 0)
        .equals(alone["cleabs"].where(alone["cleabs"] > 0))
    )
    for column in alone.columns.drop(["geometry", "cleabs"]):
        assert data[column].astype(str).equals(alone[column].astype(str)), column
    assert data.geometry.geom_equals(alone.geometry).all()


def test_modes(network):
    kind = network.data["nature_detaillee"]
    rail = network.railways()
    tram = network.is_public_acces("tramway")
    assert tram.equals((rail & kind.eq("Tramway").fillna(False)).astype(bool))
    # the service tracks have no passengers
    assert network.is_public_acces("train").sum() == 2
    assert not (network.is_full_acces("bus") & rail).any()
    parts = ["bus", "train", "tramway", "metro", "funiculaire"]
    total = sum(network.is_full_acces(x).astype(int) for x in parts)
    assert total.eq(network.is_full_acces("tc").astype(int)).all()
    for mode in ("vl", "velo", "vae", "walk"):
        assert not (network.is_full_acces(mode) & rail).any()


def test_transit_times_and_graph(network):
    tram = network.is_public_acces("tramway")
    length = network.data["longueur"][tram].astype(float)
    time = network.time_for_mode("tramway")[tram].astype(float)
    np.testing.assert_allclose(time, length * 3.6 / 16)
    faster = network.transit_time(rail_speeds={"Tramway": 32})[tram].astype(float)
    np.testing.assert_allclose(faster, time / 2)

    graph = network.graph_for_mode("tramway")
    data = network.data[tram]
    port = data.loc[data["gare_fin"].eq("Port").fillna(False), "target"]
    port = pd.concat(
        [port, data.loc[data["gare_debut"].eq("Port").fillna(False), "source"]]
    ).iloc[0]
    reach = graph.shortest_distances(
        pd.MultiIndex.from_tuples([(port, x) for x in data["source"]])
    )
    assert np.isfinite(reach["cost"]).all()


def test_filter_components_keeps_the_railways(network):
    streets = Streets(network.data)
    before = streets.railways().sum()
    streets.filter_components()
    assert streets.railways().sum() == before


def test_cache_has_the_railways(gpkg, tmp_path):
    parser = BDTopoParser(str(gpkg), SCHEMA)
    parser.to_parquet(tmp_path)
    a = rails(BDTopoFilter(parser, SCHEMA).data)
    b = rails(BDTopoFilter(tmp_path, SCHEMA).data)
    assert a["gare_debut"].fillna("").tolist() == b["gare_debut"].fillna("").tolist()
    assert len(a) == len(b) == 7
