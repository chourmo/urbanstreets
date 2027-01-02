"""The code of the tutorials runs as written.

The ```python blocks of each page of ``docs/tutorials`` run one after the
other, in a folder with the synthetic geopackage of test_pipeline, named as a
geopackage of BD TOPO, and the network written from it.
The ```py blocks, which need other packages and files, do not run.
"""

import re
import shutil
from pathlib import Path

import geopandas as gpd
import pytest
from test_pipeline import CRS, SCHEMA, line, write_gpkg, zone

from urbanstreets import BDTopoFilter, BDTopoParser

TUTORIALS = Path(__file__).parents[1] / "docs" / "tutorials"
BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
PAGES = sorted(p for p in TUTORIALS.glob("*.md") if p.name != "index.md")
GPKG = "BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg"


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("tutorials")
    write_gpkg(folder / GPKG)
    parser = BDTopoParser(str(folder / GPKG), SCHEMA)
    BDTopoFilter(parser, SCHEMA).to_parquet(folder / "streets.parquet")
    write_obstacles(folder / GPKG)
    return folder


def write_obstacles(path: Path) -> None:
    """Add buildings on both sides of the avenue and a square to the geopackage"""
    level, state = "position_par_rapport_au_sol", "etat_de_l_objet"
    house = {
        "construction_legere": False,
        "origine_du_batiment": "Cadastre",
        "precision_planimetrique": 1.5,
        "hauteur": 12.0,
    }
    rail = {level: "0", "nature": "Voie ferrée principale"}
    square = {
        "nature": "Espace public",
        "nature_detaillee": None,
        "toponyme": "Place du Marché",
    }
    # between the side streets, which leave the avenue every 100 m
    houses = [
        zone(x + shift, y, x + shift + 30, y + 10)
        for x in range(0, 400, 100)
        for shift in (15, 55)
        for y in (-20, 10)
    ]
    layers = {
        "batiment": [house | {"geometry": geometry} for geometry in houses],
        "troncon_de_voie_ferree": [
            rail
            | {
                "cleabs": f"TRONFERR{1:016d}",
                "nombre_de_voies": 1,
                "cpx_toponyme": None,
                "geometry": line([(0, 700, 0), (9, 709, 0)]),
            }
        ],
        "surface_hydrographique": [{level: "0", "geometry": zone(0, 800, 9, 809)}],
        "limite_terre_mer": [
            {"type_de_limite": "Limite", "geometry": zone(0, 900, 9, 909).boundary}
        ],
        "zone_d_activite_ou_d_interet": [square | {"geometry": zone(500, 0, 530, 30)}],
    }
    for name, rows in layers.items():
        data = gpd.GeoDataFrame(rows, crs=CRS).assign(**{state: "En service"})
        data.to_file(path, layer=name)


def test_pages_found():
    assert [p.stem for p in PAGES] == [
        "facades",
        "network",
        "reading",
        "special",
        "streets",
    ]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_tutorial(page, data, tmp_path, monkeypatch, capsys):
    for file in data.iterdir():
        shutil.copy(file, tmp_path)
    monkeypatch.chdir(tmp_path)
    blocks = BLOCK.findall(page.read_text(encoding="utf-8"))
    assert blocks
    namespace = {"__name__": f"tutorial_{page.stem}"}
    for i, code in enumerate(blocks, 1):
        exec(compile(code, f"{page.name}, block {i}", "exec"), namespace)
