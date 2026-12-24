"""The code of the tutorials runs as written.

The ```python blocks of each page of ``docs/tutorials`` run one after the
other, in a folder with the synthetic geopackage of test_pipeline, named as a
geopackage of BD TOPO, and the network written from it.
"""

import re
import shutil
from pathlib import Path

import pytest
from test_pipeline import SCHEMA, write_gpkg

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
    return folder


def test_pages_found():
    assert [p.stem for p in PAGES] == ["network", "reading", "streets"]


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
