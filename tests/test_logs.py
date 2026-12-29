"""Logs of the parser and the filter, and the report file"""

import logging
import re

import pytest
from test_pipeline import SCHEMA, write_gpkg

import urbanstreets as us
from urbanstreets import BDTopoFilter, BDTopoParser

PARSER_STEPS = [
    "read",
    "fill_communes",
    "copy_vitesse",
    "fix_names",
    "empty_strings_to_na",
    "map_to_na",
    "set_topology",
    "BDTopoParser",
]
FILTER_STEPS = [
    "drop_unnamed_loops",
    "filter_components",
    "drop_unnamed_deadends",
    "fix_nature_velo",
    "fix_nature_accesvl",
    "split_nature_detaillee",
    "normalize_velo",
    "set_vl_acces",
    "fix_speed",
    "fix_lanes",
    "set_transit_acces",
    "set_walk_acces",
    "set_bike_acces",
    "unique_dir_for_no_acces",
    "bike_paths",
    "merge_arcs",
    "unique_cleabs",
    "BDTopoFilter",
]


# a DEBUG line: the empty values of one column
DETAIL = re.compile(r"map_to_na: \w+, \d+ values")


@pytest.fixture(scope="module")
def gpkg(tmp_path_factory):
    path = tmp_path_factory.mktemp("logs") / "bdtopo.gpkg"
    write_gpkg(path)
    return str(path)


def steps(records, name: str) -> list[str]:
    return [r.getMessage().split(":")[0] for r in records if r.name == name]


def test_steps_logged(gpkg, caplog):
    with caplog.at_level(logging.INFO, logger=us.LOGGER):
        parser = BDTopoParser(gpkg, SCHEMA)
        streets = BDTopoFilter(parser, SCHEMA)
    parsed = steps(caplog.records, "urbanstreets.parser")
    filtered = steps(caplog.records, "urbanstreets.filter")
    assert all(step in parsed for step in PARSER_STEPS)
    assert all(step in filtered for step in FILTER_STEPS)
    # the arcs left after the last drop are the arcs of the network
    last = [r.getMessage() for r in caplog.records if r.name == "urbanstreets.filter"]
    assert last[-1].startswith(f"BDTopoFilter: {len(streets.data)} arcs")
    assert all(r.levelno == logging.INFO for r in caplog.records)


def test_dropped_counts(gpkg, caplog):
    parser = BDTopoParser(gpkg, SCHEMA)
    with caplog.at_level(logging.INFO, logger=us.LOGGER):
        BDTopoFilter(parser, SCHEMA, merge_arcs=False)
    counts, added = {}, 0
    for record in caplog.records:
        message = record.getMessage()
        if " arcs dropped" in message:
            step = message.split(":")[0]
            counts[step] = counts.get(step, 0) + int(message.split()[1])
        if " arcs added" in message:
            added += int(message.split()[1])
            if "short bike paths" in message:
                short = message.split("; ")[1].split()[0]
                counts["short bike paths"] = int(short)
    left = int(caplog.records[-1].getMessage().split()[1])
    assert counts["bike_paths"] > 0
    assert len(parser.data) - sum(counts.values()) + added == left


def test_no_log_by_default(gpkg, capsys):
    # the library only adds a NullHandler: nothing is printed
    BDTopoFilter(BDTopoParser(gpkg, SCHEMA), SCHEMA)
    captured = capsys.readouterr()
    assert "arcs dropped" not in captured.out + captured.err
    handlers = logging.getLogger(us.LOGGER).handlers
    assert any(isinstance(h, logging.NullHandler) for h in handlers)


def test_report(gpkg, tmp_path):
    logger = logging.getLogger(us.LOGGER)
    level, handlers = logger.level, list(logger.handlers)
    path = tmp_path / "reports" / "report.log"
    with us.report(path) as written:
        BDTopoFilter(BDTopoParser(gpkg, SCHEMA), SCHEMA)
    assert written == path
    text = path.read_text(encoding="utf-8")
    assert "urbanstreets.parser read:" in text
    assert "urbanstreets.filter merge_arcs:" in text
    # the details of the DEBUG level are not written
    assert not DETAIL.search(text)
    # the logger is set back
    assert logger.level == level
    assert logger.handlers == handlers

    # append, with the details of the DEBUG level
    with us.report(path, level=logging.DEBUG, mode="a"):
        BDTopoParser(gpkg, SCHEMA)
    appended = path.read_text(encoding="utf-8")
    assert appended.startswith(text)
    assert appended.count("BDTopoParser:") == 2
    assert DETAIL.search(appended[len(text) :])
