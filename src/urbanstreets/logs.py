import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

# the logger of the package: urbanstreets.parser and urbanstreets.filter log the
# arcs dropped and the values changed by each step, at the INFO level
LOGGER = "urbanstreets"


@contextmanager
def report(
    path: str | Path, level: int = logging.INFO, mode: str = "w"
) -> Generator[Path]:
    """Write the log of urbanstreets to a text file, within a with block.

    with urbanstreets.report("report.log"):
        parser = BDTopoParser(gpkg, schema)
        streets = BDTopoFilter(parser, schema)

    Arguments:
        - path : the text file, its folder is created if needed
        - level : the lowest level written, INFO for the counts of each step,
          DEBUG for the details
        - mode : "w" to replace the file, "a" to append to it

    The logger level is lowered to level within the block, and set back after;
    other handlers of the logger (or of the root logger) may then get these
    messages too.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER)
    handler = logging.FileHandler(path, mode=mode, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    old_level = logger.level
    if logger.getEffectiveLevel() > level:
        logger.setLevel(level)
    logger.addHandler(handler)
    try:
        yield path
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(old_level)
