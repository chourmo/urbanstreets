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

    The parser and the filter log the arcs they read or drop and the values
    they change, at the INFO level, to the ``urbanstreets`` logger; nothing is
    shown by default.

    Parameters
    ----------
    path : str or pathlib.Path
        The text file, its folder is created if needed.
    level : int, default logging.INFO
        Lowest level written: INFO for the counts of each step, DEBUG for the
        details by column.
    mode : str, default "w"
        ``"w"`` to replace the file, ``"a"`` to append to it.

    Yields
    ------
    pathlib.Path
        The file.

    Notes
    -----
    The logger level is lowered to ``level`` within the block, and set back
    after: other handlers of the logger, or of the root logger, may get these
    messages too.

    Examples
    --------
    >>> with report("report.log"):  # doctest: +SKIP
    ...     parser = BDTopoParser(gpkg, schema)
    ...     streets = BDTopoFilter(parser, schema)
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
