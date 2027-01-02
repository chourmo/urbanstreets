import logging

from . import inspection
from .filter import BDTopoFilter
from .ground import Ground
from .junctions import JunctionOptions
from .linematch import LineMatchOptions, StopRouteOptions
from .logs import LOGGER, report
from .options import BDTopoOptions, RightOfWayOptions
from .parser import BDTopoParser
from .schema import BDTopoRouteSchema
from .split import split_linear
from .streets import Streets

__all__ = [
    "BDTopoFilter",
    "BDTopoOptions",
    "BDTopoParser",
    "BDTopoRouteSchema",
    "Ground",
    "JunctionOptions",
    "LineMatchOptions",
    "RightOfWayOptions",
    "StopRouteOptions",
    "Streets",
    "inspection",
    "report",
    "split_linear",
]

# a library only adds a NullHandler: the application chooses where the log goes
logging.getLogger(LOGGER).addHandler(logging.NullHandler())
