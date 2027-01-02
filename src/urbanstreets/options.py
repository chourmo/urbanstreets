"""Options of the whole chain in one object, read from a TOML file or from a network
already computed."""

import json
import logging
import tomllib
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Self

import provenancehelpers as ph

from urbanstreets.bikepaths import BikePathOptions
from urbanstreets.dualcarriageways import DualCarriagewayOptions
from urbanstreets.filter import BDTopoFilter
from urbanstreets.ground import Ground
from urbanstreets.junctions import JunctionOptions
from urbanstreets.parser import STATION_DISTANCE, BDTopoParser
from urbanstreets.provenance import schema_changes
from urbanstreets.rightofway import BESIDE, BIKE_WIDTHS, TRAM_WIDTH
from urbanstreets.roundabouts import RoundaboutOptions
from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.tramways import TramwayOptions

logger = logging.getLogger(__name__)

PARSER = ("tolerance", "rural", "metadata", "station_distance")
# merging steps of the filter, and the class of their thresholds
STEPS = {
    "bike_paths": BikePathOptions,
    "bus_ways": BikePathOptions,
    "roundabouts": RoundaboutOptions,
    "dual_carriageways": DualCarriagewayOptions,
    "tramways": TramwayOptions,
}
# thresholds of Ground, which also has data
GROUND = {
    x.name: None if x.default is MISSING else x.default
    for x in fields(Ground)
    if x.name not in ("images", "private")
}
WIDTHS = ("lane_width", "bike_widths", "bus_width", "tram_width", "tram_beside")


def _checked(name: str, values: Mapping, known) -> dict:
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(f"{name}: unknown options {', '.join(unknown)}")
    return dict(values)


def _made(name: str, value, kind: type):
    """An instance of a class of options, from one or from some of its values"""
    if isinstance(value, kind):
        return value
    return kind(**_checked(name, value, [x.name for x in fields(kind)]))


def _schema(value) -> BDTopoRouteSchema:
    if isinstance(value, BDTopoRouteSchema):
        return value
    default = BDTopoRouteSchema()
    value = _checked("schema", value, [x.name for x in fields(default)])
    # TOML and JSON only have lists
    for name, other in value.items():
        if isinstance(getattr(default, name), tuple):
            value[name] = tuple(other)
    return BDTopoRouteSchema(**value)


def _key(name: str) -> str:
    bare = name.isascii() and name.replace("_", "").isalnum()
    return name if bare else json.dumps(name, ensure_ascii=False)


def _to_toml(values: Mapping, table: str = "") -> str:
    """Text of a TOML file: the strings, numbers, booleans and lists of JSON are also
    those of TOML"""
    lines = [] if not table else ["", f"[{table}]"]
    for name, value in values.items():
        if not isinstance(value, Mapping):
            value = json.dumps(value, ensure_ascii=False)
            lines.append(f"{_key(name)} = {value}")
    for name, value in values.items():
        if isinstance(value, Mapping):
            inner = f"{table}.{_key(name)}" if table else _key(name)
            lines.append(_to_toml(value, inner))
    return "\n".join(lines)


class _Options:
    """What the options share: reading and writing them"""

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        """Options of a TOML file. What is not in it has its default value.

        Parameters
        ----------
        path : str or pathlib.Path
            The file.

        Raises
        ------
        ValueError
            If the file has an unknown option.
        """
        with open(path, "rb") as file:
            values = tomllib.load(file)
        return cls(**_checked(Path(path).name, values, [x.name for x in fields(cls)]))

    def to_toml(self, path: str | Path) -> None:
        """Write all the options in a TOML file, default values too, to change some of
        them.

        Parameters
        ----------
        path : str or pathlib.Path
            The file, replaced if there is one.
        """
        Path(path).write_text(_to_toml(self.to_dict()) + "\n", encoding="utf-8")

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        """Options that gave a network, read in the provenance of its Parquet file.

        The networks written before urbanstreets 0.22 only tell the options that were
        set: the other ones have the default value of this version, with a warning in
        the log.

        Parameters
        ----------
        path : str or pathlib.Path
            A file of BDTopoFilter.to_parquet or Streets.to_parquet.

        Raises
        ------
        ValueError
            If the file does not tell its options.
        """
        block = ph.read_provenance(path) or {}
        steps = {x["name"]: x["parameters"] for x in block.get("steps", [])}
        return cls._from_steps(steps, Path(path).name)


@dataclass(frozen=True)
class BDTopoOptions(_Options):
    """Options of BDTopoParser and BDTopoFilter.

    Parameters
    ----------
    tolerance, rural, metadata, station_distance
        See BDTopoParser.
    components, length : int or None
        See BDTopoFilter. False is None, which TOML does not have: no filter.
    merge_arcs
        See BDTopoFilter.
    bike_paths, bus_ways, roundabouts, dual_carriageways, tramways
        False to skip a step, True for its default thresholds, or some of its
        thresholds in a dict. They become BikePathOptions, RoundaboutOptions,
        DualCarriagewayOptions and TramwayOptions.
    schema : BDTopoRouteSchema or dict
        The schema, or the fields that differ from the default one.

    Examples
    --------
    >>> options = BDTopoOptions(length=500, roundabouts={"max_length": 50})
    >>> options.roundabouts.max_length, options.roundabouts.max_arcs
    (50, 20)

    In a TOML file, each step is a table::

        length = 500
        bus_ways = false

        [roundabouts]
        max_length = 50

    >>> options = BDTopoOptions.from_toml("options.toml")  # doctest: +SKIP
    >>> parser = options.parse("BDT_3-5_GPKG_....gpkg")  # doctest: +SKIP
    >>> network = options.filter(parser)  # doctest: +SKIP
    """

    tolerance: int = 0
    rural: bool = False
    metadata: bool = False
    station_distance: float = STATION_DISTANCE
    components: int | None = 0
    length: int | None = 1000
    merge_arcs: bool = True
    bike_paths: BikePathOptions | dict | bool = True
    bus_ways: BikePathOptions | dict | bool = True
    roundabouts: RoundaboutOptions | dict | bool = True
    dual_carriageways: DualCarriagewayOptions | dict | bool = True
    tramways: TramwayOptions | dict | bool = True
    schema: BDTopoRouteSchema | dict = field(default_factory=BDTopoRouteSchema)

    def __post_init__(self) -> None:
        # the dataclass is frozen
        for name in ("components", "length"):
            if getattr(self, name) is False:
                object.__setattr__(self, name, None)
        for name, kind in STEPS.items():
            value = getattr(self, name)
            if value is not False:
                value = _made(name, {} if value is True else value, kind)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "schema", _schema(self.schema))

    def to_dict(self) -> dict:
        """All the options as simple values, as in a TOML file. The schema only has the
        fields that differ from the default one."""
        res = {x.name: getattr(self, x.name) for x in fields(self)}
        for name in ("components", "length"):
            res[name] = False if res[name] is None else res[name]
        schema = schema_changes(res.pop("schema"))
        res = {x: asdict(y) if is_dataclass(y) else y for x, y in res.items()}
        return res | {"schema": schema}

    @classmethod
    def _from_steps(cls, steps: dict, name: str) -> Self:
        if "parser" not in steps or "filter" not in steps:
            raise ValueError(f"{name} does not tell the options of its network")
        known = {x.name for x in fields(cls)}
        values = {
            x: y for x, y in (steps["parser"] | steps["filter"]).items() if x in known
        }
        values["schema"] = {}
        for step in ("parser", "filter"):
            values["schema"] |= steps[step].get("schema", {})
        unknown = [x for x in STEPS if not _is_complete(values.get(x, True), STEPS[x])]
        if unknown:
            logger.warning(
                "%s does not tell all the thresholds of %s: default values",
                name,
                ", ".join(unknown),
            )
        return cls(**values)

    def parse(self, path: str | Path) -> BDTopoParser:
        """Read a BD TOPO geopackage, the first step, see BDTopoParser.

        Parameters
        ----------
        path : str or pathlib.Path
            The geopackage.

        Returns
        -------
        BDTopoParser
        """
        return BDTopoParser(
            str(path), self.schema, **{x: getattr(self, x) for x in PARSER}
        )

    def filter(
        self, parser: BDTopoParser | str | Path, inspect: bool = False
    ) -> BDTopoFilter:
        """Make the network, the second step, see BDTopoFilter.

        Parameters
        ----------
        parser : BDTopoParser, str or pathlib.Path
            The parser, or the folder of its cache.
        inspect : bool, default False
            Keep a table of each merging step.

        Returns
        -------
        BDTopoFilter
        """
        names = ("components", "length", "merge_arcs", *STEPS)
        values = {x: getattr(self, x) for x in names}
        return BDTopoFilter(parser, self.schema, inspect=inspect, **values)


def _is_complete(value, kind: type) -> bool:
    """Whether a step of a provenance tells all its thresholds"""
    return value is False or (
        isinstance(value, dict) and {x.name for x in fields(kind)} <= set(value)
    )


@dataclass(frozen=True)
class RightOfWayOptions(_Options):
    """Options of the right-of-way, the same ones for Streets.add_right_of_way,
    refine_right_of_way, balance_right_of_way and right_of_way.

    Parameters
    ----------
    gap, opening
        See Streets.right_of_way.
    lane_width : float, default 3
        Width of a lane of the streets without a carriageway width, in metres.
    bike_widths : dict
        Widths of the bike lanes by type, in metres: those of Piste (2), Bande (1.5),
        Mixte (2) and Voie verte (3) that change.
    bus_width, tram_width : float, default 3.5 and 3
        Width of a bus lane, and of each track of a tram, in metres.
    tram_beside : float, default 5
        Widest space between the carriageway and a tram beside it, in metres.
    side_ratio, side_floor : float, default 4 and 5
        See Streets.balance_right_of_way.
    junctions : JunctionOptions or dict
        The thresholds of the junctions, or those that change.
    ground : dict
        The thresholds of Ground that change, and the ``classes`` of the ground in the
        images, which have no default.

    Examples
    --------
    >>> options = RightOfWayOptions(tram_width=3.2, ground={"classes": [3, 5]})
    >>> options.bike_widths["Bande"], options.ground["reach"]
    (1.5, 25.0)
    >>> streets.add_right_of_way(obstacles, options=options)  # doctest: +SKIP
    >>> ground = options.make_ground(cover)  # doctest: +SKIP
    >>> streets.refine_right_of_way(ground, options=options)  # doctest: +SKIP
    """

    gap: float = 10.0
    opening: float = 50.0
    lane_width: float = 3.0
    bike_widths: dict = field(default_factory=dict)
    bus_width: float = 3.5
    tram_width: float = TRAM_WIDTH
    tram_beside: float = BESIDE
    side_ratio: float = 4.0
    side_floor: float = 5.0
    junctions: JunctionOptions | dict = field(default_factory=JunctionOptions)
    ground: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        bikes = _checked("bike_widths", self.bike_widths, BIKE_WIDTHS)
        ground = GROUND | _checked("ground", self.ground, GROUND)
        if ground["classes"] is not None:
            ground["classes"] = tuple(ground["classes"])
        junctions = _made("junctions", self.junctions, JunctionOptions)
        # the dataclass is frozen
        object.__setattr__(self, "bike_widths", BIKE_WIDTHS | bikes)
        object.__setattr__(self, "ground", ground)
        object.__setattr__(self, "junctions", junctions)

    @property
    def widths(self) -> dict:
        """Widths of the lanes, the arguments of rightofway.side_minimum."""
        return {x: getattr(self, x) for x in WIDTHS}

    def to_dict(self) -> dict:
        """All the options as simple values, as in a TOML file."""
        res = asdict(self)
        classes = res["ground"].pop("classes")
        if classes is not None:
            res["ground"]["classes"] = list(classes)
        return res

    @classmethod
    def _from_steps(cls, steps: dict, name: str) -> Self:
        values = steps.get("add_right_of_way", {})
        if "gap" not in values:
            raise ValueError(f"{name} does not tell the options of its right-of-way")
        refined = steps.get("refine_right_of_way", {})
        known = {x.name for x in fields(cls)}
        values = {x: y for x, y in values.items() if x in known}
        if "ground" in refined:
            values["ground"] = refined["ground"]
        return cls(**values)

    def make_ground(self, images, private=None) -> Ground:
        """Ground with these thresholds, from its images and its private land.

        Parameters
        ----------
        images, private
            See Ground.

        Returns
        -------
        Ground
        """
        if self.ground["classes"] is None:
            raise ValueError("ground needs the classes of the ground in the images")
        return Ground(images, private=private, **self.ground)


def chosen_options(
    options: RightOfWayOptions | None, junctions: JunctionOptions | None, **values
) -> RightOfWayOptions:
    """The options given to a method of Streets, or those made of its other
    arguments. Both together are refused"""
    if junctions is not None:
        values["junctions"] = junctions
    if values.get("bike_widths", {}) is None:
        del values["bike_widths"]
    other = RightOfWayOptions(**values)
    if options is None:
        return other
    if other != RightOfWayOptions():
        raise ValueError("options already has the other arguments")
    return options
