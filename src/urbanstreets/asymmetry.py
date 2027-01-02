"""Right-of-way reduced where one side of a street is much wider than the other one:
private land taken for the street, see Streets.balance_right_of_way."""

import logging

import numpy as np
import pandas as pd

from urbanstreets.rightofway import _struct, side_minimum
from urbanstreets.segments import cut_parts, slopes
from urbanstreets.widths import (
    ESTIMATED,
    PLACE_ID,
    _add_step,
    _overlay,
    _set_widths,
    stored_states,
)

logger = logging.getLogger(__name__)

# differences of width under which nothing changes, and under which a side is at its
# minimum, and distance to the reach of the images where no limit was found, in metres
SAME, AT_MINIMUM, AT_REACH = 0.25, 0.3, 0.1


def _axes(streets, own: dict[int, np.ndarray]) -> pd.DataFrame:
    """Axis on which the two sides of each street are face to face: itself, or the
    median for both ways of a dual carriageway. ``key`` is the axis, ``low`` and
    ``high`` the positions of the street along it, in metres, and ``along`` whether
    the street goes in its direction"""
    data = streets.data
    names = ["id", "debut", "fin", "cote"]
    dual = _struct(data, "double_chaussee", names)
    low, high = (pd.to_numeric(dual[x]).to_numpy(float, na_value=0) for x in names[1:3])
    both = (own[1] != own[-1]) & dual["id"].notna().to_numpy(bool) & (high > low)
    forward = data[streets.dir_vl].eq(streets.forward).fillna(False).to_numpy(bool)
    right = dual["cote"].eq("droite").fillna(False).to_numpy(bool)
    row = np.arange(len(data))
    return pd.DataFrame(
        {
            "key": np.where(both, len(data) + pd.factorize(dual["id"])[0], row),
            "low": np.where(both, low, 0.0),
            "high": np.where(both, high, np.maximum(data.length.to_numpy(), 1e-9)),
            # the ways of a dual carriageway keep to the right of the median
            "along": ~both | (right == forward),
        }
    )


def _on_axes(parts: pd.DataFrame, axes: pd.DataFrame) -> pd.DataFrame:
    """The parts of the sides with their positions along the axes, and the ``face`` of
    the axis where they are"""
    axis = axes.iloc[parts["arc"].to_numpy(int)].reset_index(drop=True)
    along, low, high = (axis[x].to_numpy() for x in ("along", "low", "high"))
    size = high - low
    start, end = parts["start"].to_numpy(float), parts["end"].to_numpy(float)
    return parts.assign(
        key=axis["key"].to_numpy(),
        face=np.where(along, parts["side"], -parts["side"]),
        start=np.where(along, low + start * size, high - end * size),
        end=np.where(along, low + end * size, high - start * size),
        slope=slopes(parts) * np.where(along, 1, -1) / size,
    )


def _on_streets(parts: pd.DataFrame, axes: pd.DataFrame) -> pd.DataFrame:
    """The inverse of _on_axes, for parts without slope"""
    axis = axes.iloc[parts["arc"].to_numpy(int)]
    along, low, high = (axis[x].to_numpy() for x in ("along", "low", "high"))
    start, end = parts["start"].to_numpy(), parts["end"].to_numpy()
    return parts.assign(
        start=np.where(along, start - low, high - end) / (high - low),
        end=np.where(along, end - low, high - start) / (high - low),
    )


def balance_right_of_way(streets, options) -> None:
    """Reduce the sides much wider than the other one, options are RightOfWayOptions"""
    states = stored_states(streets)
    arc, side = states["arc"].to_numpy(int), states["side"].to_numpy(int)
    minimum = side_minimum(streets, **options.widths)
    # what is known on the side, however far
    far = options.widths | {"tram_beside": np.inf}
    edges = side_minimum(streets, beside=np.inf, **far)
    axes = _axes(streets, {x: own for x, (_, own) in minimum.items()})
    parts = states.assign(
        edge=np.where(side == 1, edges[1][0][arc], edges[-1][0][arc]),
        mini=np.where(side == 1, minimum[1][0][arc], minimum[-1][0][arc]),
    )
    parts = _on_axes(parts, axes)

    # each side with what is in front of it, cut where one of both changes
    other = parts.assign(face=-parts["face"])
    names = ["key", "face", "start", "end", "value", "slope", "edge", "mini"]
    free = parts["state"].eq(ESTIMATED).to_numpy(bool)
    if PLACE_ID in streets.data:
        free = free & streets.data[PLACE_ID].isna().to_numpy(bool)[arc]
    found = parts[free].merge(other[names], on=["key", "face"], suffixes=("", "_2"))
    start = np.maximum(found["start"], found["start_2"]).to_numpy()
    end = np.minimum(found["end"], found["end_2"]).to_numpy()
    front = found[[f"{x}_2" for x in names[2:]]].set_axis(names[2:], axis=1)
    kept = end - start > 1e-6
    start, end = start[kept], end[kept]
    found, front = (cut_parts(x[kept], start, end) for x in (found, front))

    # a lane beyond the right-of-way is not in it
    for part in (found, front):
        part["edge"] = part["edge"].where(part["edge"] <= part["value"], part["mini"])
    most = options.side_ratio * np.maximum(front["value"] - front["edge"], 0)
    most = found["edge"] + np.maximum(most, options.side_floor)
    # a side at its minimum is not known: nothing to compare with, but a side where no
    # limit was found either is too wide
    known = front["value"] > front["mini"] + AT_MINIMUM
    known |= found["value"] >= options.ground["reach"] - AT_REACH
    wide = known & (found["value"] > most + SAME)
    found = found.assign(value=most, slope=0.0)[wide]
    length = (found["end"] - found["start"]).sum()
    if len(found):
        new = _on_streets(found, axes)
        columns = ["arc", "side", "start", "end", "value", "slope"]
        states = _overlay(states, new[columns])
        _set_widths(streets, states)
    values = {"side_ratio": options.side_ratio, "side_floor": options.side_floor}
    _add_step(streets, "balance_right_of_way", None, values)
    logger.info("right of way: %.1f km of sides reduced", length / 1000)
