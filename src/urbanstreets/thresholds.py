"""Default thresholds shared by the merging steps of the filter.

Each step has its own options class (BikePathOptions, RoundaboutOptions,
DualCarriagewayOptions), whose defaults come from these constants when the
threshold has the same meaning in several steps.
"""

PARALLEL_DISTANCE = 40.0
"""Maximum distance, in metres, between two ways that run side by side: a bike
path or a bus way and its road, the two branches of a roundabout, the two
carriageways of a road."""

LENGTH_RATIO = 1.25
"""Maximum ratio between the lengths of two ways merged into one."""

NODE_SNAP = 3.0
"""Two nodes of the same line closer than this distance, in metres, become
one."""

CUT_SNAP = 10.0
"""A line is not cut closer than this distance, in metres, to an existing node:
the node is used instead."""

MIN_LENGTH = 20.0
"""Minimum length, in metres, of a piece of way handled on its own: a paired
run, a departure, a short bridge, a short bike path left."""
