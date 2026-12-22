# Changelog

Changes of urbanstreets, by version. Versions are published on the
`https://prefix.dev/urbandev` conda channel. Changes that modify the network built
from a BD TOPO geopackage are marked **output**.

## 0.3.7 (2026-12-22)

- **output** Arcs without a commune on either side get the commune of the BD TOPO
  `commune` layer that contains their middle; the others keep no commune (on R93,
  arcs without a commune on the left side go from 3,975 to 809). The parser needs the
  `commune` layer.
- **output** Walk is closed on bretelles; bikes, which copy walk access, too, except
  with a bike lane.
- **output** Bikes are closed on stairs, except with a bike lane.
- Schema: `commune_layer`, `commune_code`, `no_access_pieton`, `no_access_velo` and
  `walk_max_speed` (90 km/h, as before); fixed prefix of `liens_vers_route_nommee`
  (`ROUTNOMM`, same ids).

## 0.3.6 (2026-12-22)

- An end to end test writes a small synthetic BD TOPO geopackage and runs it through
  `BDTopoParser`, `BDTopoFilter` and `Streets`, in the CI.
- This changelog.

## 0.3.5 (2026-12-22)

- **output** Open streets with a BD TOPO car speed of 0 (barrier, private road,
  restricted access…) are restricted (NA) for cars and transit, with the streets
  only reachable through them; walk and bike access are unchanged.
- **output** Streets with a car speed of 0 that are restricted or bus only get the
  raw speed of the BD TOPO rules (nature, importance, urban area, before the
  BD TOPO penalties) instead of 10 km/h.
- **output** Streets reserved to buses are open to transit (they were restricted).
- Walk travel time with the slope, as in Tobler's hiking function (slopes clipped
  to 25 %).
- Bike travel time with the slope and the curvature, as in the speed models of
  Flügel et al. (TØI, Oslo) (slopes clipped to 10 %, curvature to 1.5); new `"vae"`
  mode for electric bikes.
- The urban penalty of walk and bikes is a crossing penalty: half of it for each end
  of an urban street at a node of degree 3 or more, none inside zones free of cars
  (it was the whole penalty on every urban street).
- `df_for_mode(travel_time=True)` adds `reverse_travel_time`, against the geometry,
  used by `graph_for_mode` as reverse weights.

## 0.3.4 (2026-12-22)

- `Streets.strokes`: a stroke id for each arc, as in COINS (Tripathy et al., 2021).
  Arcs that continue each other at the nodes share an id; arcs are not merged.

## 0.3.3 (2026-12-22)

- `Streets` class, moved from the BRRoute notebook: reads the network written by
  `BDTopoFilter` with its attrs, and gives the streets, travel times and graph of
  each mode (`graph_for_mode` returns a pandasgraph `GeoPandasGraph`).
- pandasgraph 1.0.1 in the lock file.

## 0.3.2 (2026-12-22)

- Faster `drop_unnamed_deadends` and `drop_unnamed_loops` (same output; filter of a
  region from about 11 s to about 8 s).

## 0.3.1 (2026-12-22)

- **output** The same short bike lane names on both sides of an arc, with every
  direction suffix (merging reversed arcs left two spellings of the same value).
- Dead code and unused schema fields removed; fixed comments and docstrings.
- `[project].dependencies` aligned with the conda run-dependencies; `oldest`
  environment with the lower bounds, ruff, and their checks in the CI.
- pandasgraph 1.0.0 in the lock file.

## 0.3.0 (2026-12-21)

- Uses the pandasgraph 0.16 API (`PandasGraph.from_frame`, `merge_chains`); requires
  pandasgraph `>=0.16.0,<2` and stringhelpers `>=0.2.7,<0.3`.

## 0.2.1 (2026-12-21)

- Requires pandasgraph `>=0.10,<0.11` and stringhelpers `>=0.2.6`.

## 0.2.0 (2026-12-21)

- **output** Requires pandasgraph 0.8, whose topology no longer merges distinct
  points: node ids can differ where points were wrongly merged. Requires
  stringhelpers 0.2.5.
- Bounded internal dependencies.

## 0.1.10 (2026-12-07)

- **output** stringhelpers 0.2.2 unifies similar left and right street names instead
  of joining them with " / ".
- CI test workflow.

## 0.1.9 (2026-12-07)

- **output** Address bounds of reversed and merged arcs follow the digitizing
  direction on both sides.
- **output** Whole short dead-end branches of unnamed rural arcs are dropped, not only
  their last arc; a long track split in short arcs is kept.
- **output** Linear values stop at gaps when merging arcs.

## 0.1.8 (2026-12-07)

- Methods shared by the parser and the filter in `BDTopoData`; clearer errors in
  `schema_mask`; output folders created by `to_parquet`; README rewritten.
- Uses the public geopandas 1.2 API for GeoParquet files (same files); requires
  geopandas `>=1.2.0`.

## 0.1.7 (2026-12-07)

- The schema is no longer modified by the parser and the filter.
- **output** Restricted arcs get at least one lane, as they get a speed.
- `mask_to_na` keeps null lists.

## 0.1.6 (2026-12-07)

- **output** Fixed walk access of sentiers inside restricted and no-access zones:
  every sentier was closed.

## 0.1.5 (2026-12-07)

- The conda package declares its run dependencies.
- **output** Unnamed loops that cars can use and that are attached to another arc are
  kept (turning loops); unnamed loops without car access are dropped after merging
  too.

## 0.1.4 (2026-12-07)

- First version in this repository.
