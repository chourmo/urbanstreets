API reference
=============

.. currentmodule:: urbanstreets

Building a network
------------------

A network is built in two steps, from a BD TOPO geopackage: see
:doc:`tutorials/network` and :doc:`steps`.

.. autoclass:: BDTopoParser
   :members: to_parquet, restricted_geoms, no_access_geoms, obstacles,
      buildings, public_spaces

.. autoclass:: BDTopoFilter
   :members: to_parquet

.. autoclass:: BDTopoRouteSchema

All the options of both steps in one object, read from a TOML file or from a network
already computed:

.. autoclass:: BDTopoOptions
   :members: from_toml, from_file, to_toml, to_dict, parse, filter
   :inherited-members:

Bike paths and roads reserved to buses along a road become bike lanes and bus
lanes of the road (``kind="bus"``), see :doc:`steps`:

.. autoclass:: urbanstreets.bikepaths.BikePathOptions

.. autofunction:: urbanstreets.bikepaths.transfer_bike_paths

The two one way branches between a road and a roundabout become a two way arc,
see :doc:`steps`:

.. autoclass:: urbanstreets.roundabouts.RoundaboutOptions

.. autofunction:: urbanstreets.roundabouts.merge_roundabout_branches

The two carriageways of dual carriageway roads, the eyes and the one way roads
between two roundabouts move to their middle line, see :doc:`steps`:

.. autoclass:: urbanstreets.dualcarriageways.DualCarriagewayOptions

.. autofunction:: urbanstreets.dualcarriageways.merge_dual_carriageways

The trams that run along a street are described on it, see :doc:`steps`:

.. autoclass:: urbanstreets.tramways.TramwayOptions

The defaults of the thresholds that have the same meaning in several steps:

.. automodule:: urbanstreets.thresholds
   :members:

The tables of ``BDTopoFilter(..., inspect=True)``, to check the merging steps
on a map, see :doc:`steps`:

.. automodule:: urbanstreets.inspection
   :members: candidates, changes, table, summary

.. currentmodule:: urbanstreets

Filtering report
----------------

.. autofunction:: report

``LOGGER`` is ``"urbanstreets"``, the logger of the package; the parser and
the filter log to ``urbanstreets.parser`` and ``urbanstreets.filter``.

Using the network
-----------------

.. autoclass:: Streets
   :members:
   :exclude-members: source, target, acces_vl, acces_velo, acces_transit,
      acces_pieton, dir_vl, dir_velo, dir_transit, dir_pieton, vitesse_vl,
      urbain

.. autoclass:: RightOfWayOptions
   :members: from_toml, from_file, to_toml, to_dict, widths, make_ground
   :inherited-members:

.. autoclass:: JunctionOptions

.. autoclass:: LineMatchOptions

.. autoclass:: StopRouteOptions

.. autoclass:: Ground

Sub-arcs with simple values
---------------------------

.. autofunction:: split_linear

Files
-----

.. currentmodule:: urbanstreets.utils

.. autofunction:: from_geoparquet_safe

.. autofunction:: to_geoparquet_safe

.. currentmodule:: urbanstreets.provenance

.. autofunction:: parse_bdtopo_name

``urbanstreets.columns.COLUMNS`` documents the columns of the network, see
:doc:`columns`.
