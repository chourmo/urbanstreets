# urbanstreets

Turn the roads of the French [BD TOPO®](https://geoservices.ign.fr/bdtopo) (IGN) into a street network in GeoParquet, ready for routing and analysis by car, bus, bike and walk.

The work is done in two steps:

1. `BDTopoParser` reads the `troncon_de_route` layer of a BD TOPO geopackage, cleans its values and builds the topology (`from` and `to` node ids). Arcs without a commune on either side get the commune of the `commune` layer that contains their middle. It saves the result, and the zones with restricted or no access, to a cache folder.
2. `BDTopoFilter` reads that cache and produces the network: it drops small components and unusable arcs, sets access and direction for each mode, and merges continuous arcs with the same attributes.

## Installation

The package is published on the `urbandev` channel of prefix.dev:

```bash
pixi add --channel https://prefix.dev/urbandev urbanstreets
```

## Usage

```python
from urbanstreets import BDTopoFilter, BDTopoParser, BDTopoRouteSchema

schema = BDTopoRouteSchema()

# 1. parse a BD TOPO geopackage into a cache folder (created if needed)
parser = BDTopoParser("BDT_3-5_GPKG_LAMB93_R93.gpkg", schema)
parser.to_parquet("cache")

# 2. filter the cached data into a street network
streets = BDTopoFilter("cache", schema)
streets.to_parquet("streets.parquet")
```

`streets.data` is a GeoDataFrame with one row per arc. Column names are given by the schema, and stored in the GeoDataFrame `attrs`:

- `from`, `to`: node ids;
- `acces_vehicule_leger`, `acces_transit`, `acces_velo`, `acces_pieton`: `True` if open, `False` if closed, NA if restricted; streets reserved to buses are open to transit;
- walk is closed on motorways, bretelles, ferries, bike paths and streets faster than 90 km/h, closed on paths inside no-access zones (quarries, military areas, ports…), and restricted with restricted car access (private roads…) and on paths inside restricted zones (cemeteries, hospitals, parks…); bikes have the access of walk, closed on stairs, and open on every street with a bike lane;
- `direction_vl`, `direction_tc`, `direction_velo`, `direction_pieton`: `True` for one way along the geometry, `False` against it, NA for both ways;
- `vitesse_moyenne_vl`, `length`, `nom_voie`, `nature`, `nature_detaillee`…;
- car speed: BD TOPO gives a speed of 0 to the streets that cars cannot use (barrier, private road, restricted access…). Open streets with a speed of 0, and the streets only reachable through them, are restricted for cars and transit, not for walk and bikes. Restricted and bus only streets get the raw speed of the BD TOPO rules (by nature, importance and urban area, before the BD TOPO penalties), and every street open to cars or buses has at least 10 km/h;
- values that change along a merged arc (number of lanes, width, bike lanes…) are lists with linear positions (`debut`, `fin`, from 0 to 1).

### Options

`BDTopoParser(path, schema, tolerance=0, rural=False, metadata=False)`:

- `tolerance`: maximum distance between two line ends to join them in the topology;
- `rural`: keep the non urban chemins, sentiers and escaliers without an address name;
- `metadata`: add dates, sources and acquisition columns.

`BDTopoFilter(path, schema, components=0, length=1000, merge_arcs=True)`:

- `components`: minimum number of nodes of a connected component to keep, `0` to keep only the largest one, `None` for no filter;
- `length`: unnamed rural dead ends (Chemin, Sentier, Route empierrée) shorter than this length are dropped, `None` for no filter;
- `merge_arcs`: merge continuous arcs with the same attributes.

### Using the network

`Streets` reads the file written by `BDTopoFilter`, with its `attrs`, and gives the streets, travel times and graph of each mode: `"vl"` (cars), `"velo"` (bikes), `"vae"` (electric bikes, on the streets of bikes), `"tc"` (transit) and `"walk"`:

```python
from urbanstreets import Streets

streets = Streets.from_parquet("streets.parquet")

# streets open to the mode, with a travel time in seconds
# travel_time and reverse_travel_time, along and against the geometry
walk = streets.df_for_mode("walk", travel_time=True)

# directed graph weighted by travel time: a pandasgraph GeoPandasGraph
graph = streets.graph_for_mode("vl")
```

- `restricted=True` keeps the streets with a restricted access (NA) too;
- travel times: car speed for cars, car speed or 20 km/h for transit; 5 km/h for walk and 15 km/h for bikes on the flat;
- walk speed changes with the slope as in the hiking function of Tobler (slopes clipped to 25 %); bike speed changes with the slope and the curvature (length / air distance - 1) as in the speed models of Flügel et al. (TØI, Oslo), for bicycles and electric bikes (slopes clipped to 10 %, curvature to 1.5); slopes come from the Z coordinates, so walk and bike times differ along and against the geometry;
- walk and bikes get a crossing penalty on urban streets: 1 second for each end at a node of degree 3 or more, so 2 seconds between two crossings; none inside zones free of cars, connected components of at least 10 urban streets closed to cars and open to walk (or to bikes, for bikes), at nodes without a street open to cars; bikes save 10 % on bike lanes;
- `add_azimuth`, `add_slope` (with Z coordinates) and `add_sinuosity` add geometry metrics;
- `components`, `filter_components`, `drop_self_loops` and `drop_deadend_loops` simplify the graph;
- `strokes` gives a stroke id to each arc, as in COINS (Tripathy et al., 2021): arcs that continue each other at the nodes, by the angle of their end segments, share an id; arcs are not merged;
- `match` matches other lines, such as transit lines, to the streets of a mode.

## Development

The project uses [pixi](https://pixi.sh):

```bash
pixi install
pixi run test
pixi run lint
```

The `oldest` environment has the oldest supported versions of Python and of the dependencies, also tested by the CI:

```bash
pixi run -e oldest pytest
```

`tests/test_pipeline.py` writes a small synthetic BD TOPO geopackage and runs it through the parser, the filter and `Streets`.

The `bdtopo` tests parse and filter a real BD TOPO geopackage, given by an environment variable. A whole region takes about 20 seconds:

```bash
URBANSTREETS_BDTOPO=/path/to/bdtopo.gpkg pixi run test-bdtopo
```

Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT
