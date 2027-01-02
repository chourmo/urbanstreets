# urbanstreets

Turn the roads of the French [BD TOPO®](https://geoservices.ign.fr/bdtopo) (IGN) into a street network in GeoParquet, ready for routing and analysis by car, bus, bike and walk.

Documentation, with tutorials: <https://chourmo.github.io/urbanstreets/>

The work is done in two steps:

1. `BDTopoParser` reads the `troncon_de_route` layer of a BD TOPO geopackage, cleans its values and builds the topology (`source` and `target` node ids). Arcs without a commune on either side get the commune of the `commune` layer that contains their middle.
2. `BDTopoFilter` takes the parser and produces the network: it drops small components and unusable arcs, sets access and direction for each mode, and merges continuous arcs with the same attributes.

## Installation

The package is published on the `urbandev` channel of prefix.dev:

```bash
pixi add --channel https://prefix.dev/urbandev urbanstreets
```

## Usage

```python
from urbanstreets import BDTopoFilter, BDTopoParser, BDTopoRouteSchema

schema = BDTopoRouteSchema()

# 1. parse a BD TOPO geopackage
parser = BDTopoParser("BDT_3-5_GPKG_LAMB93_R93.gpkg", schema)

# 2. filter the parsed data into a street network
streets = BDTopoFilter(parser, schema)
streets.to_parquet("streets.parquet")
```

The parser can also save its result, and the zones with restricted or no access, to a cache folder (created if needed), and the filter read it: to look at the parsed data, or to filter again without the geopackage (about 150 MB of cache for the 10 GB geopackage of R93). The network is the same.

```python
parser.to_parquet("cache")
streets = BDTopoFilter("cache", schema)
```

### Filtering report

Each step of the parser and the filter logs the arcs it reads or drops and the values it changes, with the standard `logging` module, to the `urbanstreets` logger (`urbanstreets.parser`, `urbanstreets.filter`), at the INFO level; nothing is shown by default. `report` writes them to a text file:

```python
import urbanstreets as us

with us.report("report.log"):
    parser = BDTopoParser("BDT_3-5_GPKG_LAMB93_R93.gpkg", schema)
    streets = BDTopoFilter(parser, schema)
```

`report(path, level=logging.INFO, mode="w")`: `level=logging.DEBUG` adds the details by column, `mode="a"` appends to the file. On R93, the report gives for example:

```text
urbanstreets.parser read: 1098102 arcs of the 1587511 of the layer troncon_de_route (in service, without DFCI tracks, without the non urban paths without address name)
urbanstreets.filter drop_unnamed_deadends: 101891 arcs dropped in 83651 unnamed rural dead ends of at most 1000 m, 983769 left
urbanstreets.filter merge_arcs: 968571 arcs merged into 704794
```

In a notebook, `logging.basicConfig(level=logging.INFO)` shows them instead.

### Columns

`streets.data` is a GeoDataFrame with one row per arc. The columns keep the names of BD TOPO when they are readable enough, without accents:

| Columns | Content |
|---|---|
| `source`, `target`, `longueur`, `cleabs`, `troncons` | topology, length, and the BD TOPO arcs of each arc |
| `nom_voie`, `nature`, `nature_detaillee`, `importance`, `commune_*`, `adresse_*` | name, kind of street, commune and addresses of each side |
| `acces_vl`, `acces_tc`, `acces_velo`, `acces_pieton` | access of cars, buses, bikes and walk: `True` open, `False` closed, NA restricted |
| `direction_vl`, `direction_tc`, `direction_velo`, `direction_pieton` | `True` one way along the geometry, `False` against it, NA both ways |
| `vitesse_moyenne_vl`, `nombre_de_voies`, `largeur_de_chaussee`, `restriction`… | car speed, lanes, width, restrictions of size and weight |
| `amenagement_cyclable_*`, `voie_bus_*` | bike lane and bus lane of each side, with the bike paths and bus ways that ran along the road |
| `tramway_*` | tram along the road, on each side: number of tracks and distance to the axis |
| `double_chaussee` | section, side and offset of a carriageway moved to the middle line of its road |
| `lineaire` | details of the values that change along a merged arc |

`Streets` adds the distance to the facades, the squares (`place`, `ilot_*`) and the service lanes (`contre_allee`), see below.

For example, an arc of 200 m whose width is 7 m on its first half and 9 m on the second one:

```python
arc["largeur_de_chaussee"]  # 7.0, the first one of two equal lengths
arc["lineaire"]["largeur_de_chaussee"]
# [{"valeur": 7.0, "entre": [0.0, 0.5]}, {"valeur": 9.0, "entre": [0.5, 1.0]}]
```

All the columns are described in the [documentation](https://chourmo.github.io/urbanstreets/columns.html), and the changes made to the arcs in [the steps of the filter](https://chourmo.github.io/urbanstreets/steps.html).

### One line for each road

BD TOPO draws apart many things that belong to one road. `BDTopoFilter` brings them together:

- the bike paths and the roads reserved to buses along a road become lanes of the road (`bike_paths`, `bus_ways`);
- the one way entry and exit between a road and a roundabout become one two way arc (`roundabouts`); the roundabout itself keeps its shape;
- the two carriageways of a road with a central reservation move to their middle line, one arc for each direction (`dual_carriageways`);
- arcs that follow each other with the same access, directions, nature, name, commune and street id are merged (`merge_arcs`).

The [tutorial on roundabouts, squares and service lanes](https://chourmo.github.io/urbanstreets/tutorials/special.html) shows how to find them in the network.

### Provenance

The file carries the provenance block of [provenancehelpers](https://github.com/chourmo/provenancehelpers), in the `provenance` key of its Parquet metadata (read back in `df.attrs["provenance"]` by `from_geoparquet_safe`):

- `producer`: `urbanstreets`, its version and the version of the file format (`format_version`, `"0.7"`); `software`: the versions of urbanstreets, pandasgraph, geometryhelpers, stringhelpers and listandstruct; `created`: the time of the filter (UTC);
- `sources`: the name of the BD TOPO geopackage (`file`, never its folder), its `edition` date when the name follows the IGN naming (`BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg`), and `modified`, the last change of the `troncon_de_route` layer in the geopackage;
- `steps`: `parser` and `filter` with their time and parameters, `schema` being the fields of the schema that differ from the default `BDTopoRouteSchema()`; then the steps applied to the file afterwards, as `split_linear`.

```python
import provenancehelpers as ph

source = ph.read_provenance("streets.parquet")["sources"][0]
source["edition"]  # "2026-03-15"

from urbanstreets.provenance import parse_bdtopo_name

parse_bdtopo_name(source["file"])["zone"]  # "R93"
```

A parser cache written before 0.5 has no such block: `BDTopoFilter` warns, and the network does not name its source.

### Column documentation

Each column of the network is documented in the metadata of its Parquet field, in French: a description, and the unit (`longueur`, `vitesse_moyenne_vl`, `largeur_de_chaussee`) or the BD TOPO column when there is one (see `urbanstreets.columns.COLUMNS`).

```python
ph.read_columns("streets.parquet")["longueur"]
# {"description": "Longueur 2D de l'arc", "unit": "m"}
```

cataloghelpers shows them in the README of the dataset. The field metadata is lost when the file is rewritten through pandas or geopandas: write it with `to_geoparquet_safe(df, path, columns=COLUMNS)`.

### Reading the file

The rows of the file are sorted by the Hilbert distance of their geometry, in row groups of 50,000 arcs, with a GeoParquet 1.1 covering bbox: reads of an area skip most of the file, in geopandas and in GDAL (tested with GDAL 3.13; QGIS reads the file with its own GDAL version). `from_geoparquet_safe` reads the struct and list columns with pyarrow dtypes and the `attrs`, all the columns or some of them (the geometry is always read), in a bbox or not (files without a covering bbox, as those before 0.4.0, cannot be read by bbox):

```python
from urbanstreets import Streets
from urbanstreets.utils import from_geoparquet_safe

box = (887000, 6242000, 897000, 6252000)  # xmin, ymin, xmax, ymax in Lambert 93
df = from_geoparquet_safe(
    "streets.parquet", columns=["source", "target", "longueur"], bbox=box
)
streets = Streets.from_parquet("streets.parquet", bbox=box)
```

`gpd.read_parquet` needs `to_pandas_kwargs={"types_mapper": pd.ArrowDtype}` for the struct columns, and fails with `columns` (pandas cannot rebuild the dtype of the struct columns that are not read): use `from_geoparquet_safe`. On R93, the file is about 120 MB, read in about 0.6 s, and the arcs of a 10 km square in about 0.05 s.

### Sub-arcs with simple values

`split_linear` splits the arcs whose values change along them into sub-arcs with simple values, at every start and end of the rules of `lineaire`:

```python
from urbanstreets import split_linear
from urbanstreets.utils import from_geoparquet_safe

df = from_geoparquet_safe("streets.parquet")
simple = split_linear(df)
```

Each sub-arc gets the values of the rules that cover it, its part of the geometry (with Z) and its length; the address numbers and the BD TOPO arcs (`troncons`) are kept on the sub-arc that contains them, with positions along it; new nodes get ids after the largest node id; an `arc` column gives the index of the arc of each sub-arc, and `lineaire` is NA. `vitesse_moyenne_vl` and `cleabs` stay the values of the merged arc. The result works with `Streets`. On R93 (Provence-Alpes-Côte d'Azur), 703,852 arcs give 776,958 sub-arcs, in about a second.

`split_linear(df, troncons=True)` also splits at the ends of the BD TOPO arcs: one sub-arc for each BD TOPO arc, to join other data by `cleabs` (966,050 sub-arcs on R93, in about 3 seconds).

### Options

`BDTopoParser(path, schema, tolerance=0, rural=False, metadata=False)`:

- `tolerance`: maximum distance between two line ends to join them in the topology;
- `rural`: keep the non urban chemins, sentiers and escaliers without an address name;
- `metadata`: add dates, sources and acquisition columns.

`BDTopoFilter(path, schema, components=0, length=1000, merge_arcs=True, bike_paths=True, bus_ways=True, roundabouts=True, dual_carriageways=True, inspect=False)`, with `path` a `BDTopoParser` or its cache folder:

- `components`: minimum number of nodes of a connected component to keep, `0` to keep only the largest one, `None` for no filter;
- `length`: unnamed rural dead ends (Chemin, Sentier, Route empierrée) shorter than this length are dropped, `None` for no filter;
- `merge_arcs`: merge continuous arcs with the same attributes;
- `bike_paths`, `bus_ways`, `roundabouts`, `dual_carriageways`: the merging steps above, `False` to skip one, or a dict of its thresholds, such as `{"max_length": 50}`;
- `inspect`: keep the candidates of the merging steps, merged or refused, as tables to map.

### Using the network

`Streets` reads the file written by `BDTopoFilter`, with its `attrs`, and gives the streets, travel times and graph of each mode: `"vl"` (cars), `"velo"` (bikes), `"vae"` (electric bikes, on the streets of bikes), `"walk"` and `"tc"` (transit), made of `"bus"`, `"train"`, `"tramway"`, `"metro"` and `"funiculaire"`:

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
- travel times: car speed for cars, car speed or 20 km/h for transit; 5 km/h for walk and 15 km/h for bikes on the flat, changed by the slope, the crossings and, for bikes, the curve, the bike lanes and the pedestrian zones;
- `pedestrian_zones` and `strokes` give the pedestrian zone and the stroke of each street. Strokes are the lines of streets that continue each other, through roundabouts too, as in COINS (Tripathy et al., 2021);
- `add_azimuth`, `add_slope` (with Z coordinates) and `add_sinuosity` add geometry metrics;
- `components`, `filter_components`, `drop_self_loops` and `drop_deadend_loops` simplify the graph;
- `match` compares other lines to the streets of a mode, each street alone;
- `match_lines` gives the streets followed by lines, such as the traces of buses or trams, as a continuous way on the network. With the lines cut at their stops (`lines=` gives the line of each part), the way goes by the streets of each stop. The streets followed against their direction (`wrong_way`) and the gaps in the network (`gap`) are marked;
- `transit_usage` gives the use of each street and direction by transit: trips by day of the week at the most used place of the street, number of networks and of routes, from the lines of a GTFS. `matched=` takes the result of `match_lines`.

See the [tutorial](https://chourmo.github.io/urbanstreets/tutorials/streets.html).

### Facades, squares and right-of-way

`Streets` also measures the space between the buildings, on the urban streets open to cars, with the buildings, railways, water surfaces and squares of the same geopackage:

```python
obstacles = parser.obstacles()
places = parser.public_spaces()

# streets around a small island that is a square (ilot_gauche, ilot_droit) and
# service lanes with their main street (contre_allee)
streets.add_islands(obstacles)

# polygons of the carriageways ("mini"), and up to the facades of the streets
# ("maxi"), junctions ("carrefour") and squares ("place")
emprise = streets.right_of_way(places=places, obstacles=obstacles)

# lines of the facades, and their length, distance, height and continuity by side
lines = streets.facade_lines(obstacles, emprise)
metrics = streets.facade_metrics(lines, emprise)
```

`bbox=(xmin, ymin, xmax, ymax)` reads the obstacles and squares of an area only. The maximum goes up to the buildings: along detached houses, it includes private gardens. `add_right_of_way` keeps the widths of each side in the columns of the streets: with the blocks of the cadastre (`blocks=`), they stop at the private land. See the [tutorial](https://chourmo.github.io/urbanstreets/tutorials/facades.html).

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

The `bdtopo` tests parse and filter a real BD TOPO geopackage, given by an environment variable. A whole region takes about a minute:

```bash
URBANSTREETS_BDTOPO=/path/to/bdtopo.gpkg pixi run test-bdtopo
```

Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT
