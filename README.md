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
urbanstreets.filter drop_unnamed_deadends: 101578 arcs dropped in 83367 unnamed rural dead ends of at most 1000 m, 984422 left
urbanstreets.filter merge_arcs: 984422 arcs merged into 740148
```

In a notebook, `logging.basicConfig(level=logging.INFO)` shows them instead.

`streets.data` is a GeoDataFrame with one row per arc. Column names are given by the schema, and stored in the GeoDataFrame `attrs`. Column names are those of BD TOPO when they are readable enough, without accents.

### Columns

- `source`, `target`: node ids;
- `acces_vl`, `acces_tc`, `acces_velo`, `acces_pieton`: `True` if open, `False` if closed, NA if restricted; streets reserved to buses are open to transit;
- walk is closed on motorways, bretelles, ferries, bike paths and streets faster than 90 km/h, closed on paths inside no-access zones (quarries, military areas, ports…), and restricted with restricted car access (private roads…) and on paths inside restricted zones (cemeteries, hospitals, parks…); bikes have the access of walk, closed on stairs, and open on every street with a bike lane;
- `direction_vl`, `direction_tc`, `direction_velo`, `direction_pieton`: `True` for one way along the geometry, `False` against it, NA for both ways; bikes go both ways on one way streets with a contraflow bike lane, marked or not;
- `vitesse_moyenne_vl`: car speed in km/h. BD TOPO gives a speed of 0 to the streets that cars cannot use (barrier, private road, restricted access…). Open streets with a speed of 0, and the streets only reachable through them, are restricted for cars and transit, not for walk and bikes. Restricted and bus only streets get the raw speed of the BD TOPO rules (by nature, importance and urban area, before the BD TOPO penalties), and every street open to cars or buses has at least 10 km/h. On a merged arc, the mean speed weighted by the travel time;
- `longueur` (metres, 2D), `nom_voie`, `nature`, `nature_detaillee`, `importance` (the smallest of a merged arc), `cleabs` (the smallest of a merged arc, an id of the arc);
- `troncons`: the BD TOPO arcs of the arc, in order along it, `{cleabs, entre: [debut, fin]}`: the `cleabs` of each BD TOPO arc and its positions along the arc (one item `[0, 1]` on an arc that is not merged);
- `commune_gauche`, `commune_droite`: INSEE code of the commune on each side;
- values that may change along a merged arc, one column each, easy to filter: `position_par_rapport_au_sol`, `nombre_de_voies`, `largeur_de_chaussee`, `periode_de_fermeture` (the value on the longest length of the arc) and the booleans `itineraire_vert`, `urbain`, `matieres_dangereuses_interdites`, `delestage`, `type_autoroutier`, `chaussee_separee`, `voie_centrale_banalisee`, `peage`, `gue`, `controle` (`True` if true on a part of the arc);
- `amenagement_cyclable_gauche`, `amenagement_cyclable_droit`: the bike lane of each side of the geometry, NA without lane, else `{type, sens, decalage}`: `type` is `Piste`, `Bande`, `Mixte` (shared with pedestrians), `Voie verte` or `Rampe`, `sens` is `True` along the geometry, `False` against it, NA both ways (the direction of BD TOPO, relative to the geometry), `decalage` the distance in metres of a bike path moved to the road (NA for the lanes of BD TOPO); the lane of the longest length of the arc. Bike paths that run along a road become a lane of the road, on their side, both ways, which opens one way streets both ways to bikes, as bike paths along them often give a contraflow (`bike_paths=True`, see the steps of the filter in the documentation); the other streets that are bike paths themselves have a lane on one side, both ways. On streets that are not one way for cars, lanes are made coherent with traffic on the right: the left lane goes against the geometry, the right lane along it;
- `voie_bus_gauche`, `voie_bus_droit`: the bus lane of each side of the geometry, NA without lane, else `{type, sens, decalage}` as the bike lanes: the roads reserved to buses (closed to cars) that run along a road become a bus lane of the road, on their side, in their direction (`bus_ways=True`);
- `double_chaussee`: NA for an ordinary road, else `{id, debut, fin, cote, decalage}`. The two carriageways of a road with a central reservation are moved to their middle line, as two one way arcs of opposite directions on the same geometry, each one cut at the nodes of its own side (`dual_carriageways=True`); the eyes (a road split around an island) and the pairs of one way roads between two roundabouts too. `id` is the section of dual carriageway, the same for both directions, `debut` and `fin` the positions of the arc along the middle line (metres), `cote` the side of the carriageway (`droite` for the one that runs along the middle line, `gauche` for the other) and `decalage` its distance to the middle line (metres). Group by `id` to draw one road, or keep both directions apart for routing;
- `restriction`: the restrictions of size and weight, NA without restriction, else `{hauteur, poids_total, poids_par_essieu, largeur, longueur}`, each one the smallest along the arc, NA if absent;
- `lineaire`: the details of the values that change along the arc, NA if none changes. One field for each column above, for `restriction` and for the bike lanes, NA if its value does not change, else a list of rules `{valeur, entre: [debut, fin]}`: the value between two positions along the geometry, from 0 to 1 (fractions of the 2D length), sorted, without overlap; a part without rule has no value;
- `adresse_gauche`, `adresse_droite`: the addresses of each side, NA without them, else `{identifiant_voie_ban, numeros}`: the BAN street id, and the numbers of each numbered BD TOPO arc, `{debut, fin, entre: [debut, fin]}`: the numbers (strings, as `"12"` or `"1B"`) at the start and at the end of the BD TOPO arc, along the geometry, and its positions along the arc.

Arcs are merged across nodes of degree 2 only, when their access, directions, nature, street name, detailed nature, commune, BAN street id, and section and side of dual carriageway are the same (NA values do not prevent a merge). The two one way branches between a road and a roundabout become one two way arc (`roundabouts=True`). The steps of the filter in the documentation give the rules of these changes.

For example, an arc of 200 m whose width is 7 m on its first half and 9 m on the second one:

```python
arc["largeur_de_chaussee"]  # 7.0, the first one of two equal lengths
arc["lineaire"]["largeur_de_chaussee"]
# [{"valeur": 7.0, "entre": [0.0, 0.5]}, {"valeur": 9.0, "entre": [0.5, 1.0]}]
```

GDAL (QGIS) reads `restriction.hauteur`, `adresse_gauche.identifiant_voie_ban`… as simple fields, and the lists of `lineaire` and `numeros` as JSON strings.

### Provenance

The file carries the provenance block of [provenancehelpers](https://github.com/chourmo/provenancehelpers), in the `provenance` key of its Parquet metadata (read back in `df.attrs["provenance"]` by `from_geoparquet_safe`):

- `producer`: `urbanstreets`, its version and the version of the file format (`format_version`, `"0.6"`); `software`: the versions of urbanstreets, pandasgraph, geometryhelpers, stringhelpers and listandstruct; `created`: the time of the filter (UTC);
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

`gpd.read_parquet` needs `to_pandas_kwargs={"types_mapper": pd.ArrowDtype}` for the struct columns, and fails with `columns` (pandas cannot rebuild the dtype of the struct columns that are not read): use `from_geoparquet_safe`. On R93, the file is about 120 MB, read in about 0.6 s, and the arcs of a 10 km square in about 0.04 s.

### Sub-arcs with simple values

`split_linear` splits the arcs whose values change along them into sub-arcs with simple values, at every start and end of the rules of `lineaire`:

```python
from urbanstreets import split_linear
from urbanstreets.utils import from_geoparquet_safe

df = from_geoparquet_safe("streets.parquet")
simple = split_linear(df)
```

Each sub-arc gets the values of the rules that cover it, its part of the geometry (with Z) and its length; the address numbers and the BD TOPO arcs (`troncons`) are kept on the sub-arc that contains them, with positions along it; new nodes get ids after the largest node id; an `arc` column gives the index of the arc of each sub-arc, and `lineaire` is NA. `vitesse_moyenne_vl` and `cleabs` stay the values of the merged arc. The result works with `Streets`. On R93 (Provence-Alpes-Côte d'Azur), 740,024 arcs give 807,448 sub-arcs, in about a second.

`split_linear(df, troncons=True)` also splits at the ends of the BD TOPO arcs: one sub-arc for each BD TOPO arc, to join other data by `cleabs` (984,118 sub-arcs on R93, in about 2 seconds).

### Options

`BDTopoParser(path, schema, tolerance=0, rural=False, metadata=False)`:

- `tolerance`: maximum distance between two line ends to join them in the topology;
- `rural`: keep the non urban chemins, sentiers and escaliers without an address name;
- `metadata`: add dates, sources and acquisition columns.

`BDTopoFilter(path, schema, components=0, length=1000, merge_arcs=True)`, with `path` a `BDTopoParser` or its cache folder:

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
- bikes ride at walking pace, at most 5 km/h, in pedestrian zones (`pedestrian_zones`): urban streets open to walk and bikes without restriction, closed to cars or with a restricted car access, without bike lane;
- walk speed changes with the slope as in the hiking function of Tobler (slopes clipped to 25 %); bike speed changes with the slope and the curvature (length / air distance - 1) as in the speed models of Flügel et al. (TØI, Oslo), for bicycles and electric bikes (slopes clipped to 10 %, curvature to 1.5); slopes come from the Z coordinates, so walk and bike times differ along and against the geometry;
- walk and bikes get a crossing penalty on urban streets: 1 second for each end at a node of degree 3 or more, so 2 seconds between two crossings; none inside zones free of cars, connected components of at least 10 urban streets closed to cars and open to walk (or to bikes, for bikes), at nodes without a street open to cars; bikes save 10 % on bike lanes usable in their direction of travel (`bike_lanes`);
- `add_azimuth`, `add_slope` (with Z coordinates) and `add_sinuosity` add geometry metrics;
- `components`, `filter_components`, `drop_self_loops` and `drop_deadend_loops` simplify the graph;
- `strokes` gives a stroke id to each arc, as in COINS (Tripathy et al., 2021): arcs that continue each other at the nodes, by the angle of their end segments (at least 160° by default), share an id; strokes go through roundabouts (at least 140° there); arcs are not merged;
- `match` matches other lines, such as transit lines, to the streets of a mode.

### Facades and right-of-way

`Streets` also measures the space between the buildings, on the urban streets open to cars, with the buildings, railways, water surfaces and squares of the same geopackage:

```python
obstacles = parser.obstacles()
places = parser.public_spaces()

# distance from the axis to the facades, on each side, as columns of streets.data
streets.add_facades(obstacles, places=places)

# polygons of the carriageways ("mini"), and up to the facades of the streets
# ("maxi"), junctions ("carrefour") and squares ("place")
emprise = streets.right_of_way(places=places, obstacles=obstacles)

# lines of the facades, and their length, distance, height and continuity by side
lines = streets.facade_lines(obstacles, emprise)
metrics = streets.facade_metrics(lines, emprise)
```

`bbox=(xmin, ymin, xmax, ymax)` reads the obstacles and squares of an area only. The maximum goes up to the buildings: along detached houses, it includes private gardens. See the [tutorial](https://chourmo.github.io/urbanstreets/tutorials/facades.html).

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
