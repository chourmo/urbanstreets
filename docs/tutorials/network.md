# From the geopackage to the network

A BD TOPO geopackage holds the roads in its `troncon_de_route` layer: one row
for each arc between two crossings or changes of value.
urbanstreets turns it into a street network in two steps: `BDTopoParser` reads
and cleans the layer, `BDTopoFilter` makes the network. The code blocks of this
page run one after the other, in a folder with the geopackage.

## Parse and filter

Both steps take the schema, which names the columns and the values of BD TOPO.
`report` writes what each step reads, drops or changes to a text file:

```python
import urbanstreets as us

schema = us.BDTopoRouteSchema()

with us.report("report.log"):
    parser = us.BDTopoParser("BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg", schema)
    network = us.BDTopoFilter(parser, schema)

print(open("report.log", encoding="utf-8").read())
```

Each line of the report gives a step and its counts, as in:

```text
urbanstreets.filter drop_unnamed_deadends: 1 arcs dropped in 1 unnamed rural dead ends of at most 1000 m, 21 left
urbanstreets.filter bike_paths: 2 arcs dropped (2 bike paths, 0.3 km, and 0 connectors), on 1 of 2 paths between road nodes, and 0 of 0 paths past entries (skip 1); refused on the first pass: 1 without a road path shorter than 1.25 times on the roads near the bike paths, 0 farther than 40 m, 0 on another level over more than 20 m, 0 closed to walk, 0 with a lane on less than 0.5 of the road path; 1 lanes set (0 sides with a lane kept), 0 one way streets opened both ways to bikes; 1 of 3 bike paths (0.6 km) left
urbanstreets.filter merge_arcs: 20 arcs merged into 19
```

The steps are described in [Steps of the parser and the filter](../steps.md),
with their counts on the region. Without `report`, nothing is shown; in a
notebook, `logging.basicConfig(level=logging.INFO)` shows the same lines.

`network.data` is a GeoDataFrame, one row for each street, with the access and
direction of each mode, the car speed, the name, the nature and the values of
BD TOPO (see [Columns](../columns.md)):

```python
streets = network.data
print(len(streets), "streets")
print(streets[["nom_voie", "nature", "acces_vl", "acces_velo", "acces_pieton"]])
```

Access is `True` if open, `False` if closed and NA if restricted (private road,
barrier…). The network is written to one GeoParquet file:

```python
network.to_parquet("streets.parquet")
```

## Options

The parser keeps by default the arcs in service, without the DFCI tracks and
without the paths of the countryside that have no name (`rural=False`).
`rural=True` keeps them, for walks and rides outside the towns;
`metadata=True` keeps the columns of BD TOPO about the data itself (dates,
sources, precision); `tolerance` joins the line ends closer than this distance
in metres into one node (0 by default: only the ends at the same position
are joined).

The filter keeps by default the largest connected component (`components=0`;
a number keeps the components of at least this number of nodes), drops the
unnamed rural dead ends of at most `length` metres (1000 by default), and
merges the arcs that continue each other with the same access, directions,
nature, name, detailed nature, commune and BAN street id (`merge_arcs=True`).
The values that change along a merged arc are kept, see
[Reading the file](reading.md).

Before this merge, four steps bring together the lines that BD TOPO draws apart
for one road. Each one is on by default, `False` turns it off, and a dict
changes its thresholds, such as `bike_paths={"max_ratio": 1.5}`:

| Option | What it merges |
|---|---|
| `bike_paths` | the [bike paths along a road](../steps.md#bike-paths-along-a-road), into bike lanes of the road |
| `bus_ways` | the [roads reserved to buses along a road](../steps.md#bus-ways-along-a-road), into bus lanes |
| `roundabouts` | the [entry and exit of a roundabout](../steps.md#roundabout-branches), into one two way arc |
| `dual_carriageways` | the [two carriageways of a road](../steps.md#dual-carriageways), onto their middle line |

`inspect=True` keeps the candidates of these steps, merged or refused, to check
them on a map, see
[Inspection of the merging steps](../steps.md#inspection-of-the-merging-steps).
[Roundabouts, squares and service lanes](special.md) shows how to find the
result in the network.

```python
rural = us.BDTopoParser("BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg", schema, rural=True)
unmerged = us.BDTopoFilter(rural, schema, merge_arcs=False)
print(len(unmerged.data), "arcs, not merged")
```

## Options in a file

`BDTopoOptions` has the options of both steps in one object. `to_toml` writes all of
them, with their default values, in a file to edit: what is removed from it keeps its
default.

```py
us.BDTopoOptions().to_toml("options.toml")
```

```toml
length = 500
bus_ways = false

[roundabouts]
max_length = 50
```

```py
options = us.BDTopoOptions.from_toml("options.toml")
parser = options.parse("BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg")
network = options.filter(parser)
```

`BDTopoOptions.from_file("streets.parquet")` gives the options of a network already
computed, to make the next edition in the same way.

## The cache of the parser

Reading a large geopackage takes most of the time. The parser can save its
result to a folder, with the zones where walking is restricted or closed, and
the filter read this folder instead of the parser, to filter again with other
options without the geopackage. The network is the same.

```python
parser.to_parquet("cache")
again = us.BDTopoFilter("cache", schema)
assert again.data.equals(network.data)
```

## Provenance

The file records how it was made: the geopackage (its name, not its folder),
the edition of BD TOPO read from the name, the versions of the packages and
the options of each step.

```python
print(network.provenance["sources"])
print([step["name"] for step in network.provenance["steps"]])
```

[Reading the file](reading.md) shows how to read it back from the file.
