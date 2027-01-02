# Roundabouts, squares and service lanes

Some places are made of several arcs: a roundabout, an avenue with a central
reservation, a square. The network keeps its streets as lines, and tells with a
few columns which arcs belong to such a place. The code blocks of this page run
one after the other, in a folder with the geopackage and the file
`streets.parquet` of [From the geopackage to the network](network.md).

| Place | Column | Written by |
|---|---|---|
| Roundabout | `nature_detaillee` is `"Rond-point"` | `BDTopoFilter` |
| Dual carriageway, road split around an island | `double_chaussee` | `BDTopoFilter` |
| Bike path along a road | `amenagement_cyclable_gauche`, `amenagement_cyclable_droit` | `BDTopoFilter` |
| Bus way along a road | `voie_bus_gauche`, `voie_bus_droit` | `BDTopoFilter` |
| Tram along a road | `tramway_gauche`, `tramway_droit` | `BDTopoFilter` |
| Street in a square | `place_id` | `Streets.add_right_of_way` |
| Small island that is a square, island beside a service lane | `ilot_gauche`, `ilot_droit` | `Streets.add_islands` |
| Service lane and its links to the main street | `contre_allee` | `Streets.add_islands` |

Left and right are those of the geometry of the arc, from its first point to its
last one. Most of these columns are structs, NA on the ordinary streets: their
fields are read with the `struct` accessor of pandas.

```python
import urbanstreets as us

streets = us.Streets.from_parquet("streets.parquet")
data = streets.data
```

## Roundabouts

A roundabout stays a ring of one way arcs, never a point: routes and maps keep
its real shape. Its arcs have the detailed nature `"Rond-point"`:

```python
ring = data["nature_detaillee"].eq("Rond-point").fillna(False)
print(ring.sum(), "arcs of roundabouts")
```

The roads that meet it are simpler than in BD TOPO: the entry and the exit on
both sides of a splitter island become one two way arc, see
[Roundabout branches](../steps.md#roundabout-branches). The merged arcs have no
mark of their own; `BDTopoFilter(..., inspect=True)` lists them.

`strokes` goes through the roundabouts without changing the network: two roads
in line on both sides of the ring share a stroke, see
[Using the network](streets.md).

## Dual carriageways

The two carriageways of a road with a central reservation move to their middle
line. They stay two one way arcs, one for each direction, on the same geometry,
with a struct `double_chaussee`:

- `id`: the section of dual carriageway, the same for both directions;
- `debut`, `fin`: positions of the arc along the middle line, in metres;
- `cote`: `"droite"` for the carriageway that runs along the middle line,
  `"gauche"` for the other one;
- `decalage`: distance from the carriageway to the middle line, in metres.

A road split around an island, and the two one way roads between two
roundabouts, get the same column. Around an island of 40 m at most, the road
becomes one two way arc instead, without `double_chaussee`.

Both directions count in a sum of lengths. To measure or draw the road once,
keep one side:

```python
double = data["double_chaussee"]
one_line = data[double.isna() | double.struct.field("cote").eq("droite").fillna(False)]
print(round(data["longueur"].sum()), "m of arcs")
print(round(one_line["longueur"].sum()), "m of roads")
```

## Bike paths and bus ways along a road

A bike path drawn beside a road becomes a bike lane of this road, and a road
reserved to buses a bus lane. `decalage`, the distance from the road to the
path that was moved, in metres, tells them from the lanes that BD TOPO gives on
the road itself, where it is NA:

```python
lane = data["amenagement_cyclable_droit"].struct
moved = lane.field("decalage").notna()
print(data[moved].assign(type=lane.field("type"))[["nom_voie", "type"]])
```

The bike paths with a route of their own stay in the network, as arcs closed to
cars.

## Islands and squares

`add_islands` looks for the areas enclosed by streets that hold no building,
railway nor water. It only needs the obstacles, here in a box around the
streets:

```python
xmin, ymin, xmax, ymax = data.total_bounds
around = (xmin - 50, ymin - 50, xmax + 50, ymax + 50)

schema = us.BDTopoRouteSchema()
parser = us.BDTopoParser("BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg", schema)
streets.add_islands(parser.obstacles(bbox=around))

data = streets.data
print(data["ilot_gauche"].struct.field("type").value_counts())
```

Where there is no railway or water, the buildings alone give the same islands
and are faster to read: `parser.buildings(bbox=around, columns=[])`.

`ilot_gauche` and `ilot_droit` give the island on each side of the street,
`{id, type, ecart}`:

- `type` is `"Place"` for a small compact island (500 to 5,000 m²) mostly along
  named streets open to all: a square. It is on all the streets around it, and
  `ecart` is NA;
- `type` is `"Contre-allée"` for the strip between a street and its service
  lane. It is only on these two sides, and `ecart` is the distance between the
  two axes, in metres;
- `id` is the same on all the streets of an island. It is only a number of this
  call, it changes when the network or the area does.

```python
islands = data["ilot_gauche"].combine_first(data["ilot_droit"])
squares = data[islands.struct.field("type").eq("Place").fillna(False)]
print(squares[["nom_voie", "ilot_gauche", "ilot_droit"]])
```

`place_id` answers another question: is the street itself in a square? It is written
by `add_right_of_way`, see [Facades and right-of-way](facades.md), which uses the names
of the streets, the islands, the squares drawn in BD TOPO and the roundabouts together
to draw the polygons of the squares.

## Service lanes

A service lane (contre-allée) runs beside a main street and serves its
buildings. `contre_allee` marks the lanes, and the short links to the main
street, `{role, principale, cote, ecart}`:

- `role`: `"Contre-allée"`, or `"Raccord"` for a link of 40 m or less;
- `principale`: `cleabs` of the main street in the network, NA if unknown;
- `cote`: side of the main street where the lane is, `"gauche"` or `"droite"`;
- `ecart`: distance between the two axes, in metres.

The main street itself is not marked. The lanes stay in the network, as routes
use them; an analysis of the main streets can leave them out:

```python
lanes = data[data["contre_allee"].notna()]
print(lanes[["nom_voie", "contre_allee"]])

main_streets = data["contre_allee"].isna()
strokes = streets.strokes(mask=main_streets)
```

A lane has the name of its main street, or no name. Without a name, it may also
be a lay-by or the lane of a car park.

## Save the columns

The columns added by `Streets` are saved with the others, with their
description in the metadata of the file:

```python
streets.to_parquet("streets_places.parquet")
again = us.Streets.from_parquet("streets_places.parquet")
print(again.data["contre_allee"].dtype)
```
