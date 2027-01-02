# Using the network

`Streets` reads a network written by `BDTopoFilter` and gives what routing and
analysis need for each mode: the streets open to it, their direction, their
travel time and a graph. The code blocks of this page run one after the other,
in a folder with the file `streets.parquet` of
[From the geopackage to the network](network.md).

## Read the network

```python
import urbanstreets as us

streets = us.Streets.from_parquet("streets.parquet")
print(len(streets.data), "streets")
```

`bbox=(xmin, ymin, xmax, ymax)`, in Lambert 93, reads only the streets that
intersect this box, a fast way to work on a town of a large region:

```python
centre = us.Streets.from_parquet(
    "streets.parquet", bbox=(890_000, 6_249_900, 890_400, 6_250_100)
)
print(len(centre.data), "streets in the box")
```

## Modes

The modes are `"vl"` (cars), `"tc"` (transit: `"bus"` and the railways), `"velo"` (bikes), `"vae"`
(electric bikes, on the bike network) and `"walk"`. `df_for_mode` gives the
streets open to a mode, with their direction; `restricted=True` adds the
streets with a restricted access, `travel_time=True` the travel times in
seconds along and against the geometry:

```python
bike = streets.df_for_mode("velo", travel_time=True)
print(bike[["travel_time", "reverse_travel_time"]])
```

`time_for_mode` gives the travel time of every street:

- walk: 5 km/h on the flat, changed by the slope (hiking function of Tobler);
- bikes: 15 km/h on flat and straight streets, changed by the slope and the
  curve, a little faster with a bike lane in the direction of travel, at
  walking pace in pedestrian zones;
- cars: the car speed of each street; buses too, 20 km/h on the streets
  without car speed.

Slopes come from the Z of the geometry, so walk and bike times differ along and
against it. They are limited to 25 % for walk and 10 % for bikes. The effect of
the slope and of the curve on bikes follows the speed models of Flügel et al.
(TØI, Oslo).

Walk and bikes also get 1 second at each end of an urban street on a crossing (a
node of three streets or more), so 2 seconds between two crossings. There is no
penalty inside the large zones free of cars (at least 10 connected streets).
`default_speed` changes the speed of walk and bikes, and of buses on the
streets without car speed:

```python
walk = streets.time_for_mode("walk")
slow_walk = streets.time_for_mode("walk", default_speed=4)
print((slow_walk / walk).describe())
```

## Graph and area reached

`graph_for_mode` gives a directed graph of
[pandasgraph](https://chourmo.github.io/pandasgraph/), weighted by the travel
time in seconds. `reach_points` snaps points to their nearest node and gives
the nodes reached from them under a limit, here 10 minutes on foot:

```python
import geopandas as gpd
import shapely

graph = streets.graph_for_mode("walk")
start = gpd.GeoSeries([shapely.Point(890_100, 6_250_050)], crs=2154)
reached = graph.reach_points(start, limit=600, max_snap=200)
print(reached)
```

`max_snap` ignores the points more than 200 m from a node. The graph also gives
shortest paths and distances between nodes, and isochrones, see the
documentation of pandasgraph.

## Pedestrian zones and strokes

A pedestrian street is urban, open to walk and bikes, closed or restricted to
cars, without a bike lane. `pedestrian_zones` numbers the groups of connected
pedestrian streets, by decreasing size, NA outside them:

```python
zones = streets.pedestrian_zones()
print(zones.value_counts())
```

Strokes are the lines of streets that continue each other at the crossings, as
the long avenues of a town; `strokes` gives a stroke id to each street, the
streets are not merged. Two streets are linked when their angle is above
`angle_threshold` (160° by default, 180° is a straight line). They also continue
each other through a roundabout, above `roundabout_threshold` (140° by default),
as streets are seldom in line with its centre:

```python
strokes = streets.strokes(angle_threshold=150)
print(strokes.value_counts())
```

Both are Series with the index of `streets.data`, ready to be added as columns
and mapped:

```python
mapped = streets.data.assign(zone=zones, stroke=strokes)
mapped.to_parquet("streets_mapped.parquet")
```
