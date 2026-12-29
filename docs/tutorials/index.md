# Tutorials

The code of the tutorials runs as written: it is tested with the package, on a
small synthetic geopackage with the layers and columns of BD TOPO (about twenty
arcs in Lambert 93), named as a geopackage of the region Provence-Alpes-Côte
d'Azur. With a real geopackage, the code is the same, the counts are larger.

- [From the geopackage to the network](network.md): parse a BD TOPO geopackage,
  filter it into a street network, write it to GeoParquet, with a filtering
  report, the options and the cache of the parser.
- [Using the network](streets.md): read the network with `Streets`, select the
  streets open to a mode, compute travel times and the area reached on foot,
  pedestrian zones and strokes.
- [Reading the file](reading.md): read the GeoParquet file without `Streets`, a
  part of its columns or an area, its provenance and the description of its
  columns, the values that change along an arc and the sub-arcs.
- [Roundabouts, squares and service lanes](special.md): find the arcs of the
  roundabouts, dual carriageways, squares and service lanes, and the bike paths
  that became a lane of a road.
- [Facades and right-of-way](facades.md): measure the distance from the streets
  to the buildings, draw the right-of-way of the streets, junctions and squares,
  and the lines and measures of the facades.

The BD TOPO geopackages are published by IGN on the
[Géoplateforme](https://geoservices.ign.fr/bdtopo), one for each department or
region, and can be downloaded with
[urbandata-fr](https://chourmo.github.io/urbandata-fr/).

```{toctree}
:hidden:

network
streets
reading
special
facades
```
