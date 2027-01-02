# Facades and right-of-way

The road layer of BD TOPO gives the axis of the streets and the width of their
carriageway, not the space between the buildings. urbanstreets measures it from
the axis: rays go to the first building, railway or water surface on each side.
The code blocks of this page run one after the other, in a folder with the
geopackage and the file `streets.parquet` of
[From the geopackage to the network](network.md).

Only the urban streets open to cars are measured, with the named streets closed to
cars and the short pedestrian or tramway sections that join them. A bridge keeps the
width of its carriageway, and a tunnel has no right-of-way. Parkings, private accesses
and inner ways are left out, see `Streets.service_roads`.

## Read the obstacles

The obstacles and the squares come from the geopackage, in a box around the
streets:

```python
import urbanstreets as us

streets = us.Streets.from_parquet("streets.parquet")
xmin, ymin, xmax, ymax = streets.data.total_bounds
around = (xmin - 50, ymin - 50, xmax + 50, ymax + 50)

schema = us.BDTopoRouteSchema()
parser = us.BDTopoParser("BDT_3-5_GPKG_LAMB93_R93-ED2026-03-15.gpkg", schema)
obstacles = parser.obstacles(bbox=around)
places = parser.public_spaces(bbox=around)
print(obstacles["type_obstacle"].value_counts())
```

Light constructions and buildings under 20 m² are left out
(`min_building_area`): kiosks and shelters stand in the public space.

## Islands and service lanes

`add_islands` marks the streets around the islands that are a square, and the
service lanes, from the same obstacles:

```python
streets.add_islands(obstacles)
print(streets.data["ilot_gauche"].struct.field("type").value_counts())
```

`right_of_way` draws squares from these columns, and looks for them itself when
they are missing. See
[Roundabouts, squares and service lanes](special.md#islands-and-squares).

## Right-of-way

`right_of_way` draws the polygons, up to the obstacles:

```python
emprise = streets.right_of_way(places=places, obstacles=obstacles)
print(emprise.assign(area=emprise.area).groupby("emprise")["area"].agg(["size", "sum"]))
emprise.to_parquet("right_of_way.parquet")
```

The column `emprise` gives the kind of each polygon:

- `"mini"`: the carriageway with the known bike and bus lanes, without
  sidewalks;
- `"maxi"`: a street up to its facades, between two junctions;
- `"carrefour"`: a junction, or several close ones. Each street is cut where the
  facades of its two sides are back at their usual distance, at the farthest of its
  two corners. At a roundabout, and without facade, it is cut at the facades of the
  crossing streets. See `JunctionOptions`;
- `"place"`: a square, a roundabout or an island that is a square, up to the
  buildings around it.

The last three do not overlap: their areas can be summed. The minimum is drawn
under them, sum it apart.

## Real right-of-way, with images

Between the buildings, the maximum may include gardens and car parks, and an open
side has no facade. A land cover made from an orthophoto tells where the ground of
the street ends. [rasterhelpers](https://github.com/chourmo/rasterhelpers) writes it
once with a segmentation model, and reads it:

```py
import rasterhelpers as rh
from urbanstreets import Ground

photo = rh.RasterSeries.from_folder("orthophoto/", bands=["r", "g", "b"])
model = rh.Model.from_json("land_cover.json")
area = streets.ground_area(obstacles, places)
cover = photo.segment_to_folder(
    model, "land_cover/", area, overlap=64, layout="bands"
)

# positions of the paved and bare ground in model.classes
classes = [model.classes.index(name) for name in ("impervious", "bare")]
real = streets.right_of_way(
    places=places, obstacles=obstacles, ground=Ground(cover, classes)
)
```

`ground_area` gives where the images are needed: not behind the first facade, nor on
the sides with regular facades close to the street. Give it the same options as
`right_of_way` and `Ground`. `layout="bands"` uses fewer images of the model than a
regular grid, and so does an `overlap` of 64 pixels instead of 128: the
limits were as accurate in our tests, with one model. With several images,
`Ground([best, other], classes)` reads the next one where the first has no data.

The images do not tell a street from the paved land beside it. `private` gives the land
and the walls where the ground ends, from any source, in the CRS of the streets. Leave
the public car parks out: they belong to the public space.

```py
import geopandas as gpd

land = gpd.read_parquet("private_land.parquet").to_crs(streets.data.crs)
real = streets.right_of_way(
    places=places,
    obstacles=obstacles,
    ground=Ground(cover, classes, private=land),
)
```

The streets are `"reelle"` instead of `"maxi"`. A side keeps its facades where they
are regular, about 100 m at a time: most of the rays touch one, at the same distance,
at most 8 m behind the end of the ground. Else the limit is read in the images,
between the minimum and the facades. `part_image_gauche` and `part_image_droite` give
the share of each side read in the images, `part_defaut_gauche` and
`part_defaut_droite` the share without facade nor image, left at the minimum: check
these streets first.

A roundabout that is not a square is a `"carrefour"` up to the end of the ground around
it, or to the first building. The images are not used for squares and bridges. Trees
over the sidewalks hide the ground, and a car park beside a street looks like the
street: the limit of a roundabout passes in front of it, between the limits on both
sides.

## Right-of-way in the file of the streets

`add_right_of_way` keeps the right-of-way in the columns of the streets, without their
polygons: `right_of_way` draws them again when they are needed, without the obstacles.

```python
streets.add_right_of_way(obstacles, places=places)
print(streets.data[["nom_voie", "emprise_gauche", "emprise_droite", "place_id"]])
streets.to_parquet("streets_right_of_way.parquet")

again = us.Streets.from_parquet("streets_right_of_way.parquet")
drawn = again.right_of_way()
print(drawn["emprise"].value_counts())
```

- `emprise_gauche`, `emprise_droite`: distance from the axis to the limit of the
  right-of-way, in decimetres, for the longest part of the street. The limit is made of
  straight segments, parallel to the street or slanted, joined by redents of 90 degrees.
  The details are in `lineaire`, and stop at the junctions: a slanted segment has its
  widths at both ends in `bouts`, and the one of its middle in `valeur`;
- `place_id`: the square the street is in;
- `emprise_place`: the polygon of the square, on one of its streets only.

The widths of the lanes and the thresholds are the same in all these methods: put them
in `RightOfWayOptions`, which a TOML file or a former network can give too, with
`from_toml` and `from_file`.

```py
options = us.RightOfWayOptions(tram_width=3.2, ground={"classes": [3, 5]})
streets.add_right_of_way(obstacles, places=places, options=options)
streets.refine_right_of_way(options.make_ground(cover), options=options)
drawn = streets.right_of_way(options=options)
```

The polygons are `"reelle"`, `"carrefour"` and `"place"`. They are simpler than the
ones drawn with the obstacles, and cover the corners of buildings that enter the
right-of-way.

### With the blocks of the cadastre

The blocks are the parcels that touch each other: the public space is the void between
them. Give them to `add_right_of_way`, in the CRS of the streets:

```py
blocks = gpd.read_parquet("blocks.parquet", columns=["geometry"], bbox=bounds)
streets.add_right_of_way(obstacles, places=places, blocks=blocks)
print(streets.data["etat_emprise_gauche"].value_counts())
```

- Remove the parcels that are streets before, or the void is too narrow. Keep the
  parcels of the railways, which are not a public space.
- `etat_emprise_gauche` and `etat_emprise_droite` are `"cadastre"` for the streets, the
  squares and the bridges that the blocks bound, and `"estimée"` elsewhere. The images
  only change the second ones.
- The junctions still come from the facades. So do the streets without block on both
  sides, or drawn inside a block: an open area without cadastre, a large roundabout or a
  housing estate. The blocks are only obstacles there.
- Read the blocks up to 100 m around the streets: a square is not closed without them.

On 65 places of Marseille drawn by hand, the limit is at most 2 m from the drawing for
about 75 % of the points, instead of 61 % without the blocks.

### With images

The images come next, from the same columns:

```py
area = streets.ground_area()
cover = photo.segment_to_folder(
    model, "land_cover/", area, overlap=64, layout="bands"
)
streets.refine_right_of_way(Ground(cover, classes))
```

With an accurate orthophoto on a part of the area only, give it first:
`Ground([best, other], classes)`. A new call can only reduce the widths: start again
from `add_right_of_way` to replace the images.

### From the polygons of a land cover

A land cover delivered as polygons, as CoSIA of the IGN, needs no image. Give the
polygons themselves: the limits are read on their outlines.

```py
import geopandas as gpd

xmin, ymin, xmax, ymax = streets.data.total_bounds
bounds = (xmin - 50, ymin - 50, xmax + 50, ymax + 50)
cover = gpd.read_parquet("cosia.parquet", columns=["numero", "geometry"], bbox=bounds)
# the first column is the class: 3 and 5 are the paved and the bare ground
streets.refine_right_of_way(Ground(cover, (3, 5)))
```

The polygons are valid, do not overlap, and have the CRS of the streets. Keep those of
all the classes: a place without any polygon has no data. A sequence may mix polygons
and images.

### The next edition of the BD TOPO

Reading the images is the longest step. Keep the file written before it and the one
written after it: with the next edition, only the streets that changed are read again.

```py
streets.add_right_of_way(obstacles, places=places)
streets.to_parquet("facades.parquet")

names = ["previous/facades.parquet", "previous/right_of_way.parquet"]
previous = tuple(us.Streets.from_parquet(name) for name in names)
streets.refine_right_of_way(Ground(cover, classes), previous=previous)
streets.to_parquet("right_of_way.parquet")
```

A street is read again when its axis, its facades, its width or the streets at its ends
changed. The images, the thresholds and the version of urbanstreets must be the same;
`changed` gives the areas where the images changed.

### A side much wider than the other one

A car park or a yard open on the street is often taken for the street: one side is then
much wider than the other one. `balance_right_of_way` reduces it. The space of a side,
beyond the carriageway and the lanes, is at most 4 times the one in front of it, and 5 m
are always left.

```py
options = us.RightOfWayOptions(side_ratio=3, side_floor=5)
streets.balance_right_of_way(options)
```

Both sides are compared all along the street. The widths of the cadastre and the squares
do not change. Call it last, and keep the file written before it for `previous`.

### Sidewalks

`add_sidewalks` gives what the carriageway and the lanes leave of the right-of-way on
each side, in decimetres, in `trottoir_gauche` and `trottoir_droit`. It is an estimate:
the trees and the parked cars are in it.

```py
streets.add_sidewalks()
without = streets.data["trottoir_gauche"].eq(0)  # NA is not known
```

### Cross-section profiles

`add_profiles`, after `add_sidewalks`, writes the elements of each street from left to
right along its geometry: their types in `profil` and their widths, in decimetres, in
`profil_largeurs`.

```py
streets.add_profiles()
streets.data[["profil", "profil_largeurs"]]  # "s d< d> b> s", [20, 30, 30, 15, 22]
same = streets.data.groupby("profil").size()  # the streets with the same lanes
```

| Type | Element |
| --- | --- |
| `s`, `m` | sidewalk, path shared by bikes and pedestrians |
| `b`, `B`, `l` | bike lane, bus lane, tram |
| `d` | lane of the cars |
| `t` | half the median of a dual carriageway |
| `f` | street closed to cars |
| `x` | space beside the lanes |

`>` is the direction of the geometry, `<` the other one, `=` both or not known. One way of
a dual carriageway has half a profile, on the side of its traffic. A sidewalk that is not
known is not in the profile: `trottoir_gauche` and `trottoir_droit` tell it from a street
without sidewalk.

## Right-of-way corrected by hand

The right-of-way is an estimate. `limit_lines` gives its limits as lines, to look at
them on an aerial photo. Draw the right ones as lines, in QGIS for example: a line can
follow several streets, and does not have to stop at the junctions.

```python
limits = streets.limit_lines()
print(limits[["arc", "cote", "etat"]])

# the lines drawn: here, the estimate moved by 1 m
drawn = limits[["geometry"]].iloc[:2]
drawn = drawn.set_geometry(drawn.offset_curve(1.0))
corrections = streets.apply_corrections(drawn, obstacles)
print(corrections[["statut", "problemes", "ecart_estimation"]])
corrections.to_parquet("corrections.parquet")
streets.to_parquet("streets_corrected.parquet")
```

- `etat_emprise_gauche` and `etat_emprise_droite` tell if a width is `"estimée"`,
  `"corrigée"` or `"validée"`. Give `etat="validée"` to a line of `limit_lines` that is
  right;
- a line close to a building goes to its wall (`snap`, 1 m);
- a line is not applied, and its `statut` is `"à revoir"`, when it goes behind a
  building, inside the carriageway, across the axis, or along an other BD TOPO arc than
  before. `accepted` applies it all the same;
- no line is ever removed: it is `"perdue"` when its street is gone, and
  `"hors secteur"` when the network does not cover it.

The lines are the reference: keep `corrections.parquet`, and call
`apply_corrections(corrections, obstacles)` on the network of the next edition, after
`refine_right_of_way`. Keep the file of the estimate too, `refine_right_of_way` needs
it. The estimate and the lines side by side are examples to train a model.

## Facade lines and measures

`facade_lines` draws the facades seen from each street, outside the junctions
and squares, and `facade_metrics` sums them up by street and side:

```python
lines = streets.facade_lines(obstacles, emprise)
metrics = streets.facade_metrics(lines, emprise)
print(metrics[["arc", "cote", "part_facade", "distance", "hauteur", "continuite"]])
```

`part_facade` is the share of the street with a facade, `continuite` the share
of its longest continuous facade, and `rapport_hauteur` the height of the
buildings over their distance to the axis, a measure of how enclosed the street
is.

## Limits

- The maximum is the space between the buildings, not the public domain: along
  detached houses it includes private gardens and car parks.
- An open side has no facade to stop at: the maximum is the carriageway there,
  sidewalks are missing. Images give a better limit, see above.
- A street under a building keeps its carriageway, drawn over the building.
- A street is a square by its name ("Place…", "Cours…"), even in a housing estate
  if it is open to all. A "cours" with traffic, a private "square" and streets
  around buildings are left out; "allées" are always streets.
- A square stops at the right-of-way of the main streets beside it (importance 1
  to 3) and at the parks of the map.
