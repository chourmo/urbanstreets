# Changelog

Changes of urbanstreets, by version. Versions are published on the
`https://prefix.dev/urbandev` conda channel. Changes that modify the network built
from a BD TOPO geopackage are marked **output**.

## 0.26.0 (2027-01-02)

- `Streets.match_lines` follows the lines from stop to stop: the shortest way on the
  streets close to the trace, all the streets near each stop being possible. Its new
  argument `lines` gives the line of each arc between two stops; whole lines are still
  accepted. It is several times faster, with fewer gaps, and no longer follows the side
  streets that a coarse trace crosses.
- **Breaking**: the settings of `LineMatchOptions` are new. `step`, `max_streets`,
  `length_precision`, `detour` and `max_rail_turn` are removed.
- A street can be followed against its direction, at a high cost: some lanes of the buses
  against the traffic are not in the BD TOPO. `wrong_way=None` forbids it.
- New columns of the result: `wrong_way`, and `gap`, true if a street does not follow the
  one before. Both are logged.
- `Streets.transit_usage` takes the result of `match_lines` with `matched`, and has a new
  column `contresens`. Its trips are those of the most used place of the street: the
  trips that end and start at a terminus in the middle of it are not added.
- Fix the streets shorter than 1 m, left out although the line crosses them.
- Requires pandasgraph 1.6.0.

## 0.25.0 (2027-01-02)

- New method `Streets.route_stops`: the likely way between the stops of lines without
  trace, by the fastest streets open to a mode, all the stops of a line placed together.
  Settings in `StopRouteOptions`. On bus lines with a known trace, about 9 parts between
  two stops out of 10 follow the real streets, less often when the stops are far apart.
  More than 2 km from the stops, only the main roads are searched, which is faster.
- `pandas.read_parquet` and `geopandas.read_parquet` read the files written, with their
  nested columns and by any choice of columns.
- `len()` gives the number of arcs of `Streets`, `BDTopoParser` and `BDTopoFilter`, and
  their display tells it with the CRS. An object without arcs is now false in a test
  such as `if streets:`.
- Requires listandstruct 0.6.3.

## 0.24.0 (2027-01-02)

- New method `Streets.match_lines`: the streets followed by lines, such as the traces of
  buses or trams, as a continuous way on the network of a mode, with their directions.
  Settings in `LineMatchOptions`.
- New method `Streets.transit_usage`: the use of each street and direction by transit,
  trips by day of the week (`lundi` to `dimanche`), number of networks (`reseaux`) and
  of routes (`routes`). It is a table of its own, not stored in the streets.
- Requires pandasgraph 1.4.0 and geometryhelpers 0.4.26.

## 0.23.0 (2027-01-02)

- New method `Streets.add_profiles`: the cross-section profiles, in the columns `profil`
  (types of the elements from left to right, as `"s d< d> b> s"`) and `profil_largeurs`
  (their widths in decimetres), with the details in `lineaire`. One way of a dual
  carriageway has half a profile.
- Format of the files: 0.11.

## 0.22.0 (2027-01-02)

- **output** Railways: the trains, trams, metros and funiculars in service are arcs of
  the network, with the `nature` `"Ferroviaire"` and their kind in `nature_detaillee`
  (Train, LGV, Voie de service, Tramway, Métro, Funiculaire). They are cut at the
  stations, whose names are in the new columns `gare_debut` and `gare_fin`, and never
  merged through them. They have no node in common with the streets, which do not
  change. They are kept whatever the size of their component.
- **output** A tram that runs along a street or a pedestrian street, at most 20 m from
  it, is described on the street: new columns `tramway_gauche` and `tramway_droit`
  {voies, decalage}, with the details in `lineaire`. The tram stays an arc too.
- **Breaking** `"tc"` has the railways with passengers too. Use the new mode `"bus"` for
  the streets alone; `"train"`, `"tramway"`, `"metro"` and `"funiculaire"` are the other
  parts of `"tc"`.
- `Streets.transit_time` has speeds for the railways (`rail_speeds`), stops included.
  `Streets.railways` gives the mask of the railways.
- Right-of-way: the pedestrian streets with a tram have one, and the minimum of a street
  has the tram beside it. In the turns, a band around the tram joins the junction or
  the square that it touches.
- **output** Right-of-way: the limits of the streets are straight segments, parallel to
  the street or slanted, instead of steps only. A slanted segment has its widths at both
  ends in the new field `bouts` of its rule in `lineaire`; `valeur` is the one of its
  middle. Widths are no longer rounded to 0.5 m. On 65 places of Marseille drawn by
  hand, the share of the limits at most 0.5 m from the drawing goes from 44 to 46 %.
- **output** Right-of-way: a bike lane painted on the road (Bande) widens the minimum of
  its side by 1.5 m, as the other bike lanes: the carriageway width of the BD TOPO does
  not count them.
- New method `Streets.balance_right_of_way`, to call last: it reduces a side much wider
  than the other one, which is private land open on the street. The space beyond the
  carriageway and the lanes is at most 4 times the one of the other side, and 5 m are
  always left (`side_ratio` and `side_floor` of `RightOfWayOptions`).
- New method `Streets.add_sidewalks`: estimated widths of the sidewalks, in the columns
  `trottoir_gauche` and `trottoir_droit`, what the carriageway and the lanes leave of the
  right-of-way. 0 is no sidewalk, NA is not known.
- Options in one object: `BDTopoOptions` for the parser and the filter,
  `RightOfWayOptions` for the right-of-way (`options` of `add_right_of_way`,
  `refine_right_of_way` and `right_of_way`). Both are read from a TOML file
  (`from_toml`) or from a network already computed (`from_file`), and written with all
  their default values by `to_toml`. The former arguments still work.
- The provenance has all the thresholds of the filter and of the right-of-way, not only
  those that were set.
- New options of the trams: `tramways` of `BDTopoFilter` (`TramwayOptions`),
  `station_distance` of `BDTopoParser`, `tram_width` (3 m by track) and `tram_beside`
  of the right-of-way, and `tram` of `JunctionOptions`.
- **output** Right-of-way: one way of a dual carriageway no longer has a width on the
  side of the median when it follows an ordinary street.
- Right-of-way: `add_right_of_way` with blocks no longer fails on an invalid void, found
  on the whole of Marseille.
- Right-of-way: an area without any urban street no longer fails.
- `split_linear` no longer fails on streets without any value that changes along them.
- Right-of-way: with blocks, the void around a roundabout is no longer a square when it
  is less than 40 m wide and has no name of a square: its outline is read in the images.
- Format of the files: 0.10.

## 0.21.1 (2027-01-01)

- Right-of-way: the blocks given to `add_right_of_way` are read about twice as fast.
  The widths stay the same, but for 2 streets of 16,528 in the test areas (about 1 m).
- geometryhelpers 0.4.25 is required.

## 0.21.0 (2027-01-01)

- **output** Right-of-way: at a junction, each street is cut where the facades of both
  sides are back at their usual distance, at the farthest of its two corners, instead
  of the facade distance of the crossing street. Widths and junction polygons change.
  Roundabouts keep the former rule. New option `JunctionOptions.setback`.
- Right-of-way: `add_right_of_way(obstacles, places, blocks=blocks)` reads the streets,
  the squares and the bridges on the blocks of the cadastre, whose voids are the public
  space. Their state is `"cadastre"` in `etat_emprise_gauche` and `etat_emprise_droite`,
  and the images do not change them. Elsewhere, the blocks are obstacles. Nothing
  changes without blocks. On 65 places of Marseille drawn by hand, the share of the
  limits at most 2 m from the drawing goes from 61 to 75 %.
- **output** Right-of-way: the limit between two parts of a street that turn back beside
  each other is computed by `geometryhelpers.nearest_parts`, and may move a little.
- geometryhelpers 0.4.24 is needed.

## 0.20.0 (2026-12-31)

- **output** Bike paths: a road with a restricted access that gets a bike path open to
  the public is open to the same modes, walk or bikes. The public way was lost with the
  path.
- **output** Bike paths: the short ways between two roads far from the bike paths
  transferred, such as a footbridge in two parts, are kept.
- **output** Dual carriageways: the two branches of a short eye with different accesses
  stay two one way arcs. A single arc took the access of one of them, and a group of
  streets could leave the network.
- **Breaking** The facades are measured once, by `right_of_way` and `add_right_of_way`.
  `Streets.facade_rays` and `Streets.add_facades` are removed, with the columns
  `facade_gauche`, `facade_droite`, `recul_*`, `part_ouverte_*`, `obstacle_*`,
  `precision_*`, `part_couverte` and `place`. `facade_lines` and `facade_metrics` measure
  the facades of a street, `place_id` tells the streets in a square. The service roads
  cannot be measured any more.
- **Breaking** `right_of_way` needs the obstacles, or the columns of `add_right_of_way`: the
  rectangles drawn from the columns of `add_facades` are removed.
- **output** Right-of-way: the size of a junction comes from the median distance to
  the facades in the middle of its streets, instead of the value of their longest part.
  Between the junctions, the facades are measured as before. On 50 places of Marseille
  drawn by hand, the difference of accuracy is not significant.

## 0.19.1 (2026-12-31)

- The filter is faster, with the same network: about 25 s instead of 39 s for a
  region of 1.1 million arcs. The bike paths, the bus ways, the roundabouts and the dual
  carriageways are each merged on the part of the network around them only. The merge
  of the arcs looks for changes along the arcs made of several parts only.
- pandasgraph 1.3 is needed: the network is gone through with its `NodeEdges`.

## 0.19.0 (2026-12-31)

- `Ground` accepts the polygons of a land cover, as a GeoDataFrame, in the place of an
  image or beside others: the end of the ground is read on their outlines. There is no
  image to draw first, and the limits do not depend on a resolution. The polygons of all
  the classes are needed, to know where there are data.

## 0.18.1 (2026-12-31)

- provenancehelpers 0.3 is accepted (`>=0.2.0,<0.4`), so that the package installs
  beside cataloghelpers 1.2.

## 0.18.0 (2026-12-31)

- `Streets.apply_corrections(drawn, obstacles)`: the right-of-way corrected by hand. The
  limits are drawn as lines, on an aerial photo for example, and replace the widths of
  the closest street. The lines that go through a building, inside the carriageway or
  across the axis, and those of an other BD TOPO arc, are not applied and tell why. The
  result is given again to the network of the next edition.
- `Streets.limit_lines()`: the limits of the right-of-way as lines, to check or to
  correct them.
- **output** New columns `etat_emprise_gauche` and `etat_emprise_droite`, written with
  the widths: `estimée`, `corrigée` or `validée`. The format version of the files is
  0.9.
- `Streets.refine_right_of_way(ground, previous=(before, after))`: the images are only
  read for the streets that changed since the edition before. `changed` adds the areas
  where the images changed.
- `Streets.refine_right_of_way` is about five times faster and `add_right_of_way` a
  little, with the same results: the images are read outwards from the axes and no
  farther than the end of the ground, only the polygons needed are drawn, and the steps
  of all the streets are computed together. The images of rasterhelpers get coordinates
  instead of points: rasterhelpers 0.7 is needed.
- `Streets.refine_right_of_way` refuses widths corrected by hand, that it would lose.
- Python 3.12 is supported.

## 0.17.0 (2026-12-30)

- `Ground(..., private=land)`: private land and walls, polygons and lines, where the
  ground of a street ends though it looks the same in the images, as private car parks,
  schools, sports grounds or industrial areas. Used by `right_of_way`,
  `add_right_of_way` and `refine_right_of_way`.

## 0.16.0 (2026-12-30)

- `Streets.right_of_way`: the squares on several sides of one block of buildings, as
  around a church, are one square when streets of the same name made them. The junctions
  and streets between them are part of it, except on the main streets.
- `Streets.add_right_of_way` keeps the right-of-way in the columns of the streets:
  `emprise_gauche` and `emprise_droite`, the distances from the axis to the limits, in
  decimetres, as steps parallel to the street with redents of 90 degrees (details in
  `lineaire`); `place_id` and `emprise_place`, the squares, each polygon on one street.
  `add_facades` is not needed before.
- `Streets.refine_right_of_way(ground)` replaces these widths by the end of the ground
  in images, where the facades are not regular.
- `Streets.right_of_way()` without obstacles draws the polygons from these columns, and
  `Streets.ground_area()` gives where the images are needed.
- `split_linear` keeps the polygon of a square on one sub-arc.
- The format version of the files is 0.8.

## 0.15.0 (2026-12-30)

- `Streets.right_of_way(ground=)`: the roundabouts that are not squares stop at the end
  of the ground around them, instead of the polygon of their junctions.
- `Streets.right_of_way`: the spikes of less than 2 m of width, where a facade is seen
  between two buildings, are removed from the streets and the junctions.
- `Streets.right_of_way`: a group of junctions cut in several parts by one of its
  streets keeps all the parts around a node, not only the largest one: they left holes
  between the streets.
- `Streets.ground_area`: where `right_of_way` reads the images of its ground, to make
  the land cover only there.
- `Streets.right_of_way(ground=)`: the images are read only up to the first facade.

## 0.14.0 (2026-12-29)

- `Streets.right_of_way(ground=Ground(images, classes))`: the real right-of-way,
  sidewalks included. A side keeps its facades where they are regular and not set
  back behind gardens, else it stops at the end of the ground in images of the land
  cover, such as those written by `RasterSeries.segment_to_folder` of rasterhelpers
  (not a dependency). The streets are named `"reelle"` instead of `"maxi"`, and
  `part_image_*` and `part_defaut_*` give the share of each side bounded by the
  images and by nothing. The roundabouts, squares and bridges do not use the images.

## 0.13.0 (2026-12-29)

### Network

- **output** `cleabs` is unique in the network. The parts of the BD TOPO arcs cut by
  the merging steps shared the same one: a cut `cleabs` no longer names an arc that
  also has a whole BD TOPO arc, then it goes to the longest part. The parts without
  any get a negative number, their BD TOPO arcs are in `troncons`. Version 0.7 of
  the file format.
- **output** Bike paths: those of BD TOPO that leave a road between two of its
  nodes, or end on a side road, are transferred too. The road is cut at the point
  facing their nodes, 20 m away at most. New options `facing` and
  `facing_distance`; `facing=False` turns it off.
- **output** Bike paths: the sentiers along a road that are not transferred get
  their detailed nature back, instead of staying `Mixte`.
- **output** Bike paths and bus ways: a path that is the only link to a road is
  kept, the road was cut off from the network.
- **output** Roundabout branches: two branches on the same bridge are merged (they
  were refused as soon as an arc was off the ground), and so are the wide splitter
  islands, longer or wider than the limits, when the branches leave the road side
  by side. New options `wide_angle`, `wide_mean` and `wide_distance`;
  `wide_angle=0` keeps `max_length` and `max_distance` strict.

### Islands, squares and service lanes (new)

- `Streets.add_islands`: columns `ilot_gauche` and `ilot_droit` {id, type, ecart},
  the islands without obstacle enclosed by streets, squares (`Place`) or between a
  street and its service lane (`Contre-allée`). The streets are not changed.
- The streets named as a housing estate (`RES`, `LOT`…), or one street around the
  island without the name of a square, do not make a square.
- `Streets.add_islands`: column `contre_allee` {role, principale, cote, ecart},
  the service lanes and the short links to their main street. They stay in the
  network: `strokes(mask=streets.data["contre_allee"].isna())` leaves them out.
- A service lane runs beside its main street on at least 40 % of its length, which
  leaves out the arms of the junctions. The lanes without a name are found too, from
  60 m beside the street and half of their length: they may also be a lay-by or the
  lane of a car park.

### Right-of-way and facades

- `Streets.right_of_way`: the maximum no longer falls back to the carriageway in
  an opening between two buildings. A part without facade shorter than `opening`
  (50 m by default) is closed by a straight line between the facades around it,
  and the last facade, no farther than the usual ones, is kept to the end of the
  street over half this length.
  `opening=0` gives the former polygons.
- `Streets.right_of_way`: an island that is a square makes a `place`, instead of
  junctions and pieces of streets.
- `Streets.right_of_way`: more squares, up to the facades. The streets of a square
  that do not meet are taken together, a lone one is enough, and the names in `PL`
  and `ESP` are read. The squares drawn away from these streets go up to the
  facades less than 30 m away, instead of being what the streets left of them. A
  symbolic square of 25 m² is a starting point. Neighbouring squares that share
  less than half of the smaller one are no longer merged. The "cours" are squares,
  also in the `place` column of `add_facades`, but the ones that carry traffic
  (importance 4 or higher on most of their length); the squares stop at the parks.
  A "square" whose streets are not open to all is a housing estate, not a square,
  and neither are streets around buildings (more than 20 % of the area between
  them, 30 % for a "place"), but for a "cours", and each street of a "place". A
  square stops at the right-of-way of the main streets along it (importance 3 or
  higher).
- `BDTopoParser.public_spaces`: the symbolic squares are read too, `min_area` is 0
  by default instead of 100 m², and the gardens and parks, with the new column
  `type_espace` (`Place` or `Parc`). `facade_rays` and `add_facades` ignore both.
- `Streets.right_of_way`: a street that turns back always shares the space with
  itself. It depended on the rounding of the rays, and left holes in the loops.
- `Streets.facade_lines`: a street without a carriageway width counts 3 m by lane,
  as in the right-of-way, instead of 3 m in all.
- `Streets.right_of_way` and `Streets.facade_lines` are faster, about 40 % and a
  third less time. More operations are shared between threads, and the streets that
  cross themselves in a bend are cut in fewer pieces: the polygons may move by the
  10 cm of their simplification.

### Other changes

- **output** `Streets.strokes`: streets continue each other through a roundabout
  above 140° instead of 160°, with the new option `roundabout_threshold`. The
  other crossings do not change; `roundabout_threshold=160` gives the former
  strokes.
- `BDTopoParser.buildings`: the built layer alone, with the columns needed (none
  for the geometry only). `obstacles` reads the layers faster, same result.
- The descriptions of the columns of `add_facades` and `add_islands`, also written
  in the files, no longer say that they come from the parser.
- Documentation: new tutorial on the roundabouts, dual carriageways, squares and
  service lanes; the columns of the filter and those added by `Streets` are apart,
  with how to read them; shorter README.
- geometryhelpers 0.4.21 and pandasgraph 1.2.0 are required.

## 0.12.0 (2026-12-29)

- numpy (`>=2.5.1,<3`), shapely (`>=2.1.2,<3`) and pyogrio (`>=0.12,<0.14`),
  which the package imports, are declared as dependencies.
- `Streets.right_of_way` and `Streets.facade_lines`: the streets side by side and
  the crossing ones were taken for each other when a measure met another street.
  Two carriageways side by side now share the space between them, instead of one
  taking it all with the other left at its carriageway, and a crossing street no
  longer stops the measure halfway. Many polygons change, not only those of
  the dual carriageways.
- `Streets.add_facades`, `facade_rays` and `right_of_way` also measure the urban
  roads closed to cars with a name (pedestrian or tramway streets), of any
  length.
- The bridges have a right-of-way, their known width: the maximum is the minimum.
  They have no facade, and do not cut the streets under them.
- A street turning back beside itself is shared between its arcs, instead of
  leaving some of them without a maximum.

## 0.11.0 (2026-12-28)

- **output** altitudes of -1000, the unknown ones of the BD TOPO ("Pas de Z"),
  are now missing (NaN): the slopes count these segments as flat, instead of
  reading a cliff, and the merges no longer make altitudes from them.

Right-of-way between the facades, with junctions and squares, and measures of
the facades. These are computed on demand, the filtered network is unchanged.

Reading the obstacles and measuring:

- `BDTopoParser.obstacles` reads what bounds the streets: buildings (without
  light constructions, and of `min_building_area`, 20 m², or more), railways on
  the ground (without trams and metros), water surfaces and the coast,
  optionally in a bounding box.
- `BDTopoParser.public_spaces` reads the squares drawn as polygons.
- `Streets.facade_rays`: distance from the axis to the first obstacle on each
  side, every 5 m along urban streets open to cars, without tunnels and
  bridges, and along the roads of 40 m or less closed to cars which join them
  (tramway or pedestrian sections).
- `Streets.service_roads` flags parkings, private accesses and inner ways; they
  are not measured, unless `service_roads=True`.
- `Streets.add_facades`: columns `facade_gauche`, `facade_droite` and `place`,
  smoothed along each street, with their changes in `lineaire`; rays near
  junctions are ignored (`recul_debut`, `recul_fin`); quality of each side
  (share of open and covered rays, most frequent obstacle and its precision).
- the axis inside a building, over a street running under it, measures no facade,
  instead of the next one behind the building.
- streets are measured by blocks, with the obstacles around them only: a whole
  region fits in the memory of a laptop.

Right-of-way (`Streets.right_of_way`):

- polygons of the minimum (carriageway, and the bike and bus lanes up to 5 m
  beyond it) and maximum (facades) right-of-way.
- with the obstacles, the maximum follows the facades and is cut in streets
  (`"maxi"`), junctions (`"carrefour"`, see `JunctionOptions`) and squares
  (`"place"`: roundabouts, streets named as a square and squares drawn), which
  do not overlap nor enter the buildings. Streets only following each other are
  measured as one, then cut back into their arcs.
- faster: a single buffer for the streets of a constant width.
- fix: the inside of loops was filled, slits, holes and tiny parts were left;
  parts of squares under 100 m² are dropped.
- fix: streets shorter than their junction setbacks had no facade measure.

Measures of the facades:

- `Streets.facade_lines`: a line by continuous facade on each side, outside the
  junctions and squares, with its distance to the axis and height.
- `Streets.facade_metrics`: by street and side, length outside the junctions,
  length and share with a facade, distance, height, height over distance,
  number of segments and continuity.

Needs geometryhelpers 0.4.19: generic polygon operations, faster rays, and\nfixes of the line matching of `Streets.match`.

## 0.10.1 (2026-12-28)

Fix release of 0.10.0.

- the filter stopped with an `IndexError` when the dedicated ways compared with
  the roads ran along none of them, as in some small areas (bike paths or bus
  ways).

## 0.10.0 (2026-12-27)

Changes after a visual check of the merged network (R93).

- **output** Sentiers along a road are bike paths (`Mixte`) and become bike
  lanes of the road; the roads that get one are opened to walk (`sentiers`,
  `sentier_distance`, `unnamed_distance`, `sentier_cover` of
  `BikePathOptions`).
- **output** A street open to cars with a bus reservation stays open to cars,
  with a bus lane, instead of being closed and transferred as a bus way.
- **output** Roundabout branches longer than `max_length` are merged when close
  all along (`long_distance`, 12 m).
- **output** Dual carriageways: unnamed carriageways use their named road; side
  roads end on the middle line without a kink or a repeated point; one way
  links merge junctions as two way ones; the two ends before a roundabout become
  one node; an eye at most 40 m long (`eye_two_way`) becomes one two way arc.
- **output** Unnamed rural loops are dropped.
- **output** `troncons` is NA for a street made of its own `cleabs` on its whole
  length.
- **output** `Streets.strokes`: default `angle_threshold` of 160° instead of 0,
  and strokes go through roundabouts (`roundabouts=True`).
- The inspection tables have one row per `cleabs`, with `refus` and `groupe`,
  and a second table `<step>_nouveau` with the new geometries.

## 0.9.1 (2026-12-26)

- New option `BDTopoFilter(..., inspect=True)`: `inspection` keeps a table of
  each merging step, with its candidates (bike paths and bus ways between two
  road nodes, pairs of roundabout branches, pairs of carriageway sections),
  merged or refused with the reason, and the arcs it dropped and added, with
  their cleabs and geometry (module `urbanstreets.inspection`, with `summary`).
  The step functions `transfer_bike_paths`, `merge_roundabout_branches` and
  `merge_dual_carriageways` get an `inspect` argument that adds the table of the
  candidates to their counts.
- **output** The `type` field of `voie_bus_gauche` and `voie_bus_droit` is a
  `string`, as for the bike lanes, instead of a `large_string`.
- The debug messages of the roundabout branches give the step before the cleabs.

## 0.9.0 (2026-12-25)

- **output** The two carriageways of dual carriageway roads move to their middle
  line (`BDTopoFilter(..., dual_carriageways=True)`, new step
  `dual_carriageways` after `roundabouts`): the named one way roads open to
  cars with `chaussee_separee` (outside rings, bretelles and motorways) are
  joined into chains, two chains of the same name and opposite directions are
  paired where they stay within 40 m, and each paired section becomes two one
  way arcs of opposite directions on the middle line
  (`geometryhelpers.median_line`), each one cut at the nodes of its own side, so
  that the network keeps the same turns. Each arc keeps the attributes of its
  carriageway. Side roads are extended to the middle line, the two nodes of a
  junction joined by a two way arc of at most 40 m become one. Ring nodes never
  move. A second pass merges the eyes (two one way branches between the same
  nodes, at most 300 m, no node inside), a third one the one way roads of
  opposite directions between the same two roundabouts. A second pass of
  roundabout branches (`roundabouts_2`) merges the branches left at the ends of
  the carriageways. On R93: 2,156 sections of dual carriageways, 2,052 eyes,
  56 pairs between roundabouts and 170 more roundabout pairs; the network has
  715,461 arcs, and the filter takes about 29 s. Thresholds are set with a dict
  (`dual_carriageways={"max_distance": 30}`, fields of
  `urbanstreets.dualcarriageways.DualCarriagewayOptions`, with `eyes` and
  `rings` to skip a pass); `dual_carriageways=False` keeps the former network.
- **output** New column `double_chaussee` `{id, debut, fin, cote, decalage}`:
  the section (the same id for both directions), the positions of the arc along
  the middle line, the side of the carriageway and its distance to the middle
  line. `merge_arcs` merges the arcs of the same section and side only.
- **output** Roads reserved to buses (closed to cars, open to buses) that run
  along a road become a bus lane of the road (`BDTopoFilter(..., bus_ways=True)`,
  new step `bus_ways` after `bike_paths`), with the rules of the bike paths, in
  the direction of the bus way: new columns `voie_bus_gauche`, `voie_bus_droit`
  `{type, sens, decalage}`. On R93, 542 bus ways (45.8 km) become bus lanes.
  `transfer_bike_paths(..., kind="bus")` does it.
- **output** The bike lanes get `decalage`, the distance in metres of a bike path
  moved to the road (`amenagement_cyclable_*` `{type, sens, decalage}`, NA for
  the lanes of BD TOPO).
- **output** Partial transfer: a bike path (or bus way) that runs along a road
  over at least 20 m, then leaves it over at least 20 m, is cut at its last
  point within 40 m of the road, and the part along the road is compared alone
  (`BikePathOptions.departure_length`, 0 for no cut).
- **output** The maximum distance between a bike path and its road goes from 30
  to 40 m (`BikePathOptions.max_distance`). On R93, with the partial transfer,
  671.5 km of bike paths become lanes instead of 627 km.
- **output** Thresholds of the merging steps: the defaults shared by several
  steps come from `urbanstreets.thresholds` (`PARALLEL_DISTANCE` 40 m,
  `LENGTH_RATIO` 1.25, `NODE_SNAP` 3 m, `CUT_SNAP` 10 m, `MIN_LENGTH` 20 m).
  Breaking: `RoundaboutOptions.max_gap` is renamed `max_distance`, its default
  goes from 30 to 40 m (on R93, 6,236 pairs merged instead of 6,171, the longest
  new arc is 96 m), and `BikePathOptions.factor` is renamed `max_ratio`: dicts
  passed to `BDTopoFilter` (`roundabouts={"max_gap": ...}`,
  `bike_paths={"factor": ...}`) must use the new names.
- Format version 0.6 (`double_chaussee`, `voie_bus_*`, `decalage` of the lanes).
- `Streets.strokes`: on equal angles, a street end prefers the street that
  keeps the direction of cars (one way into the node, the other one out of it),
  and angles are compared on their rounded cosine: the two one way arcs of a
  dual carriageway share their geometry, and a stroke no longer goes from one
  direction to the other at their common nodes (on R93, 8 links between the two
  sides of a section instead of 437, all at hairpin ends).
- The merging of roundabout branches no longer fails when no middle line of a
  batch crosses its ring.
- The transfer of bike paths and the merging of roundabout branches are
  vectorized: the transfer of bike paths is about 1.8 times faster on R93, with
  the same result.
- geometryhelpers 0.4.14 (`end_coordinates`, `join_lines`, `extend_lines`,
  `distance_profile`, `nearest_points`) and pandasgraph 1.1.0
  (`directed_chains`, `node_groups`) or later are required.

## 0.8.0 (2026-12-25)

- **output** The two one way branches between a road and a roundabout become one
  two way arc (`BDTopoFilter(..., roundabouts=True)`, new step `roundabouts`
  after `bike_paths`): a node V joined to the same ring by exactly one entry and
  one exit, with a two way approach road (triangle) or several roads
  (junction), no other road on the ring between the branches, branches at most
  100 m long and 30 m apart, with the same access and on the ground level. The
  new arc follows the middle line of the branches (`geometryhelpers.median_line`)
  from V to the point where it crosses the ring (else the projection of its
  end), split there unless a node is within 3 m; it gets the attributes of the
  entry at V, the lowest speed, the sum of the lanes and widths, the directions
  of both branches for each mode and their bike lanes on its sides. Paths that met a branch are extended to the new arc, paths
  between the two branches are dropped. On R93, 6,171 of 6,642 pairs are
  merged, and the network has 716,919 arcs instead of 732,849; the step takes
  about 1.5 s. Thresholds are set with a dict (`roundabouts={"max_length": 50}`,
  fields of `urbanstreets.roundabouts.RoundaboutOptions`);
  `roundabouts=False` keeps the former network. The cleabs of the dropped
  branches are logged at the DEBUG level.
- geometryhelpers 0.4.12 or later is required (`median_line`).

## 0.7.0 (2026-12-24)

- **output** Bike paths along a road become bike lanes of the road
  (`BDTopoFilter(..., bike_paths=True)`, new step `bike_paths` before
  `merge_arcs`): between the same pairs of road nodes, the shortest path on the
  dedicated bike paths (Piste, Mixte, Voie verte) and on the roads open to cars
  within 30 m over their whole length are compared; when the road path is at
  most 1.25 times longer, within 30 m (Hausdorff distance), on the same level
  (up to 20 m of roads on another level, for short bridges coded on one network
  only) and gets a lane on at least half of its length, the bike paths are
  dropped and the roads they run along get a lane on their side, both ways: one
  way streets become two way for bikes, as bike paths along them often give
  bikes a contraflow (BD TOPO does not give the direction of separate bike
  paths; on R93, 219 km of one way streets). A second pass compares the paths
  that run past one entry, for the bike paths refused alone. Short connectors
  (under 10 m) are joined to their road node; paths that met a dropped bike path
  are extended to the road, splitting it if needed. Then the bike paths left
  under 20 m are dropped when they are a dead end, or a link between two roads
  with a bike route at most 30 m longer in each direction. On R93, 627 km of
  bike paths become lanes, the network has 732,849 arcs instead of 740,024.
  Thresholds are set with a dict (`bike_paths={"factor": 1.5}`, fields of
  `urbanstreets.bikepaths.BikePathOptions`); `bike_paths=False` keeps the former
  network. The cleabs of the dropped bike paths are logged at the DEBUG level.
  The step takes about 10 s on R93.
- New schema fields `position_sol` and `bike_paths` (detailed natures of the
  dedicated bike paths).

## 0.6.1 (2026-12-24)

- Documentation site, built with Sphinx and published on GitHub Pages
  (<https://chourmo.github.io/urbanstreets/>): three tutorials (from the
  geopackage to the network, using the network, reading the file), tested with
  the package on the synthetic geopackage; the steps of the parser and the
  filter, with their counts on a region; the columns of the network; the API.
- Docstrings of the public API in the numpydoc format, checked when the
  documentation is built; `parse_bdtopo_name` has a doctest, run by the tests.
  No change of code.

## 0.6.0 (2026-12-24)

- `BDTopoFilter` also takes a `BDTopoParser`, in memory, instead of its cache
  folder: the cache is optional (`BDTopoFilter(parser, schema)`). The network is
  the same, checked on the network of a region; the parser is not modified.
  `BDTopoParser.to_parquet` and a cache folder still work, to look at the parsed
  data or to filter again without the geopackage.
- Logs: each step of `BDTopoParser` and `BDTopoFilter` logs the arcs it reads or
  drops and the values it really changes (not the type changes), at the INFO
  level, to the `urbanstreets.parser` and `urbanstreets.filter` loggers: arcs of
  the layer left out by the reading queries, dropped loops, components and dead
  ends, merged arcs, filled communes and names, values set to NA, access and
  direction fixes, with the time of the parser and the filter. The package only
  adds a `NullHandler`: nothing is shown by default.
  `urbanstreets.report(path)` writes them to a text file within a `with` block.
  The network is the same, checked on the network of a region.
- `BDTopoParser(metadata=True)` works on a BD TOPO geopackage: the fields with a
  date only (`date_d_apparition`, `date_de_confirmation`,
  `date_de_mise_en_service`) are read as dates, not text, and raised an
  `AttributeError`. All the date columns are pyarrow timestamps in microseconds,
  in memory and in the cache (some were in milliseconds in the cache). The
  test geopackage now has date fields, as BD TOPO.

## 0.5.3 (2026-12-24)

- `Streets.curvature` and `Streets.slope_factor` use `geometryhelpers.curvature`
  and `geometryhelpers.segment_slopes`: same values, checked on the network of a
  region. Requires geometryhelpers 0.4.11 or later.
- `urbanstreets.utils.mask_to_na`, unused since the format 0.4, moves to
  listandstruct (`listandstruct.mask_to_na`, 0.6.2).

## 0.5.2 (2026-12-24)

- `BDTopoFilter` on a parser cache written before urbanstreets 0.4 raises a
  `ValueError` that names the missing columns and asks to parse the BD TOPO
  again, instead of a `KeyError: 'source'`; on a folder without cache, a
  `FileNotFoundError` that asks to write it with `BDTopoParser.to_parquet`.
  Caches of urbanstreets 0.4 still work, with the warning on their provenance.

## 0.5.1 (2026-12-24)

- Bikes ride at walking pace in pedestrian zones: `Streets.bike_time` (and the
  `"velo"` and `"vae"` times) limits the speed to `pedestrian_speed`, 5 km/h by
  default, `None` for no limit. `Streets.pedestrian_zones(min_size=1)` gives the
  zone of each pedestrian street, NA elsewhere: urban streets open to walk and
  bikes without restriction, closed to cars or with a restricted car access,
  without bike lane; zones are their connected components, numbered by
  decreasing size.

## 0.5.0 (2026-12-23)

- **output** File format 0.5: the provenance is the block of provenancehelpers
  (`producer`, `software`, `sources`, `steps`), in the `provenance` key of the
  Parquet metadata instead of the attrs written by geopandas;
  `from_geoparquet_safe` reads it back in `df.attrs["provenance"]`. The source
  keeps its file name, edition and last change (`file`, `edition`, `modified`),
  not the product, format, projection and zone of the name; the parameters of
  the parser and the filter are in the steps `parser` and `filter`.
  `urbanstreets.provenance.parse_bdtopo_name(file)` gives the zone and the
  other parts of an IGN file name.
  **breaking** for code reading the former `provenance` dict.
- **output** Each column of the network is documented (description in French,
  unit or BD TOPO column) in the metadata of its Parquet field:
  `urbanstreets.columns.COLUMNS`, written by `BDTopoFilter.to_parquet` and
  `Streets.to_parquet`.
- `to_geoparquet_safe` gets a `columns` argument, and writes through pyarrow
  (about 0.5 GB more memory and 1.5 s more for the network of a region).
- `BDTopoFilter` on a parser cache written before 0.5 warns, and gives a
  provenance without source.
- Requires provenancehelpers 0.2.0 or later.

## 0.4.1 (2026-12-23)

- Fix: `Streets.bike_lanes`, `bike_time` and the bike graph failed on files with
  the bike lanes of the sides in one struct column without `sens` (files before
  0.3); any lane is usable both ways, as in 0.3.7.

## 0.4.0 (2026-12-23)

- **output** New format of the output file, for 0.4.0:
  - Column names: `source` and `target` (were `from` and `to`), `acces_vl` (was
    `acces_vehicule_leger`), `acces_tc` (was `acces_transit`), `longueur` (was
    `length`), `commune_gauche` and `commune_droite` (were the `commune` struct),
    `matieres_dangereuses_interdites`, no accents (`chaussee_separee`,
    `voie_centrale_banalisee`, `peage`, `gue`).
  - Values that change along a merged arc: one simple column each (the value on
    the longest length, `True` if true on a part of the arc for booleans), and the
    details in a single `lineaire` column, as lists of rules
    `{valeur, entre: [debut, fin]}`, only where a value changes. They were lists of
    positions and values in each column.
  - Restrictions of size and weight in one `restriction` struct, the smallest of
    each along the arc, NA without restriction.
  - Addresses in `adresse_gauche` and `adresse_droite`
    (`{identifiant_voie_ban, numeros}`): the numbers of each numbered BD TOPO arc
    with their positions. The numbers of a merged arc were those of its first and
    last arcs, wrong when these had no numbers (on R93, about 19,000 arcs on each
    side) or when the numbering changes its direction (about 2,900 arcs).
  - Positions in float64, a range starts exactly where the previous one ends.
  - Bike lanes in `amenagement_cyclable_gauche` and `amenagement_cyclable_droit`
    as `{type, sens}`, `sens` relative to the geometry as in BD TOPO (`True` along
    it, `False` against it, NA both ways). They were strings with the direction
    relative to the traffic of the side (`"Piste bidi"`, `"Bande contresens"`),
    misleading on one way streets.
  - The BD TOPO arcs of each arc in `troncons`, `{cleabs, entre: [debut, fin]}`,
    in order along the arc; `cleabs` stays the smallest one, an id of the arc. A
    merged arc only kept its smallest `cleabs`.
- **output** Bikes go both ways on one way streets with a contraflow bike lane
  without marking (BD TOPO "Double sens cyclable non matérialisé", 36 arcs on R93).
- The bike lane bonus of `Streets.bike_time` only applies in the direction of the
  lane: along the geometry, or against it with `reverse=True` (on R93, 440 arcs
  have a lane usable in one direction only). `Streets.bike_lanes` gives the arcs
  with a usable lane; files before 0.4.0 keep a bonus in both directions.
- **output** The coherency of bike lane directions (left lane against the geometry,
  right lane along it) is only applied to streets that are not one way for cars:
  on R93, 7 arcs of one way streets stay one way for bikes.
- **output** Arcs are not merged across a change of commune or of BAN street id
  (NA values do not prevent a merge): about +5,800 arcs on R93.
- **output** With pandasgraph 1.0.2, chains of two arcs between a node of degree 3
  or more and a dead end are merged (on R93, 753,113 arcs become 740,024).
- **output** Files of `BDTopoFilter.to_parquet` and `Streets.to_parquet`: rows
  sorted by the Hilbert distance of their geometry, row groups of 50,000 arcs
  (`row_group_size`), GeoParquet 1.1 covering bbox. On R93, a 10 km square is read
  in about 0.04 s instead of 0.8 s (whole file read and filtered), the file is
  about 8 % larger (120.5 MB). The parser cache is not changed.
- `from_geoparquet_safe` reads some columns (`columns`, the geometry always read),
  which failed with `gpd.read_parquet` on files with struct columns, and the rows
  of an area (`bbox`); `Streets.from_parquet` takes a `bbox`.
- `split_linear` splits the arcs into sub-arcs with simple values, and with
  `troncons=True` into one sub-arc for each BD TOPO arc.
- Provenance of the network in the `provenance` key of the `attrs`, written in the
  parquet file: format version, creation time, versions, source geopackage (name,
  IGN edition, last change of the layer), parameters of the parser and the filter,
  schema changes, steps such as `split_linear`.
- Requires pandasgraph >= 1.0.2 and geometryhelpers >= 0.4.10 (`line_substrings`).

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
