# Steps of the parser and the filter

`BDTopoParser` and `BDTopoFilter` run their steps in the order of this page. Each step logs what it reads, drops or changes at the INFO level (see {func}`urbanstreets.report`). The counts given here are those of the report on the geopackage of Provence-Alpes-Côte d'Azur (R93, edition 2026-03-15), with the default options. They depend on the edition: they show the size of each step, not a reference.

## Parser

| Step | What it does | R93 |
|---|---|---|
| `read` | Reads the `troncon_de_route` layer, keeping the arcs in service (`etat_de_l_objet`), without the DFCI tracks and, unless `rural=True`, without the non urban Sentier, Chemin and Escalier that have no address name | 1,098,102 arcs of the 1,587,511 of the layer |
| `railways` | Reads the `troncon_de_voie_ferree` layer, the arcs in service, and cuts them at the passenger stations of `equipement_de_transport`, at most 30 m from a track of their kind. BD TOPO has no node there. A station less than 10 m from the end of an arc takes this end | 7,914 arcs cut into 8,279, 778 ends at a station |
| `fill_communes` | Gives the arcs without a commune on either side the commune of the `commune` layer that contains their middle | 3,930 arcs without commune, 3,166 filled |
| `copy_vitesse` | Takes `vitesse_collaborative` when `vitesse_moyenne_vl` is missing | 0 |
| `fix_names` | Copies the address name of one side to the other within the same commune, takes the collaborative names when both are missing and equal, then makes one street name (`nom_voie`, both sides joined when they differ) | 294 right names, 164 left names, 293,254 collaborative names |
| `empty_strings_to_na` | Empty or blank strings become NA | 1,589,484 values |
| `convert_string_list` | Lists in text (`liens_vers_route_nommee`, `liens_vers_itineraire_autre`) become lists of integers | |
| `set_booleans` | Boolean columns from the values of the schema | |
| `map_to_na` | The values of the schema that mean "none" become NA: False for the booleans (`urbain`, `peage`, `gue`…), a width of 0, a ground position of 0 or "Gué ou radier" | 6,880,439 values |
| `recast` | Types of the schema; dates without time | |
| `set_topology` | `source` and `target` node ids, joining the line ends closer than `tolerance` | 934,373 nodes |

`BDTopoParser.to_parquet` also saves the access zones, read from other layers:

- zones where walk is restricted on the paths: cemeteries, and zones of activity such as hospitals, retirement homes, stadiums, golf courses, racecourses, universities, exhibition centres, campsites and parks;
- zones where walk is closed on the paths: quarries, waste disposal sites, military areas, motor sports, ports (except marinas) and aerodromes.

Zones smaller than 1 ha are ignored.

## Filter

| Step | What it does | R93 |
|---|---|---|
| `drop_unnamed_loops` | Drops the unnamed loops (same source and target) that cars cannot use, that are not attached to another arc, or that are rural (Chemin, Sentier, Route empierrée) | 520 arcs |
| `filter_components` | Keeps the largest connected component (`components=0`), or the components of at least `components` nodes | 11,922 arcs |
| `drop_unnamed_deadends` | Drops the dead-end branches of unnamed rural arcs (Chemin, Sentier, Route empierrée) of at most `length` metres | 101,891 arcs in 83,651 dead ends |
| `fix_nature_velo` | Arcs that cars cannot use with a bike lane get the lane as restriction | 77 arcs |
| `fix_nature_accesvl` | Chemin, Route empierrée and bike paths that cars cannot use become Sentier | 6,367 arcs |
| `split_nature_detaillee` | Moves some values of `nature` and of the restriction (Bretelle, Rond-point, Escalier…) to `nature_detaillee` | 181,572 arcs with a detailed nature |
| `normalize_velo` | Makes the bike lanes coherent with traffic on the right on two-way streets, and gives bike paths a lane both ways | 7,454 lanes from the detailed nature |
| `set_vl_acces` | Car access: True, False or NA (restricted). Streets reserved to buses that are not open to cars are closed; a street open to cars with a bus reservation stays open. Open streets with a BD TOPO speed of 0 (barrier, private road…) and those only reachable through them become restricted | 6,409 restricted for a speed of 0, 25,592 outside the largest open component; 819,592 open, 68,575 closed, 95,602 restricted |
| `fix_speed` | No speed without car or bus access; speeds of 0 get the raw speed of the BD TOPO rules (by nature, importance and urban area); at least 10 km/h | 70,523 raw speeds, 51,880 raised to 10 km/h |
| `fix_lanes` | Lanes and width coherent with car access: at least 1 lane and 2 m a lane | 155,752 set to 1, 1,591 widths raised |
| `set_transit_acces` | Transit access: the car access, open on the streets reserved to buses | 514 opened |
| `set_walk_acces` | Walk access: closed on motorways, bretelles, ferries, bike paths and streets faster than 90 km/h; restricted as cars (without the speed 0 rule); paths restricted or closed in the zones of the parser | 889,628 open, 12,757 closed, 81,384 restricted |
| `set_bike_acces` | Bike access: the walk access, closed on stairs, open on every street with a bike lane | 10,440 stairs closed, 5,153 opened; 884,341 open |
| directions | `direction_vl`, `direction_tc`, `direction_velo`, `direction_pieton`: True one way along the geometry, False against it, NA both ways; bikes go both ways with a contraflow lane | |
| `unique_dir_for_no_acces` | Both ways where the mode has no access | car 427, bike 7,332, bus 156 |
| `add_bus_lanes_on_roads` | Streets open to cars with a bus reservation get a bus lane on the side of the buses | 452 streets |
| `bike_paths` | Dedicated bike paths along a road become bike lanes of the road, see below (`bike_paths=True`) | 11,733 sentiers flagged; 6,858 bike paths (821.7 km) and 1,251 connectors dropped on 4,092 of 12,263 paths between consecutive entries, 1,450 of 3,538 paths past one entry and 402 of 1,765 paths between points facing them; 11,476 lanes set; 223 roads opened to walk; 193 roads split to reconnect 1,020 nodes; 134 short bike paths left dropped |
| `bus_ways` | Roads reserved to buses along a road become bus lanes of the road, see below (`bus_ways=True`) | 320 bus ways (31.7 km) and 3 connectors dropped; 519 bus lanes set, 253 roads opened both ways to buses |
| `roundabouts` | The two one way branches between a road and a roundabout become one two way arc, see below (`roundabouts=True`) | 6,548 of 6,634 pairs of branches merged (5,879 triangles, 710 junctions found); 6,384 ring arcs split; 118 paths reconnected, 49 paths between two branches dropped |
| `dual_carriageways` | The two carriageways of dual carriageway roads move to their middle line, then the eyes, then the one way roads between two roundabouts, see below (`dual_carriageways=True`) | 2,274 sections of dual carriageways, 1,914 eyes and 50 pairs between two roundabouts; 3,236 junctions merged |
| `roundabouts_2` | Again, for the branches left at the ends of the carriageways (with `roundabouts=True` and `dual_carriageways=True`) | 1,251 of 1,348 pairs merged |
| `add_railways` | Adds the railways, set apart from the steps above, with the `nature` Ferroviaire: open to transit both ways, but for the service tracks, and closed to the other modes | 8,279 arcs |
| `merge_arcs` | Merges the arcs across nodes of degree 2, but for the stations, when their access, directions, nature, name, detailed nature, commune, BAN street id, and section and side of dual carriageway are the same, with the details of the other values in `lineaire` | 968,571 arcs merged into 704,794 |
| `drop_unnamed_loops` | Again, on the merged arcs, with the car access now known | 942 arcs |
| `add_tramways` | Describes the trams on the nearest parallel street, else on a footway with a street name (a pedestrian street), at most 20 m away, at the same level at this point and over at least 20 m: number of tracks and distance to the axis, on each side. The tram arcs stay | 455 arcs with a tram on the left, 242 on the right; 66.2 km of streets |
| `unique_cleabs` | One `cleabs` for each arc, when the steps above cut a BD TOPO arc between several arcs | 9,034 arcs shared theirs; 8,036 changed, 2,374 of them to a negative number |

The network of R93 has 703,852 arcs. The parser took about 6 s and the filter about 39 s, measured once on a laptop.

The merging steps cut some BD TOPO arcs at a new node; `unique_cleabs` then gives each arc its own id, see [Columns](columns.md#how-to-read-them). [Roundabouts, squares and service lanes](tutorials/special.md) shows how to find their results in the network.

## Bike paths along a road

Sentiers along a road are bike paths too: closed to cars, open to bikes, and within 40 m of a road of the same name or, without name, within 15 m of a road, over 80% of their length. They get the detailed nature Mixte and are transferred as the other bike paths, even when the road is closed to walk: the roads that get a sentier open to walk are opened to walk (`sentiers=False` turns this off). The sentiers that are not transferred get their detailed nature back. On R93, 11,733 sentiers are flagged.

The bike paths of BD TOPO (detailed nature Piste, Mixte or Voie verte, closed to cars) are often drawn beside a road, with their own crossings and side paths: the bike network and the road network have different topologies. Paths are compared instead of arcs, between the same pairs of road nodes on both networks:

1. A bike path that runs within 40 m of a road over at least 20 m, then away from it over at least 20 m (measured every 5 m), is cut at its last point within 40 m of the road: the part along the road can be transferred alone. The cuts of the bike paths that are not transferred are joined again.
2. Entries are the nodes of the bike paths on a road open to cars, or joined to one by a bike path shorter than 10 m (a connector), or a free bike path end closer than 10 m to it, or a cut of 1 joined to the nearest road node within 80 m.
3. Between two consecutive entries (no other entry on the bike path between them), the shortest path on the bike paths and the shortest path on the roads open to cars and bikes are computed, both undirected. The road path is searched only on the roads within 40 m of a bike path over their whole length: a farther road would fail the next step, a shorter road path drawn away from the bike path would hide a close one, and this small graph is much faster.
4. The road path is similar if it is at most 1.25 times longer than the bike path, within 40 m of it (Hausdorff distance), on the same level (the roads of the path on another position relative to the ground than the nearest bike path are 20 m long at most in all, as a short bridge is often coded on one network only), open to walk if the bike path is, and if at least half of its length gets a bike lane (see 5).
   A second pass compares, the same way, the paths that run past one entry and have a bike path not transferred yet: a bike path refused alone is often transferred with its neighbour, for example when the entry between them is the end of a dead end street.
   A path is not compared when it is the only link to a road: without it, this road would leave the network.
5. The bike paths of the similar paths are dropped, with the connectors left without bike path. Each road of the path that the bike path runs along (at most 30° apart, over at least half of the road) gets a bike lane on the side of the bike path, both ways, of the type of the bike path, with the median distance of the bike path to the road (`decalage`); a lane already on this side is kept. Bikes can then ride the road both ways, one way streets included: bike paths along a one way street are often built to give bikes a contraflow, and BD TOPO does not give the direction of the bike paths drawn apart from the road, which are taken as two way. On R93, 4,779 one way streets (BD TOPO arcs, before `merge_arcs`) become two way for bikes.
6. Paths and kept bike paths that met a dropped bike path between its ends are extended to the nearest road of the path: to its end if closer than 10 m, else to a new node that splits the road.
7. The bike paths left shorter than 20 m are dropped if they are a dead end, or if they join two roads open to cars and bikes and bikes can ride between their ends on the other arcs, in each direction the bike path is open to, at most 30 m longer (corner cuts). Links that give bikes a contraflow on one way streets are kept.

Before step 7, the bike paths of BD TOPO still left (not the sentiers) are compared once more, with other entries (`facing=False` turns this off). A bike path often leaves a road between two of its nodes, or ends on a side road, not on the road it runs along: each node of these bike paths is joined to the point facing it on the nearest road at most 20 m away (`facing_distance`) that runs in the same direction (30° at most apart). The road is cut there, unless one of its ends is closer than 10 m, and steps 3 to 6 are run again. The cuts that are not used are joined again. On R93, this transfers about 51 km more of the bike paths of BD TOPO; about 323 km are left, most of them on their own route.

The thresholds are the fields of `urbanstreets.bikepaths.BikePathOptions`, set with a dict: `BDTopoFilter(parser, schema, bike_paths={"max_ratio": 1.5})`. The cleabs of the dropped bike paths are logged at the DEBUG level.

## Roundabout branches

A road often meets a roundabout by two one way branches that leave it at a node V: an entry, that joins the ring at a node a, and an exit, that leaves the ring at a node b; the ring from b to a is the third side of a triangle. The roundabout is kept, the two branches become one two way arc:

1. The rings are the connected arcs of detailed nature Rond-point open to cars. Branches are followed from the ring, for all of them at once, while the node reached has two arcs open to cars (at most 20 arcs).
2. A pair is a node V joined to the same ring by exactly one entry and one exit, one way, and by no other branch. V has an approach road open both ways (a triangle) or several other roads (a junction); approach roads one way only are left for the merging of dual carriageways. On R93: 5,879 triangles, 710 junctions and 45 one way approaches.
3. A pair is merged when no other road open to cars meets the ring between b and a, the longest branch is at most 100 m long, or the branches are close all along (mean distance at most 12 m: `long_distance`), the branches are within 40 m of each other (Hausdorff distance), and all their arcs have the same access (car, bus, bike, walk) and both branches have the same levels, such as a bridge under both. Above these limits of length and distance, a wide splitter island is merged all the same when its branches leave V side by side (at most 40° between them: `wide_angle`), within 20 m in mean and 60 m at most (`wide_mean`, `wide_distance`); the loops around a car park or a housing estate, whose branches leave V in other directions, are not.
4. The new arc goes from V along the middle line of the branches (`geometryhelpers.median_line`: the points at the same fractions of their length, with Z) to the point P where it first crosses the ring between b and a: the end of the middle line, the middle of a and b, is often inside the roundabout. A middle line that does not cross the ring stops at the projection of its end on the ring. The ring arc is split at P (`geometryhelpers.line_substrings`), unless a node of the ring is within 3 m.
5. The new arc gets the attributes of the arc of the entry at V, its cleabs too, the level of the longest part of the branches (a short bridge is lost), the lowest speed of the branches, the sum of their lanes and widths, and for each mode the directions of both branches (both ways for cars). The right side of the entry, in the direction of traffic, gives the bike lane of its right side, and the right side of the exit the lane of its left side; the inner side of a branch is used when its right side has none. The addresses of the branches are dropped.
6. Paths that met a branch between its ends are extended to the new arc, split at their point (or joined to V or P within 3 m). A path between the two branches, across the island, now joins a node to itself: it is dropped.

The new arc of a triangle is then merged with its approach road by `merge_arcs`. On R93, the new arcs are about 0.93 times as long as the mean of their branches (median); on a sample of shortest car paths from 40 merged nodes V (within 5 km), no node kept became unreachable, and the paths are about 13 m longer in median, as a car now rides part of the ring between b and P, or P and a.

The thresholds are the fields of `urbanstreets.roundabouts.RoundaboutOptions`, set with a dict: `BDTopoFilter(parser, schema, roundabouts={"max_length": 50, "wide_angle": 0})`; `wide_angle=0` keeps the limits strict. The cleabs of the dropped branches and paths are logged at the DEBUG level.

## Bus ways along a road

The roads reserved to buses (closed to cars and open to buses, not bike paths) that run along a road open to buses are transferred as the bike paths, with the same rules and thresholds, without the walk rule and without dropping the short ways left (`bus_ways={"max_distance": 30}` sets the thresholds, as the fields of `BikePathOptions`). The road gets a bus lane on the side of the bus way (`voie_bus_gauche`, `voie_bus_droit`: `{type, sens, decalage}`, `type` `Bus`), in the direction of the nearest bus way; the road becomes two way for buses when the lane is two way or runs against the direction of the road. A street open to cars with a bus reservation (`reserve_aux_bus`) is not a bus way: it stays a car street, with a bus lane on the side of the buses (the right side along the geometry, the left side against it, both sides for both ways). On R93, 452 streets get such a lane, and 320 bus ways (31.7 km) become bus lanes.

## Dual carriageways

BD TOPO draws each carriageway of a road with a central reservation as its own one way line, with `chaussee_separee`. Both are moved to their middle line, as two one way arcs of opposite directions on the same geometry, so that a road has one geometry while the network keeps the same turns:

1. Carriageways are the one way roads open to cars with `chaussee_separee` and a name, or a link to a named road (`liens_vers_route_nommee`) when they have no name, outside rings, bretelles and motorways (`type_autoroutier`). They are joined into chains through the nodes where one carriageway arc enters and one leaves, with the same name (the named road when one has no name), broken at the turns sharper than 60° (the U-turns that join both carriageways at their ends).
2. Two chains of the same road and opposite directions are paired where they stay within 40 m of each other, measured every 10 m (`geometryhelpers.distance_profile`). A paired run shorter than 20 m on either chain, or whose lengths differ by more than 1.25 times, is refused; a part of a chain is paired once.
3. A run ends at an existing node of its chain within 10 m, else the arc is cut there. A run never ends on a ring node: a carriageway that reaches a roundabout stops at the node before it, its last arcs are left to the second pass of roundabout branches (`roundabouts_2`). The two nodes where both sides stop before the same roundabout become one, so that this pass finds a pair.
4. Both runs are replaced by their middle line (`geometryhelpers.median_line`, with Z), as two one way arcs, each one cut at the nodes of its own side: a car changes direction only at a junction that links both carriageways, as before. Each arc keeps the attributes of the carriageway arc it replaces (speed, lanes, width, bike and bus lanes, the sides swapped when it runs against the middle line) and gets `double_chaussee`: `id` of the section, the same for both directions, `debut` and `fin` along the middle line, `cote` and `decalage`, the median distance of the carriageway to the middle line.
5. Side roads end on the middle line: their last point moves there, without adding a segment. A node met by a single side road moves where the road, continued straight, crosses the middle line. The nodes of the same side closer than 3 m along the middle line become one; the two nodes of a junction joined by an arc open to cars of at most 40 m, one way or not, become one, and the arc between them is dropped, as the U-turns that become loops. Ring nodes never move.
6. A second pass merges the eyes, a road split around an island: two one way branches of opposite directions from a node to the same node, or to two nodes joined by an arc of at most 15 m, with or without `chaussee_separee` and names, each one at most 300 m long, within 40 m of each other along both branches, lengths within 1.25 times, of an elongated shape (not a loop back to the start), without two different names, without any node inside the island, and whose ends are not nodes of the arcs merged by the first pass. An eye whose middle line is at most 40 m long (`eye_two_way`) becomes one two way arc, without `double_chaussee`.
7. A third pass merges the two one way roads of opposite directions between the same two roundabouts, within 40 m of each other (Hausdorff distance), lengths within 1.25 times, without two different names, when neither road is in another such pair; their ring nodes do not move.

On R93, 2,274 sections of dual carriageways, 1,914 eyes and 50 pairs between two roundabouts are merged, and 3,236 junctions become one node; then `roundabouts_2` merges 1,251 more pairs of roundabout branches. `merge_arcs` merges the arcs of the same section and side.

The thresholds are the fields of `urbanstreets.dualcarriageways.DualCarriagewayOptions`, set with a dict: `BDTopoFilter(parser, schema, dual_carriageways={"max_distance": 30})`; `eyes=False` and `rings=False` skip the second and third passes. The defaults shared by several steps are in `urbanstreets.thresholds`.

## Inspection of the merging steps

`BDTopoFilter(parser, schema, inspect=True)` keeps, in `inspection`, two tables of each merging step that ran (`bike_paths`, `bus_ways`, `roundabouts`, `dual_carriageways`, `roundabouts_2`), to check the results on a map. The table of the step has one row per cleabs that the step looked at, dropped or added, with its geometry before the step. Its status is the first that applies of `fusionne` (in a merged candidate: a bike path or bus way between two road nodes, a pair of roundabout branches, a pair of carriageway sections), `refuse` (in refused candidates only, with the reason as in the log: `too_far`, `length`, `ratio`…), `modifie` (dropped and added again), `supprime` and `ajoute`; `refus` keeps every refusal of the cleabs and `groupe` the candidate of the status, shared by the arcs of a pair or of a path. The table `<step>_nouveau` has the new geometries, one row per cleabs. `urbanstreets.inspection.summary` counts the rows by step, pass, status and reason; each table can be written as a layer of a geopackage. The network is the same with or without inspection.

## Troncons

`troncons` lists the BD TOPO arcs of a street, with their positions. It is NA when the street is made of its own `cleabs` on its whole length, so that a map shows only the streets made of several arcs or of parts of arcs.
