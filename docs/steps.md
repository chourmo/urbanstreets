# Steps of the parser and the filter

`BDTopoParser` and `BDTopoFilter` run their steps in the order of this page. Each step logs what it reads, drops or changes at the INFO level (see {func}`urbanstreets.report`). The counts given here are those of the report on the geopackage of Provence-Alpes-Côte d'Azur (R93, edition 2026-03-15), with the default options. They depend on the edition: they show the size of each step, not a reference.

## Parser

| Step | What it does | R93 |
|---|---|---|
| `read` | Reads the `troncon_de_route` layer, keeping the arcs in service (`etat_de_l_objet`), without the DFCI tracks and, unless `rural=True`, without the non urban Sentier, Chemin and Escalier that have no address name | 1,098,102 arcs of the 1,587,511 of the layer |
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
| `drop_unnamed_loops` | Drops the unnamed loops (same source and target) that cars cannot use, or that are not attached to another arc | 168 arcs |
| `filter_components` | Keeps the largest connected component (`components=0`), or the components of at least `components` nodes | 11,934 arcs |
| `drop_unnamed_deadends` | Drops the dead-end branches of unnamed rural arcs (Chemin, Sentier, Route empierrée) of at most `length` metres | 101,578 arcs in 83,367 dead ends |
| `fix_nature_velo` | Arcs that cars cannot use with a bike lane get the lane as restriction | 77 arcs |
| `fix_nature_accesvl` | Chemin, Route empierrée and bike paths that cars cannot use become Sentier | 6,367 arcs |
| `split_nature_detaillee` | Moves some values of `nature` and of the restriction (Bretelle, Rond-point, Escalier…) to `nature_detaillee` | 182,119 arcs with a detailed nature |
| `normalize_velo` | Makes the bike lanes coherent with traffic on the right on two-way streets, and gives bike paths a lane both ways | 7,454 lanes from the detailed nature |
| `set_vl_acces` | Car access: True, False or NA (restricted). Open streets with a BD TOPO speed of 0 (barrier, private road…) and those only reachable through them become restricted | 6,417 restricted for a speed of 0, 25,699 outside the largest open component; 819,579 open, 69,027 closed, 95,816 restricted |
| `fix_speed` | No speed without car or bus access; speeds of 0 get the raw speed of the BD TOPO rules (by nature, importance and urban area); at least 10 km/h | 70,630 raw speeds, 51,986 raised to 10 km/h |
| `fix_lanes` | Lanes and width coherent with car access: at least 1 lane and 2 m a lane | 156,402 set to 1, 1,583 widths raised |
| `set_transit_acces` | Transit access: the car access, open on the streets reserved to buses | 965 opened |
| `set_walk_acces` | Walk access: closed on motorways, bretelles, ferries, bike paths and streets faster than 90 km/h; restricted as cars (without the speed 0 rule); paths restricted or closed in the zones of the parser | 890,103 open, 12,757 closed, 81,562 restricted |
| `set_bike_acces` | Bike access: the walk access, closed on stairs, open on every street with a bike lane | 10,440 stairs closed, 5,153 opened; 884,816 open |
| directions | `direction_vl`, `direction_tc`, `direction_velo`, `direction_pieton`: True one way along the geometry, False against it, NA both ways; bikes go both ways with a contraflow lane | |
| `unique_dir_for_no_acces` | Both ways where the mode has no access | car 749, bike 7,332, bus 156 |
| `bike_paths` | Dedicated bike paths along a road become bike lanes of the road, see below (`bike_paths=True`) | 4,702 bike paths (627 km) and 330 connectors dropped on 2,988 of 5,051 paths between consecutive entries and 1,100 of 2,305 paths past one entry; 8,665 lanes set; 92 roads split to reconnect 407 nodes; 14 short bike paths left dropped |
| `roundabouts` | The two one way branches between a road and a roundabout become one two way arc, see below (`roundabouts=True`) | 6,171 of 6,642 pairs of branches merged (5,894 triangles, 704 junctions found); 6,015 ring arcs split; 207 paths reconnected, 69 paths between two branches dropped |
| `merge_arcs` | Merges the arcs across nodes of degree 2 when their access, directions, nature, name, detailed nature, commune and BAN street id are the same, with the details of the other values in `lineaire` | 978,841 arcs merged into 717,185 |
| `drop_unnamed_loops` | Again, on the merged arcs, with the car access now known | 266 arcs |

The network of R93 has 716,919 arcs (732,849 with `roundabouts=False`, 740,024 without bike paths either). The parser took about 4 s and the filter about 19 s (18 s with `roundabouts=False`, 8 s without bike paths either), measured once on a laptop.

## Bike paths along a road

The bike paths of BD TOPO (detailed nature Piste, Mixte or Voie verte, closed to cars) are often drawn beside a road, with their own crossings and side paths: the bike network and the road network have different topologies. Paths are compared instead of arcs, between the same pairs of road nodes on both networks:

1. Entries are the nodes of the bike paths on a road open to cars, or joined to one by a bike path shorter than 10 m (a connector), or a free bike path end closer than 10 m to it.
2. Between two consecutive entries (no other entry on the bike path between them), the shortest path on the bike paths and the shortest path on the roads open to cars and bikes are computed, both undirected. The road path is searched only on the roads within 30 m of a bike path over their whole length: a farther road would fail the next step, a shorter road path drawn away from the bike path would hide a close one, and this small graph is much faster.
3. The road path is similar if it is at most 1.25 times longer than the bike path, within 30 m of it (Hausdorff distance), on the same level (the roads of the path on another position relative to the ground than the nearest bike path are 20 m long at most in all, as a short bridge is often coded on one network only), open to walk if the bike path is, and if at least half of its length gets a bike lane (see 4).
   A second pass compares, the same way, the paths that run past one entry and have a bike path not transferred yet: a bike path refused alone is often transferred with its neighbour, for example when the entry between them is the end of a dead end street.
4. The bike paths of the similar paths are dropped, with the connectors left without bike path. Each road of the path that the bike path runs along (at most 30° apart, over at least half of the road) gets a bike lane on the side of the bike path, both ways, of the type of the bike path; a lane already on this side is kept. Bikes can then ride the road both ways, one way streets included: bike paths along a one way street are often built to give bikes a contraflow, and BD TOPO does not give the direction of the bike paths drawn apart from the road, which are taken as two way. On R93, about 3,600 merged arcs (219 km) of one way streets become two way for bikes, 1,012 of them on separate carriageways.
5. Paths and kept bike paths that met a dropped bike path between its ends are extended to the nearest road of the path: to its end if closer than 10 m, else to a new node that splits the road.
6. The bike paths left shorter than 20 m are dropped if they are a dead end, or if they join two roads open to cars and bikes and bikes can ride between their ends on the other arcs, in each direction the bike path is open to, at most 30 m longer (corner cuts). Links that give bikes a contraflow on one way streets are kept.

The thresholds are the fields of `urbanstreets.bikepaths.BikePathOptions`, set with a dict: `BDTopoFilter(parser, schema, bike_paths={"factor": 1.5})`. The cleabs of the dropped bike paths are logged at the DEBUG level.

## Roundabout branches

A road often meets a roundabout by two one way branches that leave it at a node V: an entry, that joins the ring at a node a, and an exit, that leaves the ring at a node b; the ring from b to a is the third side of a triangle. The roundabout is kept, the two branches become one two way arc:

1. The rings are the connected arcs of detailed nature Rond-point open to cars. Branches are followed from the ring, for all of them at once, while the node reached has two arcs open to cars (at most 20 arcs).
2. A pair is a node V joined to the same ring by exactly one entry and one exit, one way, and by no other branch. V has an approach road open both ways (a triangle) or several other roads (a junction); approach roads one way only are left for the merging of dual carriageways. On R93: 5,894 triangles, 704 junctions and 44 one way approaches.
3. A pair is merged when no other road open to cars meets the ring between b and a, the longest branch is at most 100 m long, the branches are within 30 m of each other (Hausdorff distance), and all their arcs have the same access (car, bus, bike, walk) and are on the ground level.
4. The new arc goes from V along the middle line of the branches (`geometryhelpers.median_line`: the points at the same fractions of their length, with Z) to the point P where it first crosses the ring between b and a: the end of the middle line, the middle of a and b, is often inside the roundabout. A middle line that does not cross the ring stops at the projection of its end on the ring. The ring arc is split at P (`geometryhelpers.line_substrings`), unless a node of the ring is within 3 m.
5. The new arc gets the attributes of the arc of the entry at V, its cleabs too, the lowest speed of the branches, the sum of their lanes and widths, and for each mode the directions of both branches (both ways for cars). The right side of the entry, in the direction of traffic, gives the bike lane of its right side, and the right side of the exit the lane of its left side; the inner side of a branch is used when its right side has none. The addresses of the branches are dropped.
6. Paths that met a branch between its ends are extended to the new arc, split at their point (or joined to V or P within 3 m). A path between the two branches, across the island, now joins a node to itself: it is dropped.

The new arc of a triangle is then merged with its approach road by `merge_arcs`. On R93, the new arcs are about 0.93 times as long as the mean of their branches (median); on a sample of shortest car paths from 40 merged nodes V (within 5 km), no node kept became unreachable, and the paths are about 13 m longer in median, as a car now rides part of the ring between b and P, or P and a.

The thresholds are the fields of `urbanstreets.roundabouts.RoundaboutOptions`, set with a dict: `BDTopoFilter(parser, schema, roundabouts={"max_length": 50})`. The cleabs of the dropped branches and paths are logged at the DEBUG level.
