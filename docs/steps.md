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
| `merge_arcs` | Merges the arcs across nodes of degree 2 when their access, directions, nature, name, detailed nature, commune and BAN street id are the same, with the details of the other values in `lineaire` | 984,422 arcs merged into 740,148 |
| `drop_unnamed_loops` | Again, on the merged arcs, with the car access now known | 124 arcs |

The network of R93 has 740,024 arcs. The parser took about 4 s and the filter about 8 s, measured once on a laptop.
