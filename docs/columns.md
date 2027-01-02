# Columns

The columns of a network, with the description written in the metadata of each Parquet field (in French, as the column names), and its unit or the BD TOPO column it comes from. `provenancehelpers.read_columns(path)` reads the same text from a file, and cataloghelpers shows it in the README of a dataset.

## Columns of the network

Written by `BDTopoFilter`:

```{include} _generated/columns.md
```

## Columns added by `Streets`

Written by `Streets.add_islands`, `Streets.add_right_of_way`, `Streets.add_sidewalks`, `Streets.add_profiles` and `Streets.apply_corrections`, and saved by `Streets.to_parquet`:

```{include} _generated/streets_columns.md
```

They are explained in [Facades and right-of-way](tutorials/facades.md) and [Roundabouts, squares and service lanes](tutorials/special.md).

## How to read them

**Sides.** Left (`gauche`) and right (`droite`, `droit`) are those of the geometry, from its first point to its last one.

**Access.** `True` is open, `False` closed, NA restricted: a private road, a barrier, a street that is only reached through them.

- Cars: BD TOPO gives a speed of 0 to the streets that cars cannot use. They are restricted for cars and buses, not for walk and bikes.
- Transit (`acces_tc`): the access of cars, open on the streets reserved to buses, and on the railways but for the service tracks. The modes `"bus"`, `"train"`, `"tramway"`, `"metro"` and `"funiculaire"` of `Streets` are its parts.
- Walk: closed on motorways, bretelles, ferries, bike paths, streets faster than 90 km/h, and on the paths inside quarries, military areas, ports…; restricted with a restricted car access, and on the paths inside cemeteries, hospitals, parks…
- Bikes: the access of walk, closed on stairs, open on every street with a bike lane.

**Direction.** `True` is one way along the geometry, `False` against it, NA both ways. Bikes go both ways on a one way street with a contraflow lane, marked or not.

**Merged arcs.** An arc is often made of several BD TOPO arcs, listed in `troncons`. A column keeps one value for the whole arc: the value of the longest part, or `True` if it is true on a part of it. `lineaire` has the details, see [Reading the file](tutorials/reading.md#values-along-an-arc). `restriction` keeps the smallest height, weight, width and length allowed along the arc.

**Ids.** `cleabs` is a unique id of the arc in the network, and nearly always a BD TOPO id. The merging steps cut some BD TOPO arcs at a new node, so that several arcs hold a part of the same one. An arc is named, in this order, by:

1. the smallest `cleabs` of its BD TOPO arcs that are not cut between several arcs;
2. when it is only made of parts, the smallest `cleabs` of which it has the longest part among such arcs;
3. a negative number (-1, -2…) when no `cleabs` is left: 2,374 of the 703,852 arcs of R93, half of them shorter than 12 m. These numbers change with each run of the filter.

To join data of BD TOPO, use `troncons`, which lists all the BD TOPO arcs of an arc and is always filled for the negative numbers. The sub-arcs of `split_linear` keep the `cleabs` of their arc: it is not unique there.

**Right-of-way.** `emprise_gauche` and `emprise_droite` are in decimetres (62 is 6.2 m). `lineaire` has their segments along the arc, and stops at the junctions: the width of a junction is not stored. A slanted segment has its widths at both ends in `bouts`, and `valeur` is the one of its middle, which `split_linear` gives to its sub-arc. An arc with a `place_id` is in a square, its widths are only those of the carriageway. `etat_emprise_gauche` and `etat_emprise_droite` tell where the widths come from: `"estimée"` (facades and images), `"cadastre"` (blocks), `"corrigée"` or `"validée"` (by hand). `emprise_place` is a second geometry column: give its name to read it, the main geometry stays the axis.

**Railways.** Their `nature` is `Ferroviaire`. They share no node with the streets: a tram along a street is an arc of its own. BD TOPO gives them no direction and no speed, few names, and most tunnels of the Marseille metro are missing. `nombre_de_voies` is their number of tracks. `gare_debut` and `gare_fin` name the station at the ends of an arc.

**Speeds.** `vitesse_moyenne_vl` is at least 10 km/h on every street open to cars or buses. Restricted and bus only streets have no speed in BD TOPO: they get the one of its rules (by nature, importance and urban area).

**Structs in QGIS.** GDAL reads the fields of a struct as simple fields (`restriction.hauteur`, `adresse_gauche.identifiant_voie_ban`…), and the lists of `lineaire` and `adresse_gauche.numeros` as JSON text.

The rules of each column are in [Steps of the parser and the filter](steps.md).
