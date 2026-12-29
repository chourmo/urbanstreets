# Columns

The columns of a network, with the description written in the metadata of each Parquet field (in French, as the column names), and its unit or the BD TOPO column it comes from. `provenancehelpers.read_columns(path)` reads the same text from a file, and cataloghelpers shows it in the README of a dataset.

## Columns of the network

Written by `BDTopoFilter`:

```{include} _generated/columns.md
```

## Columns added by `Streets`

Written by `Streets.add_facades` and `Streets.add_islands`, and saved by `Streets.to_parquet`:

```{include} _generated/streets_columns.md
```

They are explained in [Facades and right-of-way](tutorials/facades.md) and [Roundabouts, squares and service lanes](tutorials/special.md).

## How to read them

**Sides.** Left (`gauche`) and right (`droite`, `droit`) are those of the geometry, from its first point to its last one.

**Access.** `True` is open, `False` closed, NA restricted: a private road, a barrier, a street that is only reached through them.

- Cars: BD TOPO gives a speed of 0 to the streets that cars cannot use. They are restricted for cars and buses, not for walk and bikes.
- Buses: the access of cars, open on the streets reserved to buses.
- Walk: closed on motorways, bretelles, ferries, bike paths, streets faster than 90 km/h, and on the paths inside quarries, military areas, ports…; restricted with a restricted car access, and on the paths inside cemeteries, hospitals, parks…
- Bikes: the access of walk, closed on stairs, open on every street with a bike lane.

**Direction.** `True` is one way along the geometry, `False` against it, NA both ways. Bikes go both ways on a one way street with a contraflow lane, marked or not.

**Merged arcs.** An arc is often made of several BD TOPO arcs, listed in `troncons`. A column keeps one value for the whole arc: the value of the longest part, or `True` if it is true on a part of it. `lineaire` has the details, see [Reading the file](tutorials/reading.md#values-along-an-arc). `restriction` keeps the smallest height, weight, width and length allowed along the arc.

**Ids.** `cleabs` is a BD TOPO id, to join other data. It is unique in the parser and without the merging steps, not in the network: these steps cut some BD TOPO arcs at a new node, and each part keeps the `cleabs` of the arc. On R93, 9,034 of the 703,852 arcs share theirs with another part, never with an arc drawn over them:

- 5,036 are parts of a roundabout ring, cut nearly always where the merged entry and exit now meet it (`roundabouts`);
- 3,548 are parts of a road merged with its other carriageway, or of an arc cut where the merged section starts or ends (`dual_carriageways`);
- 450 are other arcs, such as roads cut where a bike path or a bus way now meets them (`bike_paths`, `bus_ways`).

Use the index of the GeoDataFrame to tell the arcs apart.

**Speeds.** `vitesse_moyenne_vl` is at least 10 km/h on every street open to cars or buses. Restricted and bus only streets have no speed in BD TOPO: they get the one of its rules (by nature, importance and urban area).

**Structs in QGIS.** GDAL reads the fields of a struct as simple fields (`restriction.hauteur`, `adresse_gauche.identifiant_voie_ban`…), and the lists of `lineaire` and `adresse_gauche.numeros` as JSON text.

The rules of each column are in [Steps of the parser and the filter](steps.md).
