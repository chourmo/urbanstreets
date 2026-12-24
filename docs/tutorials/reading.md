# Reading the file

The network is one GeoParquet file. It can be read without `Streets`, for maps
and statistics, by part of its columns or of its area. Its footer holds the
provenance of the file and the description of each column. The code blocks of
this page run one after the other, in a folder with the file `streets.parquet`
of [From the geopackage to the network](network.md).

## Read the columns needed

`from_geoparquet_safe` reads the file into a GeoDataFrame, with pyarrow dtypes
and the attrs of the file. `columns` reads only some columns (the geometry is
always read), and `bbox` only the streets that intersect a box, in Lambert 93:
on a region, both make reading faster.

```python
from urbanstreets.utils import from_geoparquet_safe

bike = from_geoparquet_safe(
    "streets.parquet",
    columns=["nom_voie", "acces_velo", "amenagement_cyclable_droit"],
    bbox=(890_000, 6_249_900, 890_400, 6_250_100),
)
print(bike)
```

Some columns are structs, as the bike lanes `{type, sens}`: their fields are
read with the `struct` accessor of pandas:

```python
lanes = bike["amenagement_cyclable_droit"].struct.field("type")
print(lanes.value_counts())
```

Without urbanstreets, geopandas reads the file with the same options: pyarrow
dtypes, needed for the struct and list columns, and without the pandas
metadata of the file, needed when reading a part of the columns:

```python
import geopandas as gpd
import pandas as pd

names = gpd.read_parquet(
    "streets.parquet",
    columns=["nom_voie", "geometry"],
    to_pandas_kwargs={"types_mapper": pd.ArrowDtype, "ignore_metadata": True},
    use_pandas_metadata=False,
)
print(names.crs.to_epsg())
```

## Provenance and columns

The footer of the file holds its provenance and the description of its
columns, read with [provenancehelpers](https://github.com/chourmo/provenancehelpers)
from the footer only, without reading the data:

```python
import provenancehelpers as ph

provenance = ph.read_provenance("streets.parquet")
print(provenance["producer"])
print(provenance["sources"])

columns = ph.read_columns("streets.parquet")
print(columns["acces_velo"]["description"])
```

The descriptions are also given in [Columns](../columns.md).

## Values along an arc

Arcs are merged across the crossings where nothing changes for routing, so a
merged arc can have values that change along it: the width, a bike lane on a
part of the arc, a height restriction under a bridge… Each column keeps one
value for the arc (the value on the longest length, or `True` if true on a part
of it), and the `lineaire` column gives the details: one field for each of
these columns, NA if its value does not change, else a list of rules
`{valeur, entre: [debut, fin]}`, the value between two positions along the
geometry, from 0 to 1.

```python
streets = from_geoparquet_safe("streets.parquet")
changing = streets.loc[streets["lineaire"].notna()]
first = changing["lineaire"].iloc[0]
print({name: rules for name, rules in first.items() if rules is not None})
```

`split_linear` splits these arcs into sub-arcs, one for each part with the same
values, with their geometry and length; new nodes are added where they are cut.
`troncons=True` also cuts at the ends of every BD TOPO arc of a merged arc:

```python
import urbanstreets as us

parts = us.split_linear(streets)
print(len(streets), "arcs,", len(parts), "sub-arcs")
print(parts[["arc", "longueur", "largeur_de_chaussee", "source", "target"]])

troncons = us.split_linear(streets, troncons=True)
print(len(troncons), "sub-arcs at the ends of the BD TOPO arcs")
```

The `arc` column gives the index label of the arc of each sub-arc.
