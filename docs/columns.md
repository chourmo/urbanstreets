# Columns

The columns of a network written by `BDTopoFilter`, with the description written in the metadata of each Parquet field (in French, as the column names), and its unit or the BD TOPO column it comes from. The files carry the same text: `provenancehelpers.read_columns(path)` reads it, and cataloghelpers shows it in the README of a dataset.

```{include} _generated/columns.md
```

The values that may change along a merged arc have their details in `lineaire`, see [Reading the file](tutorials/reading.md).
