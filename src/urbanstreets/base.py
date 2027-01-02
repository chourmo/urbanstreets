import logging

import pandas as pd
import pandasgraph as pg

from urbanstreets.schema import BDTopoRouteSchema
from urbanstreets.utils import column_subset


class BDTopoData:
    """Methods shared by BDTopoParser and BDTopoFilter, on self.data and self.schema"""

    data: pd.DataFrame
    schema: BDTopoRouteSchema

    # the logger of the class: urbanstreets.parser or urbanstreets.filter
    logger: logging.Logger = logging.getLogger("urbanstreets")

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        crs = self.data.crs.to_string() if self.data.crs else None
        return f"{type(self).__name__}({len(self)} arcs, crs={crs!r})"

    def _log_dropped(self, step: str, before: int, detail: str = "") -> None:
        """Log the arcs dropped by a step, from the number of arcs before"""
        dropped = before - len(self.data)
        self.logger.info(
            "%s: %d arcs dropped%s, %d left", step, dropped, detail, len(self.data)
        )

    def update_dataframe_attrs(self) -> None:
        """Add attributes to dataframe"""
        attrs = self.schema.attrs()
        # add crs to attrs
        attrs["crs"] = self.data.crs.to_string() if self.data.crs else None
        provenance = getattr(self, "provenance", None)
        if provenance is not None:
            attrs["provenance"] = provenance
        self.data.attrs.update(attrs)

    def schema_mask(self, to_mask: dict | str) -> pd.Series:
        """Return a boolean mask based on schema dict

        Arguments:
            - to_mask : a dict of column: value or list of values, or the name of
              such a dict in the schema. A row is True if one of the columns has
              one of its values. Columns missing from the data are ignored.
        """
        if isinstance(to_mask, str):
            _d = getattr(self.schema, to_mask)
        elif isinstance(to_mask, dict):
            _d = to_mask
        else:
            raise TypeError("to_mask must be a string or a dict")

        mask = None
        for col, values in column_subset(self.data.columns, _d):
            if isinstance(values, str):
                new_mask = self.data[col] == values
            elif isinstance(values, list):
                new_mask = self.data[col].isin(values)
            else:
                raise TypeError(f"values of {col} must be a str or a list")
            if mask is None:
                mask = new_mask
            else:
                mask |= new_mask

        if mask is None:
            raise ValueError(f"none of the columns of {to_mask} are in the data")
        return mask.astype("boolean[pyarrow]")

    def is_unnamed(self) -> pd.Series:
        """Return a boolean mask if edge is unnamed (no name on left and right)"""
        return self.data[self.schema.nom_rue].isna()

    def graph(self, mask=None) -> pg.PandasGraph:
        """Create a graph, optionally on a subset of data"""
        return pg.PandasGraph.from_frame(
            self.data, self.schema.source, self.schema.target, mask=mask
        )
