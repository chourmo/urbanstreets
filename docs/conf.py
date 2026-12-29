"""Sphinx configuration of the urbanstreets documentation"""

from importlib.metadata import version as _version
from pathlib import Path

from urbanstreets.columns import COLUMNS, STREETS_COLUMNS

project = "urbanstreets"
author = "chourmo"
copyright = "chourmo"
release = _version("urbanstreets")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "numpydoc",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "_generated"]

# signatures with their type hints, descriptions from the numpydoc sections
autodoc_typehints = "signature"
autodoc_member_order = "bysource"
numpydoc_show_class_members = False
# every parameter documented, and only existing ones
numpydoc_validation_checks = {"PR01", "PR02", "GL08"}
# private members, the methods documented by their class, and the schema, a
# dataclass whose fields are described in its docstring
numpydoc_validation_exclude = {
    r"\._[a-z]",
    r"\.__init__$",
    r"\.__new__$",
    r"BDTopoRouteSchema$",
}

# the README links to CHANGELOG.md, a page of these docs
myst_heading_anchors = 3
suppress_warnings = ["myst.xref_missing"]

html_theme = "pydata_sphinx_theme"
html_title = f"urbanstreets {release}"
html_theme_options = {
    "github_url": "https://github.com/chourmo/urbanstreets",
    "navigation_with_keys": False,
}


def _columns_table(file: str, columns: dict) -> None:
    """Write a table of columns, from urbanstreets.columns, the documentation
    written in the files: one source for both"""
    rows = ["| Column | Description | Unit or BD TOPO column |", "|---|---|---|"]
    for name, doc in columns.items():
        extra = doc.get("unit") or (
            f"`{doc['source_column']}`" if "source_column" in doc else ""
        )
        rows.append(f"| `{name}` | {doc['description']} | {extra} |")
    folder = Path(__file__).parent / "_generated"
    folder.mkdir(exist_ok=True)
    (folder / file).write_text("\n".join(rows) + "\n", encoding="utf-8")


_columns_table(
    "columns.md", {k: v for k, v in COLUMNS.items() if k not in STREETS_COLUMNS}
)
_columns_table("streets_columns.md", STREETS_COLUMNS)
