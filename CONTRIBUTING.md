# Guidelines for contribution

1. Clone the repo
2. Install [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just) if you don't have them already
3. Install package in editable mode with development dependencies: `uv sync --group dev` (or `uv sync --all-groups` for all dependency groups)
4. If you are fixing a bug, first add a failing test
5. Make changes
6. Verify that all tests pass by running `just test` from the package root directory
7. Format the code by running `just format`
8. Make a pull request with a summary of the changes

Run `just --list` to see all available recipes.

## Supported Python versions

MIKE IO follows [SPEC 0](https://scientific-python.org/specs/spec-0000/), the Scientific
Python ecosystem's support policy (which superseded [NEP 29](https://numpy.org/neps/nep-0029-deprecation_policy.html)):

- **Python versions** are supported for **36 months** after their release, then dropped.
- **Core dependencies** (NumPy, pandas, SciPy, …) are supported for **24 months** after release.

In practice this means the minimum supported Python tracks the SPEC 0 schedule rather than
the latest end-of-life date. When raising the floor, update `requires-python`, the
`python_version` under `[tool.mypy]`, the Python classifiers in `pyproject.toml`, and the
CI matrices in `.github/workflows/`. Dropping a Python version is a routine, scheduled
change — not a breaking feature removal — and it lets us adopt dependency releases that
require a newer interpreter.

## Docstrings

A docstring is read in three places: rendered in the [API reference](https://dhi.github.io/mikeio/api/),
as plain text in `help()` and editor hover, and as source by anyone (or any coding agent)
reading the installed package. Write it to work in all three.

Docstrings follow [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html), parsed by
quartodoc, with Markdown rather than reStructuredText inside.

A complete docstring, for `mikeio.Dataset.isel`:

````python
def isel(
    self,
    idx: IndexType = None,
    *,
    time: IndexType = None,
    x: IndexType = None,
    y: IndexType = None,
    z: IndexType = None,
    element: IndexType = None,
    node: IndexType = None,
    layer: IndexType = None,
    frequency: IndexType = None,
    direction: IndexType = None,
    axis: int | str = 0,
) -> Dataset:
    """Return a new Dataset selected by 0-based integer index along one dimension.

    Name the dimension with its keyword, such as `time` or `element`; which
    dimensions exist depends on the geometry, and [](`mikeio.Dataset.dims`) lists
    them. A single index drops the dimension; a list, range or slice keeps it.
    Select along one dimension per call, except `x` and `y` together on a Grid2D,
    and then only if `x` keeps its dimension: the two are applied in order, so a
    scalar `x` drops x and `y` is no longer present.

    Parameters
    ----------
    idx
        Index or indices along `axis`. The dimension keywords say the same more
        clearly.
    time
        Timestep index or indices. Negative values count from the last timestep.
    x
        Index or indices along x of a Grid1D, Grid2D or Grid3D.
    y
        Index or indices along y of a Grid2D or Grid3D.
    z
        Index or indices along z of a Grid3D.
    element
        Element index or indices of a flexible mesh or an area spectrum.
    node
        Node index or indices of a line spectrum.
    layer
        No geometry has a layer dimension, so this raises an error. Select layers
        with the `layers` argument of [](`mikeio.Dataset.sel`).
    frequency
        Frequency index or indices of a spectrum.
    direction
        Direction index or indices of a directional spectrum.
    axis
        The dimension `idx` indexes, by number or name.

    See Also
    --------
    [](`mikeio.Dataset.sel`) : Select by coordinate, time or area.
    [](`mikeio.DataArray.isel`) : The same for a single item.
    [](`xarray.Dataset.isel`) : The xarray equivalent, which can select along several
        dimensions in one call.

    Examples
    --------
    ```{python}
    import mikeio

    ds = mikeio.read("../data/oresundHD_run1.dfsu")
    ds.isel(time=-1)
    ```

    A list or range keeps the dimension:

    ```{python}
    ds.isel(element=range(100))
    ```

    On a Grid2D, `x` and `y` can be selected together when `x` keeps its dimension:

    ```{python}
    ds = mikeio.read("../data/waves.dfs2")
    ds.isel(x=slice(10, 20), y=slice(0, 10))
    ```

    A scalar `x` drops the dimension, so `y` cannot follow it in the same call; select
    `y` first in a call of its own:

    ```{python}
    ds.isel(y=slice(0, 10)).isel(x=0)
    ```

    """
````

### Summary line

One line, ending with a period. A function or method starts with a verb in the imperative
("Read", "Return", "Extract"); a class or property is a noun phrase ("Number of elements.").

### Parameters

The type comes from the annotation and the default from the signature: `help()` shows both in
the signature, and the API reference shows them in the parameter table. The docstring gives
only the name and what the value means.

- Write the name alone: `start`, not `start : int, optional`.
- Don't write "optional" or "by default …".
- Say in words what the annotation can't: accepted string values, units, whether an index is
  0-based, what `None` means.
- If the annotation is wrong or too vague (`Any`), fix the annotation rather than describing the
  type in prose.
- Document only parameters in the signature. Values passed through `**kwargs` are described
  under `**kwargs`.

### Sections

In this order, with these names, each only when it has something to say: `Parameters`,
`Returns`, `Yields`, `Raises`, `Warns`, `See Also`, `Notes`, `References`, `Examples`. A class
documents its public attributes under `Attributes`. `Returns` gives the type, matching the
annotation, and says what is returned; leave it out when the summary line already says.

### References to other objects

Use the fully qualified name as an interlink: ``[](`mikeio.Dataset.isel`)``. It renders as a link
in the API reference and reads as an unambiguous name in `help()`. Objects in numpy, pandas,
xarray and scipy are linked the same way: ``[](`xarray.Dataset.isel`)``.

Code in prose takes single backticks, as in Markdown: `` `ds["Salinity"]` ``. No
reStructuredText roles (`:func:`) or directives (`.. note::`).

### See Also

`See Also` is how a reader who has found a function close to the one they need gets to the
right one. It is hypertext: a public name is an address, an entry is a link, and the usual
rules hold. Link instead of repeating what the other docstring says; link only what the reader
will follow; and a link has to resolve, so renaming a public name goes through a deprecation
that names the new one ([Cool URIs don't change](https://www.w3.org/Provider/Style/URI)).

Two or three entries, chosen from these kinds:

- **The counterpart**: `isel` and `sel`, `read` and `open`.
- **The same operation on the other type**: `Dataset.isel` and `DataArray.isel`.
- **The better tool**, where this function is a tempting wrong choice.
- **The xarray or pandas equivalent**, where MIKE IO follows it, so a reader knows what they
  already know applies. Say where MIKE IO differs.

Each entry is an interlink, a colon, and what the target does or why to go there:

```
See Also
--------
[](`mikeio.Dataset.sel`) : Select by coordinate, time or area.
[](`xarray.Dataset.isel`) : The xarray equivalent, which can select along several dimensions in one call.
```

### Deprecations

A deprecated function, method or parameter says so in the first sentence after the summary
line, in the words of its `FutureWarning`: "Deprecated and will be removed in MIKE IO 4.0. Use
[](`mikeio.Dataset.sel`) instead."

### Words

Use the terms in [GLOSSARY.md](GLOSSARY.md): Item, timestep, delete value, projection.

### Examples

Every public function and method that does work has an `Examples` section; properties don't
need one, and the pass-through reducers (`mean`, `max`, `std`, …) can share a single example.
Examples are executable Quarto blocks: the docs build runs them, so the API reference shows their
real output and an example that raises fails the build.

`tests/test_docstrings.py` runs each docstring's blocks on their own, so an example that needs a
name another docstring on the same page defined fails `just test` as well — except for the
docstrings listed in its `DO_NOT_RUN_ALONE`, which the test fails if that list grows.

- The examples in one docstring run on their own, in a fresh session: import what they use,
  read their data, define every name. A later block in the same docstring may continue an
  earlier one.
- Read real files from `tests/testdata/` through `../data/`, the same path the user guide uses.
  No placeholder names.
- Show the common call first, then variations, each introduced by a sentence that says what
  it shows. Write each call the way it should be written (`ds["Salinity"]`, not
  `ds.Salinity`).
- End with an expression whose value is worth seeing, such as the Dataset, so the API reference
  shows it.
- No `>>>` prompts and no Quarto cell options (`#| …`): both read as noise in `help()`.
- No plot unless the function draws one.
