# ADR-015: Items Are Selected by Name

**Status:** Accepted. Supersedes [ADR-009](009-item-attribute-access.md).
**Date:** 2026-12

## Context

A `Dataset` offered six ways to select an item: by name (`ds["Surface elevation"]`),
by position (`ds[0]`), by slice (`ds[0:2]`), by attribute (`ds.Surface_elevation`),
and by changing it in place (`insert`, `remove`, `del ds[...]`). These grew in
2019–2022 as loose copies of pandas and xarray. `ds[a:b]` started as a time slice
([ADR-003](003-dataset-dataarray-pattern.md)), and `Dataset` was briefly a
`MutableMapping`.

Agents and new users find an API by pattern, from xarray, pandas and polars. A
near-copy of a pattern misleads more than a missing one: `ds.values` exists but only
raises, `ds.keys` is not there, `"name" in ds` returned `True` for names that were
not items (fixed in [#1146](https://github.com/DHI/mikeio/pull/1146)). Positions also
mean different things in different places: rows in pandas and polars, items in MIKE
IO, and items counted from 1 in MIKE setup files.

Item order still matters. MIKE engines refer to the items of an input file only by
**Item number** (see [GLOSSARY.md](../GLOSSARY.md)), so the order items are written in
is part of the file's contract.

## Decision

- An item is selected by name: `ds["name"]`, and several by a list of names,
  `ds[["a", "b"]]`. The list sets the order, so it is also how to reorder.
- The structure of a Dataset (which items, their names, their order) is changed by
  building a new Dataset. Data stays mutable, NumPy-style. `ds["name"] = da` is the
  one structural change kept, as in xarray and pandas.
- Deprecated in 3.7.0 with a `FutureWarning`, removed in 4.0 (see
  [release-4.0](../docs/release-4.0.qmd)): attribute access, slices, assignment by
  position, `insert`, `remove` and `del ds[...]`, plus two file-object shortcuts,
  `Dfs0.to_dataframe()` and `Dfsu.get_overset_grid()`.
- Integer positions in `ds[i]` and `ds[[i, j]]` are not deprecated yet. They are no
  longer taught, and the decision on them is left for after 4.0.
- Deprecated methods use `warnings.deprecated` ([PEP 702](https://peps.python.org/pep-0702/)),
  so mypy and pyright flag the calls before they run. mypy runs with
  `enable_error_code = ["deprecated"]`.
- Attribute access goes through `__getattr__`, defined only at runtime. Names from
  other libraries (`keys`, `data_vars`, `columns`, `variables`, `values`, `drop`,
  `drop_vars`) raise `AttributeError` with a hint, and keep doing so after 4.0.
- In 4.0 every removed spelling still fails with the replacement its 3.7 warning
  named, because users who skip 3.7 never see the warning. The hint stays through
  4.x:
  - `ds.Surface_elevation`: `__getattr__` keeps matching item names and raises
    `AttributeError` naming `ds["Surface elevation"]`, rather than falling through
    to the generic "no attribute" error.
  - `ds[0:2]` and `ds[0] = da`: `TypeError` naming the selection by name.
  - Removed methods (`insert`, `remove`, `Dfs0.to_dataframe`,
    `Dfsu.get_overset_grid`) keep their `@deprecated` stub, whose body raises with
    the same message, so type checkers flag them and the runtime error explains.
  - The 3.7 tests that match the warning text switch from `pytest.warns` to
    `pytest.raises` with the same `match`, so the hint cannot be dropped silently.

ADR-009 said `DeprecationWarning`. This ADR uses `FutureWarning`, as the 4.0 release
plan does, because Python hides `DeprecationWarning` outside `__main__` and tests.

## Alternatives Considered

- **Keep attribute access, collision-guarded (ADR-009)**: rejected. It is invisible to
  type checkers, and an item can never be reached that way if its name matches a member.
- **Add `drop()` as the replacement for `remove`**: not now. Selecting the items to
  keep already covers it. In a test with Claude Haiku, its first guess for removing an
  item was `ds.drop(...)`, which now raises with the hint.

## Consequences

- One spelling per operation, the one xarray and pandas use.
- `_set_name_attr`, `_del_name_attr` and the reserved-name list are gone. Item names
  never share a namespace with the API, so collisions are impossible.
- Every removed spelling raises in 4.0 with an error naming its replacement.
