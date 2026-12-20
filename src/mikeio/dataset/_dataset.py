from __future__ import annotations
from pathlib import Path
from datetime import datetime
from copy import deepcopy
import re
from typing import (
    Iterable,
    Iterator,
    Literal,
    Mapping,
    Sequence,
    Any,
    overload,
    Hashable,
    TYPE_CHECKING,
    Callable,
)
import warnings
from warnings import deprecated


import numpy as np
from numpy.typing import NDArray
import pandas as pd

if TYPE_CHECKING:
    import xarray
    import polars as pl

from ._dataarray import DataArray
from .._track import _extract_track
from .._options import _item_txt
from ..eum import EUMType, EUMUnit, ItemInfo
from ..spatial import (
    Geometry0D,
    GeometryFM2D,
    GeometryPoint2D,
    GeometryPoint3D,
    GeometryUndefined,
    Grid1D,
    Grid2D,
    Grid3D,
)


from ..spatial._FM_geometry import Area, _GeometryFM

from ._data_plot import DatasetPlotter
from ._z_accessor import NullZAccessor, ZAccessor

from ._dataarray import IndexType
from .._path import normalize_path
from .._deprecation import _warn_deprecated


def _to_safe_name(name: str) -> str:
    tmp = re.sub("[^0-9a-zA-Z]", "_", name)
    return re.sub("_+", "_", tmp)  # Collapse multiple underscores


def _named(da: DataArray, name: str) -> DataArray:
    """Return `da` itself if it already has `name`, else a renamed copy.

    The caller's DataArray is never renamed: `ds["b"] = ds["a"]` must leave
    item "a" as it was, as in pandas and xarray.
    """
    if da.name == name:
        return da
    renamed = da.copy()
    renamed.name = name
    return renamed


def _slice_repr(s: slice) -> str:
    parts = ["" if v is None else str(v) for v in (s.start, s.stop, s.step)]
    return ":".join(parts if s.step is not None else parts[:2])


_REMOVED_IN_4 = "is deprecated and will be removed in MIKE IO 4.0."

# Spellings from xarray, pandas and polars that a Dataset does not have,
# mapped to what to write instead in MIKE IO. They raise AttributeError
# with the hint; they are never deprecated, so the hint stays.
_FOREIGN_ATTRIBUTES = {
    "keys": "item names are in ds.names",
    "data_vars": "item names are in ds.names",
    "variables": "item names are in ds.names",
    "columns": "item names are in ds.names",
    "values": 'use ds.to_numpy() for all items, or ds["name"].values for one',
    "drop": 'select the items to keep, e.g. ds[["a", "b"]]',
    "drop_vars": 'select the items to keep, e.g. ds[["a", "b"]]',
}


class Dataset:
    """Dataset containing one or more DataArrays with common geometry and time.

    Most often obtained by reading a dfs file. But can also be
    created a sequence or dictonary of DataArrays. The mikeio.Dataset
    is inspired by and similar to the xarray.Dataset.

    The Dataset is primarily a container for one or more DataArrays
    all having the same time and geometry (and shape, dims, etc).

    Parameters
    ----------
    data:
        DataArray, list of DataArrays or dict of DataArrays
    validate:
        Deprecated and ignored. Dataset always validates consistency.
        Will be removed in a future version.
    title:
        Title of the dataset, by default "".
    custom_blocks:
        Custom blocks of the dfs file header, by default None (=no custom blocks).
        See the *custom_blocks* property.

    Attributes
    ----------
    plot : DatasetPlotter
        Plotting accessor (e.g. ds.plot.scatter for dfs0, ds.plot() for timeseries).
    title : str
        Title of the dataset (empty string by default).

    Notes
    ---------------
    Selecting a specific item "itemA" (at position 0) from a Dataset ds can be done with:

    * ds[["itemA"]] - returns a new Dataset with "itemA"
    * ds["itemA"] - returns the "itemA" DataArray
    * ds[[0]] - returns a new Dataset with "itemA"
    * ds[0] - returns the "itemA" DataArray
    * ds.itemA - returns the "itemA" DataArray

    Examples
    --------
    ```{python}
    import mikeio
    mikeio.read("../data/europe_wind_long_lat.dfs2")
    ```

    """

    def __init__(
        self,
        data: Mapping[str, DataArray] | Sequence[DataArray],
        validate: bool | None = None,
        title: str = "",
        custom_blocks: Mapping[str, Any] | None = None,
    ):
        if validate is not None:
            warnings.warn(
                "The validate argument is deprecated and will be removed in a future version. "
                "Dataset always validates consistency of its DataArrays.",
                FutureWarning,
                stacklevel=2,
            )

        data_vars = self._dataarrays_as_mapping(data)

        if data_vars:
            first, *rest = data_vars.values()
            for da in rest:
                first._is_compatible(da)

        self._data_vars = data_vars
        self.plot = DatasetPlotter(self)

        self.title = title
        self.custom_blocks = custom_blocks or {}

    @staticmethod
    def from_numpy(
        data: Sequence[NDArray[np.floating]],
        time: pd.DatetimeIndex | None = None,
        items: Sequence[ItemInfo] | Sequence[str] | None = None,
        *,
        geometry: Any | None = None,
        zn: NDArray[np.floating] | None = None,
        validate: bool | None = None,
        title: str = "",
        custom_blocks: Mapping[str, Any] | None = None,
        dt: float = 1.0,
    ) -> Dataset:
        """Create a Dataset from numpy arrays.

        Parameters
        ----------
        data: Sequence[NDArray[np.floating]]
            Data to be converted to DataArrays
        time: pd.DatetimeIndex, optional
            Time axis, by default None
        items: Sequence[ItemInfo], optional
            ItemInfo for each DataArray, by default None
        geometry: Any, optional
            Geometry of the DataArrays, by default None
        zn: NDArray[np.floating], optional
            Z-coordinates of the DataArrays, by default None
        validate: bool, optional
            Deprecated and ignored. Dataset always validates consistency.
            Will be removed in a future version.
        title: str, optional
            Title of the dataset, by default ""
        custom_blocks: Mapping[str, Any], optional
            Custom blocks of the dfs file header, by default None (=no custom blocks).
            See the *custom_blocks* property.
        dt: float, optional
            Dummy time step in seconds, by default 1.0

        """
        if validate is not None:
            warnings.warn(
                "The validate argument is deprecated and will be removed in a future version. "
                "Dataset always validates consistency of its DataArrays.",
                FutureWarning,
                stacklevel=2,
            )

        item_infos = Dataset._parse_items(items, len(data))

        data_vars = {
            it.name: DataArray(
                data=dd, time=time, item=it, geometry=geometry, zn=zn, dt=dt
            )
            for dd, it in zip(data, item_infos)
        }

        return Dataset(data_vars, title=title, custom_blocks=custom_blocks)

    @staticmethod
    def _modify_list(lst: Iterable[str]) -> list[str]:
        modified_list = []
        count_dict = {}

        for item in lst:
            if item not in count_dict:
                modified_list.append(item)
                count_dict[item] = 2
            else:
                warnings.warn(
                    f"Duplicate item name: {item}. Renaming to {item}_{count_dict[item]}"
                )
                modified_item = f"{item}_{count_dict[item]}"
                modified_list.append(modified_item)
                count_dict[item] += 1

        return modified_list

    @staticmethod
    def _parse_items(
        items: None | Sequence[ItemInfo | str], n_items_data: int
    ) -> list[ItemInfo]:
        if items is None:
            item_infos = [ItemInfo(f"Item_{j + 1}") for j in range(n_items_data)]
        else:
            if len(items) != n_items_data:
                raise ValueError(
                    f"Number of items ({len(items)}) must match len of data ({n_items_data})"
                )

            item_infos = []
            for item in items:
                if isinstance(item, str):
                    item = ItemInfo(item)
                elif not isinstance(item, ItemInfo):
                    raise TypeError(f"items of type: {type(item)} is not supported")
                item_infos.append(item)

            item_names = [it.name for it in item_infos]
            item_names = Dataset._modify_list(item_names)
            for it, item_name in zip(item_infos, item_names):
                it.name = item_name

        return item_infos

    @staticmethod
    def _dataarrays_as_mapping(
        data: DataArray | Sequence[DataArray] | Mapping[str, DataArray],
    ) -> dict[str, DataArray]:
        if isinstance(data, Mapping):
            return {key: _named(da, key) for key, da in data.items()}

        if isinstance(data, DataArray):
            data = [data]
        if not isinstance(data, Sequence):
            raise TypeError(
                "data must be a DataArray, a list of DataArrays or a dict of "
                f"DataArrays, not {type(data).__name__}"
            )
        item_names = [da.name for da in data]
        return {key: da for key, da in zip(item_names, data)}

    # ============ end of init =============

    # ============= Basic properties/methods ===========

    @property
    def _dt(self) -> float:
        """Original time step in seconds."""
        return self[0]._dt

    @property
    def time(self) -> pd.DatetimeIndex | pd.TimedeltaIndex:
        """Time axis."""
        return list(self)[0].time

    @time.setter
    def time(self, new_time: pd.DatetimeIndex) -> None:
        for da in self:
            da.time = new_time

    @property
    def start_time(self) -> datetime:
        """First time instance (as datetime)."""
        return self.time[0].to_pydatetime()  # type: ignore

    @property
    def end_time(self) -> datetime:
        """Last time instance (as datetime)."""
        return self.time[-1].to_pydatetime()  # type: ignore

    @property
    def timestep(self) -> float:
        """Time step in seconds if equidistant (and at
        least two time instances); otherwise original time step is returned.
        """
        dt = self._dt
        if len(self.time) > 1 and self.is_equidistant:
            dt = (self.time[1] - self.time[0]).total_seconds()
        return dt

    @property
    def is_equidistant(self) -> bool:
        """Is Dataset equidistant in time?"""
        if len(self.time) < 3:
            return True
        return len(self.time.to_series().diff().dropna().unique()) == 1

    def to_numpy(self) -> NDArray[np.floating]:
        """Stack data to a single ndarray with shape (n_items, n_timesteps, ...).

        Returns
        -------
        np.ndarray

        """
        return np.stack([x.to_numpy() for x in self])

    @property
    def n_timesteps(self) -> int:
        """Number of time steps."""
        return len(self.time)

    @property
    def items(self) -> list[ItemInfo]:
        """ItemInfo for each of the DataArrays as a list."""
        return [x.item for x in self]

    @property
    def n_items(self) -> int:
        """Number of items/DataArrays, equivalent to len()."""
        return len(self._data_vars)

    @property
    def names(self) -> list[str]:
        """Name of each of the DataArrays as a list."""
        return [da.name for da in self]

    def _ipython_key_completions_(self):  # type: ignore
        return [x.name for x in self.items]  # type: ignore

    @property
    def ndim(self) -> int:
        """Number of array dimensions of each DataArray."""
        return self[0].ndim

    @property
    def dims(self) -> tuple[str, ...]:
        """Named array dimensions of each DataArray."""
        return self[0].dims

    @property
    def shape(self) -> Any:
        """Shape of each DataArray."""
        return self[0].shape

    @property
    def deletevalue(self) -> float:
        """File delete value."""
        return self[0].deletevalue

    @property
    def custom_blocks(self) -> dict[str, Any]:
        """Custom blocks of the dfs file header, as name -> 1-D array.

        Values are stored as given and may be edited in place, which is how a
        block is changed; what a block may hold is a property of the dfs header
        and is checked when the file is written. Every Dataset owns its blocks: an
        assigned value is copied, and MIKE IO carries the blocks through each
        operation without checking that they still apply. See the
        [dfs2 user guide](../user-guide/dfs2.qmd#custom-blocks) for MIKE 21's
        "M21_Misc" block and the caveats.

        Examples
        --------
        ```{python}
        import mikeio
        ds = mikeio.read("../data/waves.dfs2")
        ds.custom_blocks
        ```

        Set the MIKE 21 land value, index 3 of "M21_Misc":

        ```{python}
        ds.custom_blocks["M21_Misc"][3] = -10.0
        ```

        Add a new block, with a dtype other than float32:

        ```{python}
        import numpy as np
        ds.custom_blocks["Counts"] = np.array([1, 2, 3], dtype=np.int32)
        ds.custom_blocks
        ```

        """
        return self._custom_blocks

    @custom_blocks.setter
    def custom_blocks(self, value: Mapping[str, Any]) -> None:
        # Stored as given: what a custom block may hold is a property of the dfs
        # header, so mikeio.dfs checks and converts them when it writes a file.
        # Deep-copied all the same, so that a Dataset owns its blocks and neither
        # the caller's values nor a derived Dataset's are shared with it.
        self._custom_blocks = {name: deepcopy(values) for name, values in value.items()}

    @property
    def geometry(self) -> Any:
        """Geometry of each DataArray."""
        return self[0].geometry

    @property
    def _zn(self) -> np.ndarray | None:
        return self[0]._zn

    @property
    def z(self) -> ZAccessor | NullZAccessor:
        """Z-coordinate accessor for layered dfsu Datasets.

        Returns the accessor from the first DataArray; mirrors the ``_zn``
        delegation. Use ``ds.z.nodes`` for per-timestep node z-coordinates
        and ``ds.z.elements`` for element-center z-coordinates.

        Like ``time`` and ``geometry``, ``z`` is a reserved attribute: a data
        item literally named ``z`` is reached via ``ds["z"]``, not ``ds.z``.
        """
        return self[0].z

    def describe(self, **kwargs: Any) -> pd.DataFrame:
        """Generate descriptive statistics.

        Wraps [](`pandas.DataFrame.describe`).
        """
        data = {x.name: x.to_numpy().ravel() for x in self}
        df = pd.DataFrame(data).describe(**kwargs)

        return df

    def copy(self) -> Dataset:
        """Returns a copy of this dataset."""
        return deepcopy(self)

    def fillna(self, value: float = 0.0) -> Dataset:
        """Fill NA/NaN value.

        Parameters
        ----------
        value: float, optional
            Value used to fill missing values. Default is 0.0.

        """
        res = {name: da.fillna(value=value) for name, da in self._data_vars.items()}

        return Dataset(
            data=res,
            title=self.title,
            custom_blocks=self.custom_blocks,
        )

    def astype(self, dtype: Any) -> Dataset:
        """Return a new Dataset with values cast to dtype.

        Parameters
        ----------
        dtype: data-type
            Numpy dtype to cast the data to.

        Returns
        -------
        Dataset

        """
        res = {name: da.astype(dtype) for name, da in self._data_vars.items()}

        return Dataset(
            data=res,
            title=self.title,
            custom_blocks=self.custom_blocks,
        )

    def dropna(self, *, how: Literal["any", "all"] = "any") -> Dataset:
        """Remove time steps where an item's entire field is NaN.

        An item counts as missing at a time step only when its whole
        (non-time) field is NaN; scattered NaNs (e.g. land or dry cells) do
        not count as missing. This differs from
        [](`pandas.DataFrame.dropna`), where `how="any"` drops a row on a
        single NaN.

        Parameters
        ----------
        how: {"any", "all"}, optional
            "any": drop a time step if *any* item is missing there (default),
            "all": drop a time step only if *all* items are missing there.

        Returns
        -------
        Dataset
            Dataset with the offending time steps removed.

        Examples
        --------
        ```{python}
        import numpy as np
        import pandas as pd
        import mikeio

        foo = np.zeros((4, 2))
        bar = np.zeros((4, 2))
        foo[1] = np.nan  # only Foo is missing in the second time step
        foo[2] = np.nan  # both are missing in the third time step
        bar[2] = np.nan

        ds = mikeio.Dataset.from_numpy(
            data=[foo, bar],
            time=pd.date_range("2000-1-1", freq="h", periods=4),
            items=["Foo", "Bar"],
        )
        ds.dropna().time  # steps 1 and 2 dropped
        ```
        ```{python}
        ds.dropna(how="all").time  # only step 2 dropped
        ```

        """
        if how not in ("any", "all"):
            raise ValueError(f"how must be 'any' or 'all', got {how!r}")
        if not self[0]._has_time_axis:  # type: ignore
            raise ValueError("Not available if no time axis!")

        missing = np.zeros((self.n_items, self.n_timesteps), dtype=bool)
        for i in range(self.n_items):
            x = self[i].to_numpy()
            axes = tuple(range(1, x.ndim))  # all non-time axes
            missing[i] = np.isnan(x).all(axis=axes)

        drop = missing.any(axis=0) if how == "any" else missing.all(axis=0)
        keep = np.where(~drop)[0]
        return self.isel(time=keep)

    def _flipud(self) -> Dataset:
        """Flip data on the first non-time axis, without warning."""
        self._data_vars = {
            key: value._flipud() for (key, value) in self._data_vars.items()
        }
        return self

    def flipud(self) -> Dataset:
        """Flip data upside down (on first non-time axis).

        Deprecated since v3.6: flipud() will be removed in v4.0. It mirrors
        values without moving coordinates. Put the rows in the right order
        with NumPy, e.g. np.flipud(), before creating the DataArray.
        """
        warnings.warn(
            "flipud() is deprecated and will be removed in v4.0. It mirrors "
            "values without moving coordinates. Put the rows in the right "
            "order with NumPy, e.g. np.flipud(), before creating the DataArray.",
            FutureWarning,
            stacklevel=2,
        )
        return self._flipud()

    def squeeze(self) -> Dataset:
        """Remove axes of length 1.

        Deprecated since v3.1: squeeze() will be removed in v4.0,
        use isel() to select specific indices instead.

        Returns
        -------
        Dataset

        """
        warnings.warn(
            "squeeze() is deprecated and will be removed in v4.0. "
            "Use isel() to select specific indices.",
            FutureWarning,
            stacklevel=2,
        )
        res = {name: da.squeeze() for name, da in self._data_vars.items()}

        return Dataset(
            data=res,
            title=self.title,
            custom_blocks=self.custom_blocks,
        )

    def create_data_array(
        self,
        data: NDArray[np.floating],
        item: ItemInfo | None = None,
        name: str | None = None,
    ) -> DataArray:
        """Create a new  DataArray with the same time and geometry as the dataset."""
        return DataArray(
            data=data,
            time=self.time,
            geometry=self.geometry,
            zn=self._zn,
            item=item,
            name=name,
        )

    # ============= Dataset is (almost) a MutableMapping ===========

    def __len__(self) -> int:
        return len(self._data_vars)

    def __iter__(self) -> Iterator[DataArray]:
        yield from self._data_vars.values()

    def __contains__(self, key: object) -> bool:
        """Whether the Dataset has an item with this name, e.g. `"U velocity" in ds`."""
        return isinstance(key, str) and key in self._data_vars

    @overload
    @deprecated(
        "Assigning by position, ds[0] = ..., is deprecated and will be removed "
        'in MIKE IO 4.0. Assign by name instead: ds["name"] = ...',
        category=FutureWarning,
    )
    def __setitem__(self, key: int, value: DataArray) -> None: ...

    @overload
    def __setitem__(self, key: str, value: DataArray) -> None: ...

    def __setitem__(self, key: int | str, value: DataArray) -> None:
        if isinstance(key, int):
            name = self.names[key] if -len(self) <= key < len(self) else "name"
            _warn_deprecated(
                f"Assigning by position, ds[{key}] = ..., {_REMOVED_IN_4} "
                f'Assign by name instead: ds["{name}"] = ...'
            )
        self.__set_or_insert_item(key, value, insert=False)

    def __set_or_insert_item(
        self, key: int | str, value: DataArray, insert: bool = False
    ) -> None:
        self[0]._is_compatible(value)

        item_name = value.name

        if isinstance(key, int):
            if insert:
                if item_name in self.names:
                    raise ValueError(
                        f"Item name {item_name} already in Dataset ({self.names})"
                    )
                keys = list(self._data_vars.keys())
                keys.insert(key, item_name)
                values = list(self._data_vars.values())
                values.insert(key, value)
                self._data_vars = dict(zip(keys, values))
            else:
                # The position keeps its item name; the value takes that name.
                key_str = self.names[key]
                self._data_vars[key_str] = _named(value, key_str)
        else:
            self._data_vars[key] = _named(value, key)

    @deprecated(
        "ds.insert() is deprecated and will be removed in MIKE IO 4.0. Set the "
        "item order by selecting by name instead, e.g. "
        'mikeio.Dataset([*ds, da])[["a", "new", "b"]]',
        category=FutureWarning,
    )
    def insert(self, key: int, value: DataArray) -> None:
        """Insert DataArray in a specific position.

        Parameters
        ----------
        key : int
            index in Dataset where DataArray should be inserted
        value : DataArray
            DataArray to be inserted, must comform with with existing DataArrays
            and must have a unique item name

        Notes
        -----
        Deprecated, will be removed in MIKE IO 4.0. Set the item order by
        selecting by name instead, e.g. `mikeio.Dataset([*ds, da])[["a", "new", "b"]]`.

        """
        self.__set_or_insert_item(key, value, insert=True)

    @deprecated(
        "ds.remove() is deprecated and will be removed in MIKE IO 4.0. Select "
        'the items to keep instead, e.g. ds[["a", "b"]]',
        category=FutureWarning,
    )
    def remove(self, key: int | str) -> None:
        """Remove DataArray from Dataset.

        Parameters
        ----------
        key : int, str
            index or name of DataArray to be remove from Dataset

        Notes
        -----
        Deprecated, will be removed in MIKE IO 4.0. Select the items to keep
        instead, e.g. `ds[["a", "b"]]`.

        """
        del self._data_vars[self._key_to_str(key)]

    def rename(self, mapper: Mapping[str, str], **kwargs: Any) -> Dataset:  # noqa: D417
        """Rename items (DataArrays) in Dataset.

        Parameters
        ----------
        mapper : Mapping[str, str]
            dictionary (or similar) mapping from old to new names

        Returns
        -------
        Dataset

        Examples
        --------
        ```{python}
        import mikeio
        ds = mikeio.read("../data/tide1.dfs1")
        ds
        ```
        ```{python}
        ds.rename({"Level":"Surface Elevation"})
        ```


        """
        # deprecated inplace parameter
        if "inplace" in kwargs:
            warnings.warn(
                "'inplace' parameter is deprecated and will be removed in future versions. Use ds = ds.rename(...) instead.",
                FutureWarning,
            )
        inplace = kwargs.get("inplace", False)

        if inplace:
            ds = self
        else:
            ds = self.copy()

        for old_name, new_name in mapper.items():
            da = ds._data_vars.pop(old_name)
            da.name = new_name
            ds._data_vars[new_name] = da

        return ds

    if not TYPE_CHECKING:
        # Hidden from type checkers so that a typo such as `ds.nmes` stays a
        # type error instead of type-checking as a DataArray.

        def __getattr__(self, name: str) -> DataArray:
            # Only called when normal lookup fails.
            if name.startswith("_"):  # dunder probes, copy/pickle before __init__
                raise AttributeError(name)
            if hasattr(type(self), name):
                # A property raised AttributeError itself: re-raise its error.
                return object.__getattribute__(self, name)
            if name in _FOREIGN_ATTRIBUTES:
                raise AttributeError(
                    f"'Dataset' has no attribute '{name}'; {_FOREIGN_ATTRIBUTES[name]}"
                )
            return self._deprecated_item_attribute(name)

    def _deprecated_item_attribute(self, name: str) -> DataArray:
        """Item access as `ds.Surface_elevation`, deprecated in favour of `ds["..."]`."""
        # In 4.0 the warning below becomes a raise with the same message; the
        # lookup stays so users who skipped 3.7 are told what to write (ADR-015).
        if name in self._data_vars:
            match = name
        else:
            hits = [n for n in self._data_vars if _to_safe_name(n) == name]
            if len(hits) > 1:
                raise AttributeError(
                    f"ds.{name} could be any of {hits}; select one by name, "
                    f'e.g. ds["{hits[0]}"]'
                )
            if not hits:
                raise AttributeError(
                    f"'Dataset' has no attribute '{name}'; items are selected "
                    f'by name, e.g. ds["name"], and the names are in ds.names'
                )
            match = hits[0]
        _warn_deprecated(
            f"Item access as an attribute, ds.{name}, {_REMOVED_IN_4} "
            f'Use ds["{match}"] instead.'
        )
        return self._data_vars[match]

    # `slice` must precede `Hashable | int`: since Python 3.12 slice objects are
    # hashable, so the broader `Hashable` overload would otherwise shadow this one
    # and slicing would be mistyped as `DataArray`. The overlap is disambiguated at
    # runtime by isinstance checks in `_key_to_str`.
    @overload
    @deprecated(
        "Selecting items with a slice, ds[0:2], is deprecated and will be "
        'removed in MIKE IO 4.0. Select by name instead: ds[["a", "b"]]',
        category=FutureWarning,
    )
    def __getitem__(self, key: slice) -> Dataset: ...  # type: ignore[overload-overlap]

    @overload
    def __getitem__(self, key: Hashable | int) -> DataArray: ...

    @overload
    def __getitem__(self, key: Iterable[Hashable]) -> Dataset: ...

    def __getitem__(self, key: Any) -> DataArray | Dataset:
        # select items
        if isinstance(key, slice):
            names = self._key_to_str(key)
            _warn_deprecated(
                f"Selecting items with a slice, ds[{_slice_repr(key)}], {_REMOVED_IN_4} "
                f"Select by name instead: ds[{names!r}]"
            )
        key = self._key_to_str(key)

        if isinstance(key, str):
            if key in self._data_vars.keys():
                return self._data_vars[key]

            if "*" in key:
                import fnmatch

                data_vars = {
                    k: da
                    for k, da in self._data_vars.items()
                    if fnmatch.fnmatch(k, key)
                }
                return Dataset(
                    data=data_vars,
                    title=self.title,
                    custom_blocks=self.custom_blocks,
                )
            else:
                item_names = ",".join(self._data_vars.keys())
                raise KeyError(f"No item named: {key}. Valid items: {item_names}")

        if isinstance(key, Iterable):
            data_vars = {v: self._data_vars[v] for v in key}
            return Dataset(
                data=data_vars,
                title=self.title,
                custom_blocks=self.custom_blocks,
            )

        raise TypeError(f"indexing with a {type(key)} is not (yet) supported")

    def _key_to_str(self, key: Any) -> Any:
        """Translate item selection key to str (or list[str])."""
        if isinstance(key, str):
            return key
        if isinstance(key, int):
            return list(self._data_vars.keys())[key]
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            return self._key_to_str(list(range(start, stop, step)))
        if isinstance(key, Iterable):
            return [self._key_to_str(k) for k in key]
        raise TypeError(f"indexing with type {type(key)} is not supported")

    @deprecated(
        "del ds[...] is deprecated and will be removed in MIKE IO 4.0. Select "
        'the items to keep instead, e.g. ds[["a", "b"]]',
        category=FutureWarning,
    )
    def __delitem__(self, key: Hashable | int) -> None:
        del self._data_vars[self._key_to_str(key)]

    # ============ select/interp =============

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
        """Return a new Dataset whose data is given by
        integer indexing along the specified dimension(s).

        The spatial parameters available depend on the dims
        (i.e. geometry) of the Dataset:

        * Grid1D: x
        * Grid2D: x, y
        * Grid3D: x, y, z
        * GeometryFM: element

        Parameters
        ----------
        idx: int, scalar or array_like
            Index, or indices, along the specified dimension(s)
        axis: (int, str, None), optional
            axis number or "time", by default 0
        time : int, optional
            time index,by default None
        x : int, optional
            x index, by default None
        y : int, optional
            y index, by default None
        z : int, optional
            z index, by default None
        element : int, optional
            Bounding box of coordinates (left lower and right upper)
            to be selected, by default None
        layer: int, optional
            layer index, only used in dfsu 3d
        direction: int, optional
            direction index, only used in sprectra
        frequency: int, optional
            frequencey index, only used in spectra
        node: int, optional
            node index, only used in spectra

        Returns
        -------
        Dataset
            dataset with subset

        Examples
        --------
        ```{python}
        import mikeio
        ds = mikeio.read("../data/europe_wind_long_lat.dfs2")
        ds.isel(x=slice(10,20), y=slice(40,60))
        ```

        """
        # TODO deprecate idx, axis to prefer x= instead

        res = [
            da.isel(
                idx=idx,
                axis=axis,
                time=time,
                x=x,
                y=y,
                z=z,
                element=element,
                node=node,
                frequency=frequency,
                direction=direction,
                layer=layer,
            )
            for da in self
        ]
        return Dataset(
            data=res,
            title=self.title,
            custom_blocks=self.custom_blocks,
        )

    def sel(
        self,
        *,
        time: Any = None,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        coords: np.ndarray | None = None,
        area: Area | None = None,
        layers: int | str | Sequence[int | str] | None = None,
    ) -> Dataset:
        """Return a new Dataset whose data is given by
        selecting index labels along the specified dimension(s).

        In contrast to Dataset.isel, indexers for this method
        should use labels instead of integers.

        The spatial parameters available depend on the geometry of the Dataset:

        * Grid1D: x
        * Grid2D: x, y, coords, area
        * Grid3D: [not yet implemented! use isel instead]
        * GeometryFM: (x,y), coords, area
        * GeometryFMLayered: (x,y,z), coords, area, layers

        Parameters
        ----------
        time : str, pd.DatetimeIndex or Dataset, optional
            time labels e.g. "2018-01" or slice("2018-1-1","2019-1-1"),
            by default None
        x : float, optional
            x-coordinate of point to be selected, by default None
        y : float, optional
            y-coordinate of point to be selected, by default None
        z : float, optional
            z-coordinate of point to be selected, by default None
        coords : np.array(float,float), optional
            As an alternative to specifying x, y and z individually,
            the argument coords can be used instead.
            (x,y)- or (x,y,z)-coordinates of point to be selected,
            by default None
        area : bbox, polygon or shapely geometry, optional
            Area to be selected: a bounding box (left, lower, right, upper),
            a list of (x, y) polygon vertices, or (flexible mesh only) a
            Polygon or MultiPolygon with `__geo_interface__`, e.g. from shapely
            or geopandas, holes excluded. Elements are selected when their centre is inside the area or on its boundary.
            By default None
        layers : int or str or list, optional
            layer(s) to be selected: "top", "bottom" or layer number
            from bottom 0,1,2,... or from the top -1,-2,... or as
            list of these; only for layered dfsu, by default None

        Returns
        -------
        Dataset
            new Dataset with selected data

        See Also
        --------
        isel : Select data using integer indexing

        Examples
        --------
        ```{python}
        import mikeio
        ds = mikeio.read("../data/oresund_sigma_z.dfsu")
        ds.sel(x=340000, y=6160000, z=-3)
        ```

        ```{python}
        ds.sel(area=(340000, 6160000, 350000, 6170000))
        ```

        ```{python}
        ds.sel(layers="bottom")
        ```

        """
        res = [
            da.sel(time=time, x=x, y=y, z=z, coords=coords, area=area, layers=layers)
            for da in self
        ]
        return Dataset(
            data=res,
            title=self.title,
            custom_blocks=self.custom_blocks,
        )

    def interp(
        self,
        *,
        time: pd.DatetimeIndex | DataArray | None = None,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        **kwargs: Any,
    ) -> Dataset:
        """Interpolate data in time and space.

        This method currently has limited functionality for
        spatial interpolation. It will be extended in the future.

        The spatial parameters available depend on the geometry of the Dataset:

        * Grid1D: x
        * Grid2D: x, y
        * Grid3D: [not yet implemented!]
        * GeometryFM: (x,y)
        * GeometryFMLayered: (x,y) [surface point will be returned!]

        Parameters
        ----------
        time : float, pd.DatetimeIndex or Dataset, optional
            timestep in seconds or discrete time instances given by
            pd.DatetimeIndex (typically from another Dataset
            da2.time), by default None (=don't interp in time)
        x : float, optional
            x-coordinate of point to be interpolated to, by default None
        y : float, optional
            y-coordinate of point to be interpolated to, by default None
        z : float, optional
            z-coordinate of point to be interpolated to, by default None
        n_nearest : int, optional
            When using IDW interpolation, how many nearest points should
            be used, by default: 3
        **kwargs: Any
            Additional keyword arguments are passed to the interpolant

        Returns
        -------
        Dataset
            new Dataset with interped data

        See Also
        --------
        sel : Select data using label indexing
        interp_like : Interp to another time/space of another DataSet
        interp_time : Interp in the time direction only

        Examples
        --------
        >>> ds = mikeio.read("random.dfs1")
        >>> ds.interp(time=3600)
        >>> ds.interp(x=110)

        >>> ds = mikeio.read("HD2D.dfsu")
        >>> ds.interp(x=340000, y=6160000)

        """
        if z is not None:
            raise NotImplementedError()

        # interp in space
        if (x is not None) or (y is not None) or (z is not None):
            xy = [(x, y)]

            if isinstance(
                self.geometry, GeometryFM2D
            ):  # TODO remove this when all geometries implements the same method
                interpolant = self.geometry.get_2d_interpolant(
                    xy,  # type: ignore
                    **kwargs,  # type: ignore
                )
                das = [da.interp(x=x, y=y, interpolant=interpolant) for da in self]
            else:
                das = [da.interp(x=x, y=y) for da in self]
            ds = Dataset(
                das,
                title=self.title,
                custom_blocks=self.custom_blocks,
            )
        else:
            ds = Dataset(
                [da for da in self],
                title=self.title,
                custom_blocks=self.custom_blocks,
            )

        # interp in time
        if isinstance(time, (pd.DatetimeIndex, DataArray)):
            ds = ds.interp_time(time)

        return ds

    def __dataset_read_item_time_func(
        self, item: int, step: int
    ) -> tuple[np.ndarray, float]:
        "Used by _extract_track."
        data = self[item].isel(time=step).to_numpy()
        time = (self.time[step] - self.time[0]).total_seconds()  # type: ignore

        return data, time

    def extract_track(
        self,
        track: str | Path | Dataset | pd.DataFrame,
        method: Literal["nearest", "inverse_distance"] = "nearest",
        dtype: Any = np.float32,
    ) -> Dataset:
        """Extract data along a moving track.

        Parameters
        ---------
        track: pandas.DataFrame, str or Dataset
            with DatetimeIndex and (x, y) of track points as first two columns
            x,y coordinates must be in same coordinate system as dataset
        method: str, optional
            Spatial interpolation method ('nearest' or 'inverse_distance')
            default='nearest'
        dtype: Any, optional
            Data type of the returned data, default=np.float32

        Returns
        -------
        Dataset
            A dataset with data dimension t
            The first two items will be x- and y- coordinates of track

        """
        item_numbers = list(range(self.n_items))
        time_steps = list(range(self.n_timesteps))

        assert self.start_time is not None
        assert self.end_time is not None
        assert self.timestep is not None

        return _extract_track(
            deletevalue=self.deletevalue,
            start_time=self.start_time,
            end_time=self.end_time,
            timestep=self.timestep,
            geometry=self.geometry,
            n_elements=self.shape[1],  # TODO is there a better way to find out this?
            track=track,
            items=deepcopy(self.items),
            time_steps=time_steps,
            item_numbers=item_numbers,
            method=method,
            dtype=dtype,
            data_read_func=self.__dataset_read_item_time_func,
        )

    def interp_time(
        self,
        dt: float | int | pd.DatetimeIndex | Dataset | DataArray | None = None,
        *,
        freq: str | None = None,
        method: str = "linear",
        extrapolate: bool = True,
        fill_value: float = np.nan,
    ) -> Dataset:
        """Temporal interpolation.

        Wrapper of [](`scipy.interpolate.interp1d`).

        Parameters
        ----------
        dt: float or pd.DatetimeIndex or Dataset
            output timestep in seconds or discrete time instances given
            as a pd.DatetimeIndex (typically from another Dataset
            ds2.time)
        freq: str
            pandas frequency
        method: str or int, optional
            Specifies the kind of interpolation as a string ('linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic', 'previous', 'next', where 'zero', 'slinear', 'quadratic' and 'cubic' refer to a spline interpolation of zeroth, first, second or third order; 'previous' and 'next' simply return the previous or next value of the point) or as an integer specifying the order of the spline interpolator to use. Default is 'linear'.
        extrapolate: bool, optional
            Default True. If False, a ValueError is raised any time interpolation is attempted on a value outside of the range of x (where extrapolation is necessary). If True, out of bounds values are assigned fill_value
        fill_value: float or array-like, optional
            Default NaN. this value will be used to fill in for points outside of the time range.

        Returns
        -------
        Dataset

        Examples
        --------
        ```{python}
        ds = mikeio.read("../data/HD2D.dfsu")
        ds
        ```

        ```{python}
        ds.interp_time(dt=1800)
        ```

        ```{python}
        ds.interp_time(freq='2h')
        ```

        """
        if freq:
            dt = pd.to_timedelta(freq).total_seconds()
        else:
            if dt is None:
                raise ValueError("You must specify either dt or freq")

        das = [
            da.interp_time(
                dt=dt, method=method, extrapolate=extrapolate, fill_value=fill_value
            )
            for da in self
        ]

        return Dataset(das, title=self.title, custom_blocks=self.custom_blocks)

    def interp_na(self, axis: str = "time", **kwargs: Any) -> Dataset:
        """Fill in NaNs by interpolating according to different methods.

        Wrapper of [](`xarray.DataArray.interpolate_na`)

        Parameters
        ----------
        axis : str
            Dimension to interpolate along, by default "time"
        **kwargs : Any
            Additional arguments passed on to
            [](`xarray.DataArray.interpolate_na`)

        Returns
        -------
        Dataset

        """
        ds = self.copy()
        for da in ds:
            da.values = da.interp_na(axis=axis, **kwargs).values

        return ds

    def interp_like(
        self,
        other: Dataset | DataArray | Grid2D | GeometryFM2D | pd.DatetimeIndex,
        **kwargs: Any,
    ) -> Dataset:
        """Interpolate in space (and in time) to other geometry (and time axis).

        Parameters
        ----------
        other: Dataset, DataArray, Grid2D, GeometryFM2D or pd.DatetimeIndex
            Dataset, DataArray, Grid2D or GeometryFM2D to interpolate to
        **kwargs: Any
            additional kwargs are passed to interpolation method

        Notes
        -----
        Currently only supports interpolation from dfsu-2d to
              dfs2 or other dfsu-2d Datasets

        Examples
        --------
        >>> ds = mikeio.read("HD.dfsu")
        >>> ds2 = mikeio.read("wind.dfs2")
        >>> dsi = ds.interp_like(ds2)
        >>> dsi.to_dfs("HD_gridded.dfs2")
        >>> dse = ds.interp_like(ds2, extrapolate=True)
        >>> dst = ds.interp_like(ds2.time)

        Returns
        -------
        Dataset
            Interpolated Dataset

        """
        if not (isinstance(self.geometry, GeometryFM2D)):
            raise NotImplementedError(
                "Currently only supports interpolating from 2d flexible mesh data!"
            )

        match other:
            case pd.DatetimeIndex():
                return self.interp_time(other, **kwargs)

            case DataArray() | Dataset():
                geom = other.geometry
                time = other.time

            case _:
                geom = other
                time = None

        match geom:
            case Grid2D():
                xy = geom.xy
            case GeometryFM2D():
                xy = geom.element_coordinates[:, :2]
            case _:
                raise NotImplementedError(
                    "Interpolation to other geometry not yet supported"
                )

        interpolant = self.geometry.get_2d_interpolant(xy, **kwargs)
        das = [da.interp_like(geom, interpolant=interpolant) for da in self]
        ds = Dataset(das, custom_blocks=self.custom_blocks)

        if time is not None:
            ds = ds.interp_time(time)

        return ds

    # ============= Combine/concat ===========

    @staticmethod
    def concat(
        datasets: Sequence[Dataset], keep: Literal["last", "first"] = "last"
    ) -> Dataset:
        """Concatenate Datasets along the time axis.

        Parameters
        ---------
        datasets: list[Dataset]
            list of Datasets to concatenate
        keep: 'first' or 'last', optional
            which values to keep in case of overlap, by default 'last'


        Returns
        -------
        Dataset
            concatenated dataset

        Examples
        --------
        >>> import mikeio
        >>> ds1 = mikeio.read("HD2D.dfsu", time=[0,1])
        >>> ds2 = mikeio.read("HD2D.dfsu", time=[2,3])
        >>> ds1.n_timesteps
        2
        >>> ds3 = Dataset.concat([ds1,ds2])
        >>> ds3.n_timesteps
        4

        """
        for i, ds in enumerate(datasets):
            if ds.time.has_duplicates:
                raise ValueError(
                    f"Dataset {i} has duplicate timestamps, "
                    "e.g. from DA diagnostic output. "
                    "Remove duplicates before concatenating."
                )

        ds = datasets[0].copy()
        for dsj in datasets[1:]:
            ds = ds._concat_time(dsj, copy=False, keep=keep)

        return ds

    @staticmethod
    def merge(datasets: Sequence[Dataset]) -> Dataset:
        """Merge Datasets along the item dimension.

        Parameters
        ---------
        datasets: list[Dataset]
            list of Datasets to merge

        Returns
        -------
        Dataset
            merged dataset

        """
        ds = datasets[0].copy()
        for other in datasets[1:]:
            item_names = {item.name for item in ds.items}
            other_names = {item.name for item in other.items}

            overlap = other_names.intersection(item_names)
            if len(overlap) != 0:
                raise ValueError("Can not append items, names are not unique")

            if not np.all(ds.time == other.time):
                raise ValueError("All timesteps must match")

            for key, value in other._data_vars.items():
                if key != "Z coordinate":
                    ds[key] = value

        return ds

    def _concat_time(
        self,
        other: Dataset,
        copy: bool = True,
        keep: Literal["last", "first"] = "last",
    ) -> Dataset:
        self._check_n_items(other)
        start_dim = int("time" in self.dims)
        if not np.all(
            self.shape[start_dim:] == other.shape[int("time" in other.dims) :]
        ):
            raise ValueError("Shape of the datasets must match (except time dimension)")
        ds = self.copy() if copy else self

        s1 = pd.Series(np.arange(len(ds.time)), index=ds.time, name="idx1")
        s2 = pd.Series(np.arange(len(other.time)), index=other.time, name="idx2")
        df12 = pd.concat([s1, s2], axis=1)

        newtime = df12.index
        shape = ds.shape[start_dim:]
        newdata = [
            np.full(
                (len(newtime), *shape),
                np.nan,
                dtype=np.result_type(ds[j].dtype, other[j].dtype),
            )
            for j in range(ds.n_items)
        ]
        idx1 = np.where(~df12["idx1"].isna())
        idx2 = np.where(~df12["idx2"].isna())
        for j in range(ds.n_items):
            match keep:
                case "last":
                    newdata[j][idx1] = ds[j].to_numpy()
                    newdata[j][idx2] = other[j].to_numpy()
                case "first":
                    newdata[j][idx2] = other[j].to_numpy()
                    newdata[j][idx1] = ds[j].to_numpy()
                case _:
                    raise ValueError(
                        f"Invalid keep value: {keep!r}, expected 'first' or 'last'"
                    )

        zn = None
        if self._zn is not None and other._zn is not None:
            zshape = (len(newtime), self._zn.shape[start_dim])
            zn = np.zeros(shape=zshape, dtype=self._zn.dtype)
            match keep:
                case "last":
                    zn[idx1, :] = self._zn
                    zn[idx2, :] = other._zn
                case "first":
                    zn[idx2, :] = other._zn
                    zn[idx1, :] = self._zn

        return Dataset.from_numpy(
            newdata,
            time=newtime,
            items=ds.items,
            geometry=ds.geometry,
            zn=zn,
            title=ds.title,
            custom_blocks=ds.custom_blocks,
        )

    def _check_n_items(self, other: Dataset) -> None:
        if self.n_items != other.n_items:
            raise ValueError(
                f"Number of items must match ({self.n_items} and {other.n_items})"
            )

    def _check_datasets_match(self, other: Dataset) -> None:
        self._check_n_items(other)

        if not np.all(self.time == other.time):
            raise ValueError("All timesteps must match")
        if self.shape != other.shape:
            raise ValueError("shape must match")

    # ============ aggregate =============

    def aggregate(
        self, axis: int | str | None = 0, func: Callable = np.nanmean, **kwargs: Any
    ) -> Dataset:
        """Aggregate along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        func: function, optional
            default np.nanmean
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with aggregated values

        """
        if axis == "items":
            if self.n_items <= 1:
                return self

            name = kwargs.pop("name", func.__name__)
            data = func(self.to_numpy(), axis=0, **kwargs)
            item = self._agg_item_from_items(self.items, name)
            da = DataArray(
                data=data,
                time=self.time,
                item=item,
                geometry=self.geometry,
                zn=self._zn,
            )

            return Dataset(
                [da],
                title=self.title,
                custom_blocks=self.custom_blocks,
            )
        else:
            res = {
                name: da.aggregate(axis=axis, func=func, **kwargs)
                for name, da in self._data_vars.items()
            }
            return Dataset(
                data=res,
                title=self.title,
                custom_blocks=self.custom_blocks,
            )

    @staticmethod
    def _agg_item_from_items(items: Sequence[ItemInfo], name: str) -> ItemInfo:
        it_type = (
            items[0].type
            if all([it.type == items[0].type for it in items])
            else EUMType.Undefined
        )
        it_unit = (
            items[0].unit
            if all([it.unit == items[0].unit for it in items])
            else EUMUnit.undefined
        )
        return ItemInfo(name, it_type, it_unit)

    def quantile(
        self, q: float | Sequence[float], *, axis: int | str = 0, **kwargs: Any
    ) -> Dataset:
        """Compute the q-th quantile of the data along the specified axis.

        Wrapping np.quantile

        Parameters
        ----------
        q: array_like of float
            Quantile or sequence of quantiles to compute,
            which must be between 0 and 1 inclusive.
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with quantile values

        Examples
        --------
        >>> ds.quantile(q=[0.25,0.75])
        >>> ds.quantile(q=0.5)
        >>> ds.quantile(q=[0.01,0.5,0.99], axis="space")

        See Also
        --------
        nanquantile : quantile with NaN values ignored

        """
        return self._quantile(q, axis=axis, func=np.quantile, **kwargs)

    def nanquantile(
        self, q: float | Sequence[float], *, axis: int | str = 0, **kwargs: Any
    ) -> Dataset:
        """Compute the q-th quantile of the data along the specified axis, while ignoring nan values.

        Wrapping np.nanquantile

        Parameters
        ----------
        q: array_like of float
            Quantile or sequence of quantiles to compute,
            which must be between 0 and 1 inclusive.
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Examples
        --------
        >>> ds.nanquantile(q=[0.25,0.75])
        >>> ds.nanquantile(q=0.5)
        >>> ds.nanquantile(q=[0.01,0.5,0.99], axis="space")

        Returns
        -------
        Dataset
            dataset with quantile values

        """
        return self._quantile(q, axis=axis, func=np.nanquantile, **kwargs)

    def _quantile(self, q, *, axis=0, func=np.quantile, **kwargs) -> Dataset:  # type: ignore
        if axis == "items":
            if self.n_items <= 1:
                return self  # or raise ValueError?
            if np.isscalar(q):
                data = func(self.to_numpy(), q=q, axis=0, **kwargs)
                item = self._agg_item_from_items(self.items, f"Quantile {str(q)}")
                da = DataArray(
                    data=data,
                    time=self.time,
                    item=item,
                    geometry=self.geometry,
                    zn=self._zn,
                )
                return Dataset(
                    [da],
                    title=self.title,
                    custom_blocks=self.custom_blocks,
                )
            else:
                res: list[DataArray] = []
                for quantile in q:
                    qd = self._quantile(q=quantile, axis=axis, func=func, **kwargs)[0]
                    assert isinstance(qd, DataArray)
                    res.append(qd)
                return Dataset(
                    data=res,
                    title=self.title,
                    custom_blocks=self.custom_blocks,
                )
        else:
            if np.isscalar(q):
                res = [da._quantile(q=q, axis=axis, func=func) for da in self]
            else:
                res = []

                for name, da in self._data_vars.items():
                    for quantile in q:
                        qd = da._quantile(q=quantile, axis=axis, func=func)
                        assert isinstance(qd, DataArray)
                        newname = f"Quantile {quantile}, {name}"
                        qd.name = newname
                        res.append(qd)

            return Dataset(
                data=res,
                title=self.title,
                custom_blocks=self.custom_blocks,
            )

    def max(self, axis: int | str = 0, **kwargs: Any) -> Dataset:
        """Max value along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with max values

        See Also
        --------
            nanmax : Max values with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.max, **kwargs)

    def min(self, axis: int | str = 0, **kwargs: Any) -> Dataset:
        """Min value along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with min values

        See Also
        --------
            nanmin : Min values with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.min, **kwargs)

    def mean(self, axis: int | str = 0, **kwargs: Any) -> Dataset:
        """Mean value along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with mean values

        See Also
        --------
            nanmean : Mean values with NaN values removed
            average : Weighted average

        """
        return self.aggregate(axis=axis, func=np.mean, **kwargs)

    def std(self, axis: int | str = 0, **kwargs: Any) -> Dataset:
        """Standard deviation along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with standard deviation values

        See Also
        --------
            nanstd : Standard deviation with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.std, **kwargs)

    def ptp(self, axis: int | str = 0, **kwargs: Any) -> Dataset:
        """Range (max - min) a.k.a Peak to Peak along an axis.

        Deprecated since v3.6: ptp() will be removed in v4.0. Use
        .max() - .min() instead.
        Parameters.
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0

        Returns
        -------
        Dataset
            dataset with peak to peak values

        """
        warnings.warn(
            "ptp() is deprecated and will be removed in v4.0. "
            "Use .max() - .min() instead.",
            FutureWarning,
            stacklevel=2,
        )
        return self.aggregate(axis=axis, func=np.ptp, **kwargs)

    def average(self, *, weights, axis=0, **kwargs) -> Dataset:  # type: ignore
        """Compute the weighted average along the specified axis.

        Wraps [](`numpy.average`)

        Parameters
        ----------
        weights: array_like
            weights to average over
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with weighted average values

        See Also
        --------
            nanmean : Mean values with NaN values removed
            aggregate : Weighted average

        Examples
        --------
        >>> dfs = Dfsu("HD2D.dfsu")
        >>> ds = dfs.read(["Current speed"])
        >>> area = dfs.get_element_area()
        >>> ds2 = ds.average(axis="space", weights=area)

        """

        def func(x, axis, keepdims):  # type: ignore
            if keepdims:
                raise NotImplementedError()

            return np.average(x, weights=weights, axis=axis)

        return self.aggregate(axis=axis, func=func, **kwargs)

    def nanmax(self, axis: int | str | None = 0, **kwargs: Any) -> Dataset:
        """Max value along an axis (NaN removed).

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        See Also
        --------
            max : Mean values

        Returns
        -------
        Dataset
            dataset with max values

        """
        return self.aggregate(axis=axis, func=np.nanmax, **kwargs)

    def nanmin(self, axis: int | str | None = 0, **kwargs: Any) -> Dataset:
        """Min value along an axis (NaN removed).

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with min values

        """
        return self.aggregate(axis=axis, func=np.nanmin, **kwargs)

    def nanmean(self, axis: int | str = 0, **kwargs: Any) -> Dataset:
        """Mean value along an axis (NaN removed).

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with mean values

        """
        return self.aggregate(axis=axis, func=np.nanmean, **kwargs)

    def nanstd(self, axis: int | str = 0, **kwargs: Any) -> Dataset:
        """Standard deviation along an axis (NaN removed).

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "items", by default 0
        **kwargs: Any
            additional arguments passed to the function

        Returns
        -------
        Dataset
            dataset with standard deviation values

        See Also
        --------
            std : Standard deviation

        """
        return self.aggregate(axis=axis, func=np.nanstd, **kwargs)

    # ============ arithmetic/Math =============

    def __radd__(self, other: Dataset | float) -> Dataset:
        return self.__add__(other)

    def __add__(self, other: Dataset | float) -> Dataset:
        if isinstance(other, self.__class__):
            return self._binary_op(other, operator="+")
        else:
            return self._scalar_op(other, operator="+")  # type: ignore

    def __rsub__(self, other: Dataset | float) -> Dataset:
        ds = self._scalar_op(-1.0, operator="*")
        return ds._scalar_op(other, operator="+")  # type: ignore

    def __sub__(self, other: Dataset | float) -> Dataset:
        if isinstance(other, self.__class__):
            return self._binary_op(other, operator="-")
        else:
            return self._scalar_op(-other, operator="+")  # type: ignore

    def __rmul__(self, other: Dataset | float) -> Dataset:
        return self.__mul__(other)

    def __mul__(self, other: Dataset | float) -> Dataset:
        if isinstance(other, self.__class__):
            return self._binary_op(other, operator="*")
        else:
            return self._scalar_op(other, operator="*")  # type: ignore

    def __truediv__(self, other: Dataset | float) -> Dataset:
        if isinstance(other, self.__class__):
            return self._binary_op(other, operator="/")
        else:
            return self._scalar_op(other, operator="/")  # type: ignore

    def _binary_op(self, other: Dataset, operator: str) -> Dataset:
        self._check_datasets_match(other)
        match operator:
            case "+":
                data = [x + y for x, y in zip(self, other)]
            case "-":
                data = [x - y for x, y in zip(self, other)]
            case "*":
                data = [x * y for x, y in zip(self, other)]
            case "/":
                data = [x / y for x, y in zip(self, other)]
            case _:
                raise ValueError(f"Unsupported operator: {operator}")
        return Dataset(data, title=self.title, custom_blocks=self.custom_blocks)

    def _scalar_op(self, value: float, operator: str) -> Dataset:
        match operator:
            case "+":
                data = [x + value for x in self]
            case "-":
                data = [x - value for x in self]
            case "*":
                data = [x * value for x in self]
            case "/":
                data = [x / value for x in self]
            case _:
                raise ValueError(f"Unsupported operator: {operator}")
        return Dataset(data, title=self.title, custom_blocks=self.custom_blocks)

    # ===============================================

    def to_pandas(
        self, *, unit_in_name: bool = False, round_time: str | bool = "ms"
    ) -> pd.Series | pd.DataFrame:
        """Convert Dataset to a Pandas DataFrame."""
        if self.n_items != 1:
            return self.to_dataframe(unit_in_name=unit_in_name, round_time=round_time)
        else:
            return self[0].to_pandas()

    def to_dataframe(
        self, *, unit_in_name: bool = False, round_time: str | bool = "ms"
    ) -> pd.DataFrame:
        """Convert Dataset to a Pandas DataFrame.

        Parameters
        ----------
        unit_in_name: bool, optional
            include unit in column name, default False,
        round_time: str, bool, optional
            round time to, by default "ms", use False to avoid rounding

        Returns
        -------
        pd.DataFrame

        """
        if self.ndim > 1:
            raise ValueError(
                "Only data with a single dimension can be converted to a dataframe. Hint: use `squeeze` to remove singleton dimensions or `isel` to create a subset."
            )

        if unit_in_name:
            data = {f"{item.name} ({item.unit.name})": item.to_numpy() for item in self}
        else:
            data = {item.name: item.to_numpy() for item in self}
        df = pd.DataFrame(data, index=self.time)

        if round_time:
            self.time = self.time.round(round_time)  # type: ignore

        return df

    def to_dfs(self, filename: str | Path, **kwargs: Any) -> None:
        """Write dataset to a new dfs file.

        Parameters
        ----------
        filename: str
            full path to the new dfs file
        **kwargs: Any
            additional arguments passed to the writing function, e.g. dtype for dfs0

        Notes
        -----
        Custom blocks (see the *custom_blocks* property) are written for dfs0,
        dfs1, dfs2 and dfs3. A dfsu file has no room for them - its one block,
        "MIKE_FM", is derived from the geometry on every write - so a non-empty
        *custom_blocks* is ignored when writing a dfsu file.

        """
        from ..dfs._dfs0 import write_dfs0
        from ..dfs._dfs1 import write_dfs1
        from ..dfs._dfs2 import write_dfs2
        from ..dfs._dfs3 import write_dfs3
        from ..dfsu import write_dfsu

        filename = normalize_path(filename)

        match self.geometry:
            case (
                Geometry0D()
                | GeometryPoint2D()
                | GeometryPoint3D()
                | GeometryUndefined()
            ):
                if self.ndim == 0 or (self.ndim == 1 and self[0]._has_time_axis):
                    self._validate_extension(filename, ".dfs0")
                    write_dfs0(filename, self, title=self.title, **kwargs)
                else:
                    raise ValueError("Cannot write Dataset with no geometry to file!")

            case Grid2D():
                self._validate_extension(filename, ".dfs2")
                write_dfs2(filename, self, title=self.title, **kwargs)

            case Grid3D():
                self._validate_extension(filename, ".dfs3")
                write_dfs3(filename, self, title=self.title, **kwargs)

            case Grid1D():
                self._validate_extension(filename, ".dfs1")
                write_dfs1(filename, self, title=self.title, **kwargs)

            case _GeometryFM():
                self._validate_extension(filename, ".dfsu")
                write_dfsu(filename, self, title=self.title, **kwargs)

            case _:
                raise NotImplementedError(
                    "Writing this type of dataset is not yet implemented"
                )

    @staticmethod
    def _validate_extension(filename: str | Path, valid_extension: str) -> None:
        path = Path(filename)
        ext = path.suffix.lower()
        if ext != valid_extension:
            raise ValueError(f"File extension must be {valid_extension}")

    def to_xarray(self) -> xarray.Dataset:
        """Export to xarray.Dataset."""
        import xarray

        data = {da.name: da.to_xarray() for da in self}
        attrs = {}
        if self.title:
            attrs["title"] = self.title
        return xarray.Dataset(data, attrs=attrs)

    # ===============================================

    def __repr__(self) -> str:
        if len(self) == 0:
            return "Empty <mikeio.Dataset>"
        da = self[0]
        out = ["<mikeio.Dataset>"]
        if self.title:
            out.append(f"title: {self.title}")
        out.extend([da._dims_txt(), da._time_txt(), da._geometry_txt()])  # type: ignore
        out = [x for x in out if x is not None]

        out.extend(_item_txt(self.items))

        return str.join("\n", out)


def from_pandas(
    df: pd.DataFrame | pd.Series,
    items: Mapping[str, ItemInfo] | Sequence[ItemInfo] | ItemInfo | None = None,
) -> Dataset:
    """Create a Dataset from a pandas DataFrame.

    Parameters
    ----------
    df: pd.DataFrame or pd.Series
        DataFrame with time index
    items: Mapping[str, ItemInfo] | Sequence[ItemInfo] | ItemInfo | None, optional
        Mapping of item names to ItemInfo objects, or a sequence of ItemInfo objects, or a single ItemInfo object.

    Returns
    -------
    Dataset
        time series dataset

    Examples
    --------
    ```{python}
    import pandas as pd
    import mikeio

    df = pd.DataFrame(
        {
            "A": [1, 2, 3],
            "B": [4, 5, 6],
        },
        index=pd.date_range("20210101", periods=3, freq="D"),
    )
    ds = mikeio.from_pandas(df, items={"A": mikeio.ItemInfo(mikeio.EUMType.Water_Level),
                                       "B": mikeio.ItemInfo(mikeio.EUMType.Discharge)})
    ds
    ```

    """
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if not isinstance(df.index, pd.DatetimeIndex):
        # look for datetime column
        for col in df.columns:
            if isinstance(df[col].iloc[0], pd.Timestamp):
                df.index = df[col]
                df = df.drop(columns=col)
                break
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(
                "Dataframe index must be a DatetimeIndex or contain a datetime column."
            )

    ncol = df.values.shape[1]
    data = [df.values[:, i] for i in range(ncol)]

    item_list = _parse_items_for_columns(df.columns, items)

    das = {
        item.name: DataArray(data=d, item=item, time=df.index)
        for d, item in zip(data, item_list)
    }
    ds = Dataset(das)
    return ds


def from_polars(
    df: pl.DataFrame,
    items: Mapping[str, ItemInfo] | Sequence[ItemInfo] | ItemInfo | None = None,
    datetime_col: str | None = None,
) -> Dataset:
    """Create a Dataset from a polars DataFrame.

    Parameters
    ----------
    df: pl.DataFrame
        DataFrame
    items: Mapping[str, ItemInfo] | Sequence[ItemInfo] | ItemInfo | None, optional
        Mapping of item names to ItemInfo objects, or a sequence of ItemInfo objects, or a single ItemInfo object.
    datetime_col: str, optional
        Name of the column containing datetime information, default is to use the first datetime column found.

    Returns
    -------
    Dataset
        time series dataset

    Examples
    --------
    ```{python}
    import polars as pl
    import mikeio
    from datetime import datetime

    df = pl.DataFrame(
        {
            "time": [datetime(2021, 1, 1), datetime(2021, 1, 2)],
            "A": [1.0, 2.0],
            "B": [4.0, 5.0],
        }
    )

    ds = mikeio.from_polars(
        df,
        items={
            "A": mikeio.ItemInfo(mikeio.EUMType.Water_Level),
            "B": mikeio.ItemInfo(mikeio.EUMType.Discharge),
        },
    )
    ds
    ```

    """
    import polars as pl

    if datetime_col is None:
        for col, dtype in zip(df.columns, df.dtypes):
            if isinstance(dtype, pl.Datetime):
                datetime_col = col
                break

    if datetime_col is None:
        raise ValueError("Datetime column not found. Please specify datetime_col.")

    time = pd.DatetimeIndex(df[datetime_col])
    df = df.drop(datetime_col)

    # convert the polars dataframe to list of numpy arrays
    array = df.to_numpy()
    data = [array[:, i] for i in range(array.shape[1])]

    item_list = _parse_items_for_columns(df.columns, items)

    das = {
        item.name: DataArray(data=d, item=item, time=time)
        for d, item in zip(data, item_list)
    }
    ds = Dataset(das)
    return ds


def _parse_items_for_columns(
    column_names: Sequence[str],
    items: Mapping[str, ItemInfo] | Sequence[ItemInfo] | ItemInfo | None = None,
) -> list[ItemInfo]:
    if items is None:
        item_list: list[ItemInfo] = [ItemInfo(name) for name in column_names]
    elif isinstance(items, ItemInfo):
        eum_type = items.type
        eum_unit = items.unit
        eum_data_value_type = items.data_value_type
        item_list = [
            ItemInfo(name, eum_type, eum_unit, eum_data_value_type)
            for name in column_names
        ]

    elif isinstance(items, Mapping):
        item_list = [
            ItemInfo(
                name, items[name].type, items[name].unit, items[name].data_value_type
            )
            for name in column_names
        ]
    elif isinstance(items, Sequence):
        item_list = [
            ItemInfo(col, item.type, item.unit, item.data_value_type)
            for col, item in zip(column_names, items)
        ]
    else:
        raise TypeError("items must be a mapping, sequence or ItemInfo")

    return item_list
