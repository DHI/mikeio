from __future__ import annotations
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, Sequence, TypeVar
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from tqdm import tqdm, trange

from mikecore.DfsFile import (
    DfsDynamicItemInfo,
    DfsFile,
)
from mikecore.DfsFileFactory import DfsFileFactory
from mikecore.Projections import Cartography

from ..dataset import Dataset
from ._custom_blocks import read_custom_blocks
from ._time_axis import _TimeAxis
from ..eum import ItemInfo, ItemInfoList
from ..exceptions import ItemsError
from .._options import _item_txt, _show_progress
from .._path import normalize_path


class _Closable(Protocol):
    def Close(self) -> None: ...


_H = TypeVar("_H", bound=_Closable)


@contextmanager
def _opened(handle: _H) -> Iterator[_H]:
    """Yield a mikecore file handle and close it on every exit path.

    mikecore's DfsFile and DfsuFile are not context managers themselves. Every
    native handle MIKE IO opens or creates - read, edit, append or a newly
    built file - is held through this, so none outlives the call that opened
    it, whether the call returns, raises or is interrupted.
    """
    try:
        yield handle
    finally:
        handle.Close()


@dataclass
class DfsHeader:
    n_items: int
    n_timesteps: int
    start_time: datetime
    dt: float
    coordinates: tuple[str, float, float, float]
    items: list[ItemInfo]


def _read_item_time_steps(
    *,
    open_file: Callable[[], Any],
    filename: str,
    item_numbers: list[int],
    time_steps: Sequence[int],
    time_axis: _TimeAxis,
    deletevalue: float,
    store: Callable[[int, int, np.ndarray, float], None],
    error_bad_data: bool = True,
    fill_bad_data_value: float = np.nan,
) -> None:
    """Read every selected item at every selected timestep, in file order.

    Calls store(i, item, data, time) for each read, with i indexing
    time_steps and item indexing item_numbers. A corrupt timestep raises, or
    with error_bad_data=False is filled with fill_bad_data_value; a failed
    read leaves the handle unusable, so its block is closed and the remaining
    reads continue from a freshly opened handle.
    """
    reads = [
        (i, item) for i in range(len(time_steps)) for item in range(len(item_numbers))
    ]
    last_item = len(item_numbers) - 1
    next_read = 0
    with tqdm(total=len(time_steps), disable=not _show_progress()) as progress:
        while next_read < len(reads):
            with _opened(open_file()) as dfs:
                for i, item in reads[next_read:]:
                    next_read += 1
                    it = time_steps[i]
                    item_number = item_numbers[item] + 1
                    itemdata = dfs.ReadItemTimeStep(item_number, it)
                    if itemdata is not None:
                        d = itemdata.Data
                        d[d == deletevalue] = np.nan
                        t = itemdata.Time
                    else:
                        t = _corrupt_time(
                            filename, item_number, it, time_axis, error_bad_data
                        )
                        n = dfs.ItemInfo[item_number - 1].ElementCount
                        d = np.full(n, fill_bad_data_value)
                    store(i, item, d, t)
                    if item == last_item:
                        progress.update()
                    if itemdata is None:
                        break  # reopen before reading on


def _corrupt_time(
    filename: str,
    item_number: int,
    it: int,
    time_axis: _TimeAxis,
    error_bad_data: bool,
) -> float:
    """Raise for a corrupt timestep, or warn and return the time it should have."""
    message = f"Error reading item {item_number}, timestep {it} in {filename}"
    if error_bad_data:
        raise ValueError(message)

    # A failed read returns no time, so it can only be derived on an equidistant axis
    if not time_axis.is_equidistant:
        raise ValueError(
            f"{message}; a corrupt timestep has no known time on a non-equidistant axis"
        )
    warnings.warn(message)
    return time_axis.relative_time(it)


def _fuzzy_item_search(
    *, item_names: Sequence[str], search: str, start_idx: int = 0
) -> list[int]:
    import fnmatch

    names = list(item_names)
    item_numbers = [
        i - start_idx for i, name in enumerate(names) if fnmatch.fnmatch(name, search)
    ]
    if len(item_numbers) == 0:
        raise KeyError(f"No items like: {search} found. Valid names are {names}")
    return item_numbers


def _valid_item_numbers(
    item_names: Sequence[str],
    items: str | int | np.integer | Sequence[int | str] | None = None,
    ignore_first: bool = False,
) -> list[int]:
    """Validate an item selection against the names of a file's items, in order."""
    start_idx = 1 if ignore_first else 0
    n_items_file = len(item_names) - start_idx
    if items is None:
        return list(range(n_items_file))

    # Handling scalar and sequences is a bit tricky

    item_numbers: list[int] = []

    # check if items is a scalar (int or str)
    if isinstance(items, (int, np.integer, str)):
        if isinstance(items, str) and "*" in items:
            return _fuzzy_item_search(
                item_names=item_names, search=items, start_idx=start_idx
            )
        elif isinstance(items, str):
            item_number = _item_numbers_by_name(item_names, [items], ignore_first)[0]
            return [item_number]
        else:
            if (items < 0) or (items >= n_items_file):
                raise ItemsError(n_items_file)
            return [int(items)]

    if not isinstance(items, Sequence):
        raise ItemsError(n_items_file)  # type: ignore[unreachable]
    for item in items:
        if isinstance(item, str):
            item_number = _item_numbers_by_name(item_names, [item], ignore_first)[0]
        elif isinstance(item, (int, np.integer)):
            if (item < 0) or (item >= n_items_file):
                raise ItemsError(n_items_file)
            item_number = int(item)
        else:
            raise ItemsError(n_items_file)
        item_numbers.append(item_number)

    if len(set(item_numbers)) != len(item_numbers):
        raise ValueError("'items' must be unique")

    return item_numbers


def _item_numbers_by_name(
    file_item_names: Sequence[str],
    item_names: list[str],
    ignore_first: bool = False,
) -> list[int]:
    """Utility function to find item numbers.

    Parameters
    ----------
    file_item_names : Sequence[str]
        names of the items in the dfs file, in order
    item_names : list[str]
        Names of items to be found
    ignore_first : bool, optional
        Ignore first item, by default False


    Returns
    -------
    list[int]
        item numbers (0-based)

    Raises
    ------
    KeyError
        In case item is not found in the dfs file

    """
    first_idx = 1 if ignore_first else 0
    names = list(file_item_names[first_idx:])

    item_lookup = {name: i for i, name in enumerate(names)}
    try:
        item_numbers = [item_lookup[x] for x in item_names]
    except KeyError:
        raise KeyError(f"Selected item name not found. Valid names are {names}")

    return item_numbers


def _get_item_info(
    dfsItemInfo: list[DfsDynamicItemInfo],
    item_numbers: list[int] | None = None,
    ignore_first: bool = False,
) -> ItemInfoList:
    """Read DFS ItemInfo for specific item numbers.

    Parameters
    ----------
    dfsItemInfo : list[DfsDynamicItemInfo]
        Item info from dfs file
    item_numbers : list[int], optional
        Item numbers to read, by default all items are read
    ignore_first : bool, optional
        Ignore first item, by default False, used for Dfsu3D

    Returns
    -------
    ItemInfoList

    """
    first_idx = 1 if ignore_first else 0
    if item_numbers is None:
        item_numbers = list(range(len(dfsItemInfo) - first_idx))

    item_numbers = [i + first_idx for i in item_numbers]
    items = [
        ItemInfo.from_mikecore_dynamic_item_info(dfsItemInfo[i]) for i in item_numbers
    ]
    return ItemInfoList(items)


def _select_items(
    items: Sequence[ItemInfo],
    item_numbers: list[int],
    ignore_first: bool = False,
) -> ItemInfoList:
    """Copy the selected items out of a file object's stored item list.

    item_numbers are as returned by `_valid_item_numbers` with the same
    ignore_first. Copies, so a Dataset renaming an item leaves the file
    object's items as read from the header.
    """
    first_idx = 1 if ignore_first else 0
    return ItemInfoList([deepcopy(items[i + first_idx]) for i in item_numbers])


def write_dfs_data(*, dfs: DfsFile, ds: Dataset, n_spatial_dims: int) -> None:
    deletevalue = dfs.FileInfo.DeleteValueFloat  # ds.deletevalue
    has_no_time = "time" not in ds.dims
    t_rel = _TimeAxis.from_mikecore(dfs.FileInfo.TimeAxis).to_relative(ds.time)

    for i in trange(ds.n_timesteps, disable=not _show_progress()):
        for item in range(ds.n_items):
            if has_no_time:
                d = ds[item].values
            else:
                d = ds[item].values[i]
            d = d.copy()  # to avoid modifying the input
            d[np.isnan(d)] = deletevalue

            d = d.reshape(ds.shape[-n_spatial_dims:])  # spatial axes
            darray = d.flatten()

            dfs.WriteItemTimeStepNext(t_rel[i], darray.astype(np.float32))


class _Dfs123:
    _ndim: int

    def __init__(self, filename: str | Path) -> None:
        filename = normalize_path(filename)
        path = Path(filename)
        if not path.exists():
            raise FileNotFoundError(path)
        self._filename = filename if filename else None
        self._geometry: Any = None  # Handled by subclass
        with _opened(DfsFileFactory.DfsGenericOpen(self._filename)) as dfs:
            self._time_axis = _TimeAxis.from_mikecore(dfs.FileInfo.TimeAxis)
            self._items = [
                ItemInfo.from_mikecore_dynamic_item_info(info) for info in dfs.ItemInfo
            ]
            projstr = dfs.FileInfo.Projection.WKTString
            self._projstr: str = "NON-UTM" if not projstr else projstr
            self._longitude: float = dfs.FileInfo.Projection.Longitude
            self._latitude: float = dfs.FileInfo.Projection.Latitude
            self._orientation: float = dfs.FileInfo.Projection.Orientation
            self._deletevalue: float = dfs.FileInfo.DeleteValueFloat
            # Must happen inside this block: mikecore's block values are views over
            # memory owned by the dfs library and freed on Close(). Captured here for
            # dfs1/dfs2/dfs3 alike (see Dataset.custom_blocks).
            self._custom_blocks: dict[str, NDArray[Any]] = read_custom_blocks(
                dfs.FileInfo
            )

    def __repr__(self) -> str:
        name = self.__class__.__name__
        out = [f"<mikeio.{name}>"]

        out.append(f"geometry: {self.geometry}")
        out.extend(_item_txt(self.items))

        if self.n_timesteps == 1:
            out.append("time: time-invariant file (1 step)")
        else:
            out.append(f"time: {self.n_timesteps} steps")
            out.append(f"start time: {self.start_time}")

        return str.join("\n", out)

    @property
    def geometry(self) -> Any:
        return self._geometry

    @property
    def deletevalue(self) -> float:
        "File delete value."
        return self._deletevalue

    @property
    def n_items(self) -> int:
        "Number of items."
        return len(self.items)

    @property
    def items(self) -> list[ItemInfo]:
        "List of items."
        return self._items

    @property
    def time(self) -> pd.DatetimeIndex:
        """File time axis (only available for equidistant files; otherwise read the data)."""
        return self._time_axis.index()

    @property
    def start_time(self) -> datetime:
        """File start time."""
        return self._time_axis.start_time

    @property
    def end_time(self) -> pd.Timestamp:
        """File end time."""
        return self.read(items=[0], time=-1).time[-1].to_pydatetime()  # type: ignore

    @property
    def n_timesteps(self) -> int:
        """Number of time steps."""
        return self._time_axis.n_timesteps

    @property
    def timestep(self) -> Any:
        """Time step size in seconds."""
        # this will fail if the TimeAxisType is not calendar and equidistant, but that is ok
        if self._time_axis.header_step is None:
            raise AttributeError(
                f"A {self._time_axis.axis_type.name} time axis has no time step"
            )
        return self._time_axis.header_step

    @property
    def projection_string(self) -> str:
        return self._projstr

    @property
    def longitude(self) -> float:
        """Origin longitude."""
        return self._longitude

    @property
    def latitude(self) -> float:
        """Origin latitude."""
        return self._latitude

    @property
    def origin(self) -> Any:
        """Origin (in own CRS)."""
        return self.geometry.origin

    @property
    def orientation(self) -> Any:
        """Orientation (in own CRS)."""
        return self.geometry.orientation

    @property
    def is_geo(self) -> bool:
        """Are coordinates geographical (LONG/LAT)?"""
        return self._projstr == "LONG/LAT"

    def _validate_no_orientation_in_geo(self) -> None:
        if self.is_geo and abs(self._orientation) > 1e-6:
            raise ValueError("Orientation is not supported for LONG/LAT coordinates")

    def _origin_and_orientation_in_CRS(self) -> tuple[Any, float]:
        """Project origin and orientation to projected CRS (if not LONG/LAT)."""
        if self.is_geo:
            origin = self._longitude, self._latitude
            orientation = 0.0
        else:
            lon, lat = self._longitude, self._latitude
            cart = Cartography.CreateGeoOrigin(
                projectionString=self._projstr,
                lonOrigin=lon,
                latOrigin=lat,
                orientation=self._orientation,
            )
            # convert origin and orientation to projected CRS
            origin = tuple(np.round(cart.Geo2Proj(lon, lat), 6))  # type: ignore
            orientation = cart.OrientationProj
        return origin, orientation
