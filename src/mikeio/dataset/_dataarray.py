from __future__ import annotations
import warnings
from copy import deepcopy
from pathlib import Path
from datetime import datetime
from functools import cached_property
from collections.abc import (
    Iterable,
    Sized,
    Sequence,
    Mapping,
    MutableMapping,
)
from typing import (
    Any,
    Union,
    Literal,
    TYPE_CHECKING,
    overload,
    Callable,
)


import numpy as np
import pandas as pd


from ..eum import EUMType, EUMUnit, ItemInfo
from .._time import _get_time_idx_list, _is_time_label, _n_selected_timesteps
from .._track import _extract_track

if TYPE_CHECKING:
    from ._dataset import Dataset
    import xarray
    from numpy.typing import ArrayLike
    from mikeio._interpolation import Interpolant


from ..spatial import (
    Grid1D,
    Grid2D,
    Grid3D,
    Geometry0D,
    GeometryPoint2D,
    GeometryPoint3D,
    GeometryUndefined,
    GeometryFM2D,
    GeometryFM3D,
    GeometryFMAreaSpectrum,
    GeometryFMLineSpectrum,
    GeometryFMPointSpectrum,
    GeometryFMVerticalColumn,
    GeometryFMVerticalProfile,
)

# We need this type to know if we should keep zn
from ..spatial._FM_geometry import Area
from ..spatial._FM_geometry_layered import GeometryFMLayered

from ._z_accessor import NullZAccessor, ZAccessor
from ._data_plot import (
    DataArrayPlotter,
    DataArrayPlotterFM,
    DataArrayPlotterGrid1D,
    DataArrayPlotterGrid2D,
    DataArrayPlotterAreaSpectrum,
    DataArrayPlotterFMVerticalColumn,
    DataArrayPlotterFMVerticalProfile,
    DataArrayPlotterPointSpectrum,
    DataArrayPlotterLineSpectrum,
)

GeometryType = Union[
    Geometry0D,
    GeometryUndefined,
    GeometryPoint2D,
    GeometryPoint3D,
    GeometryFM2D,
    GeometryFM3D,
    GeometryFMAreaSpectrum,
    GeometryFMLineSpectrum,
    GeometryFMPointSpectrum,
    GeometryFMVerticalColumn,
    GeometryFMVerticalProfile,
    Grid1D,
    Grid2D,
    Grid3D,
]

IndexType = Union[int, slice, Sequence[int], np.ndarray, None]


class DataArray:
    """DataArray with data and metadata for a single item in a dfs file.

    Parameters
    ----------
    data:
        a numpy array containing the data
    time:
        a pandas.DatetimeIndex with the time instances of the data
    name:
        Name of the array
    type:
        EUM type
    unit:
        EUM unit
    item:
        an ItemInfo with name, type and unit, as an alternative to name, type and unit
    geometry:
        a geometry object e.g. Grid2D or GeometryFM2D
    zn:
        only relevant for Dfsu3d
    dims:
        (Deprecated) Named dimensions. Will be removed in v4.0. Dimensions are now derived from geometry.
    dt:
        placeholder timestep

    Attributes
    ----------
    item : ItemInfo
        ItemInfo with name, type and unit.
    time : pandas.DatetimeIndex
        Time instances of the data.
    geometry
        Geometry of the data (e.g. Grid2D, GeometryFM2D).
    plot
        Plotting accessor (chosen by geometry type).
    deletevalue : float
        Default delete value used to mark missing values (1.0e-35).

    Examples
    --------
    ```{python}
    import pandas as pd
    import mikeio

    da = mikeio.DataArray([0.0, 1.0],
        time=pd.date_range("2020-01-01", periods=2),
        item=mikeio.ItemInfo("Water level", mikeio.EUMType.Water_Level))
    da
    ```

    """

    deletevalue = 1.0e-35

    def __init__(
        self,
        data: ArrayLike,
        *,
        time: pd.DatetimeIndex | pd.TimedeltaIndex | str | None = None,
        name: str | None = None,
        type: EUMType | None = None,
        unit: EUMUnit | None = None,
        item: ItemInfo | None = None,
        geometry: GeometryType | None = None,
        zn: np.ndarray | None = None,
        dims: Sequence[str] | None = None,
        dt: float = 1.0,
    ) -> None:
        # TODO consider np.asarray, e.g. self._values = np.asarray(data)
        self._values = self._parse_data(data)

        self.time: pd.DatetimeIndex | pd.TimedeltaIndex = self._parse_time(time)
        self._dt = dt

        geometry = GeometryUndefined() if geometry is None else geometry

        if dims is not None:
            warnings.warn(
                "dims parameter is deprecated and will be removed in v4.0. "
                "Dimensions are derived from geometry.",
                FutureWarning,
                stacklevel=2,
            )

        # geometries are very diverse without a common interface
        self.geometry: Any = geometry

        self._check_time_data_length(self.time)

        self.item = self._parse_item(item=item, name=name, type=type, unit=unit)
        self._zn = self._parse_zn(zn, self.geometry, self.n_timesteps)
        self.plot = self._get_plotter_by_geometry()
        self.z: ZAccessor | NullZAccessor = self._get_z_accessor_by_geometry()

    @staticmethod
    def _parse_data(data: ArrayLike) -> Any:  # np.ndarray | float:
        if not hasattr(data, "shape"):
            try:
                data = np.array(data, dtype=float)
            except ValueError:
                raise ValueError("Data must be convertible to a numpy array")
        return data

    def _check_time_data_length(self, time: Sized) -> None:
        if self._has_time_axis and len(time) != self._values.shape[0]:
            raise ValueError(
                f"Number of timesteps ({len(time)}) does not fit with data shape {self.values.shape}"
            )

    @staticmethod
    def _parse_item(
        item: ItemInfo | str | EUMType | None,
        name: str | None = None,
        type: EUMType | None = None,
        unit: EUMUnit | None = None,
    ) -> ItemInfo:
        if isinstance(item, ItemInfo):
            if name is not None:
                raise ValueError("Can not pass both item and name")
            return item

        if item is None:
            if name is not None:
                return ItemInfo(name, itemtype=type, unit=unit)
            else:
                return ItemInfo("NoName")

        if isinstance(item, (str, EUMType, EUMUnit)):
            return ItemInfo(item)

        raise ValueError("item must be str, EUMType or EUMUnit")

    @staticmethod
    def _parse_zn(
        zn: np.ndarray | None, geometry: GeometryType, n_timesteps: int
    ) -> np.ndarray | None:
        if zn is not None:
            if isinstance(geometry, GeometryFMLayered):
                # TODO: np.squeeze(zn) if n_timesteps=1 ?
                if (n_timesteps > 1) and (zn.shape[0] != n_timesteps):
                    raise ValueError(
                        f"zn has wrong shape ({zn.shape}). First dimension should be of size n_timesteps ({n_timesteps})"
                    )
                if zn.shape[-1] != geometry.n_nodes:
                    raise ValueError(
                        f"zn has wrong shape ({zn.shape}). Last dimension should be of size n_nodes ({geometry.n_nodes})"
                    )
            else:
                raise ValueError("zn can only be provided for layered dfsu data")
        return zn

    def _is_compatible(self, other: DataArray) -> None:
        """Check that other DataArray has equivalent dimensions, time and geometry."""
        problems = []
        if self.shape != other.shape:
            problems.append("shape of data must be the same")
        if self.time[0] != other.time[0]:
            problems.append("start_time must be the same")
        if not isinstance(other.geometry, self.geometry.__class__):
            problems.append("The type of geometry must be the same")
        elif type(self.geometry).__eq__ is not object.__eq__:
            if self.geometry != other.geometry:
                problems.append("The geometries must be the same")
        if self._zn is not None:
            if (
                other._zn is None
                or self._zn.shape != other._zn.shape
                or self._zn.ravel()[0] != other._zn.ravel()[0]
                or self._zn.ravel()[-1] != other._zn.ravel()[-1]
            ):
                problems.append("zn must be the same")
        if self.dims != other.dims:
            problems.append("dims must be the same")

        if problems:
            raise ValueError(", ".join(problems))

    def _get_plotter_by_geometry(self) -> Any:
        # TODO: this is explicit, but with consistent naming, we could create this mapping automatically
        PLOTTER_MAP: Any = {
            GeometryFMVerticalProfile: DataArrayPlotterFMVerticalProfile,
            GeometryFMVerticalColumn: DataArrayPlotterFMVerticalColumn,
            GeometryFMPointSpectrum: DataArrayPlotterPointSpectrum,
            GeometryFMLineSpectrum: DataArrayPlotterLineSpectrum,
            GeometryFMAreaSpectrum: DataArrayPlotterAreaSpectrum,
            GeometryFM2D: DataArrayPlotterFM,
            GeometryFM3D: DataArrayPlotterFM,
            Grid1D: DataArrayPlotterGrid1D,
            Grid2D: DataArrayPlotterGrid2D,
        }

        plotter = PLOTTER_MAP.get(type(self.geometry), DataArrayPlotter)
        return plotter(self)

    def _get_z_accessor_by_geometry(self) -> ZAccessor | NullZAccessor:
        # Mirrors _get_plotter_by_geometry: dispatch on geometry type.
        # GeometryFMLayered covers GeometryFM3D,
        # GeometryFMVerticalProfile, and GeometryFMVerticalColumn — the
        # geometries where _zn is populated. The _zn check guards the rare
        # path where a layered DataArray is constructed without zn (e.g. some
        # isel paths) so .z.nodes raises a clean AttributeError, not assert.
        if isinstance(self.geometry, GeometryFMLayered) and self._zn is not None:
            return ZAccessor(self)
        return NullZAccessor(self)

    # ============= Basic properties/methods ===========

    @property
    def name(self) -> str:
        """Name of this DataArray (=da.item.name)."""
        assert isinstance(self.item.name, str)
        return self.item.name

    @name.setter
    def name(self, value: str) -> None:
        self.item.name = value

    @property
    def type(self) -> EUMType:
        """EUMType."""
        return self.item.type

    @property
    def unit(self) -> EUMUnit:
        """EUMUnit."""
        return self.item._unit

    @unit.setter
    def unit(self, value: EUMUnit) -> None:
        self.item.unit = value

    @property
    def start_time(self) -> datetime:
        """First time instance (as datetime)."""
        return self.time[0].to_pydatetime()

    @property
    def end_time(self) -> datetime:
        """Last time instance (as datetime)."""
        # TODO: use pd.Timestamp instead
        return self.time[-1].to_pydatetime()

    @cached_property
    def is_equidistant(self) -> bool:
        """Is DataArray equidistant in time?"""
        if len(self.time) < 3:
            return True
        return len(self.time.to_series().diff().dropna().unique()) == 1

    @property
    def timestep(self) -> float:
        """Time step in seconds if equidistant (and at
        least two time instances); otherwise original time step is returned.
        """
        dt = self._dt
        if len(self.time) > 1 and self.is_equidistant:
            first: pd.Timestamp = self.time[0]
            second: pd.Timestamp = self.time[1]
            dt = (second - first).total_seconds()
        return dt

    @property
    def n_timesteps(self) -> int:
        """Number of time steps."""
        return len(self.time)

    @property
    def shape(self) -> Any:
        """Tuple of array dimensions."""
        return self.values.shape

    @property
    def ndim(self) -> int:
        """Number of array dimensions."""
        assert isinstance(self.values.ndim, int)
        return self.values.ndim

    @property
    def dtype(self) -> Any:
        """Data-type of the array elements."""
        return self.values.dtype

    @property
    def values(self) -> np.ndarray:
        """Values as a np.ndarray (equivalent to to_numpy())."""
        return self._values

    @values.setter
    def values(self, value: np.ndarray | float) -> None:
        if np.isscalar(self._values):
            if not np.isscalar(value):
                raise ValueError("Shape of new data is wrong (should be scalar)")
        elif value.shape != self._values.shape:  # type: ignore
            raise ValueError("Shape of new data is wrong")

        self._values = value  # type: ignore

    def to_numpy(self) -> np.ndarray:
        """Values as a np.ndarray (equivalent to values)."""
        return self._values

    @cached_property
    def _has_time_axis(self) -> bool:
        """Check if data has time as first axis based on shape and n_timesteps."""
        if self.ndim == 0:
            return False
        n_timesteps = self.n_timesteps
        if n_timesteps > 1:
            return True
        # For single timestep, check if data has extra dimension beyond spatial
        if isinstance(self.geometry, GeometryUndefined):
            # For undefined geometry, follow original convention: time if shape[0] == 1
            return self.shape[0] == 1
        n_spatial = len(self.geometry.dims)
        return self.ndim > n_spatial

    @cached_property
    def dims(self) -> tuple[str, ...]:
        """Dimension names derived from geometry."""
        dims: list[str] = ["time"] if self._has_time_axis else []
        ndim_no_time = self.ndim - len(dims)

        if isinstance(self.geometry, GeometryUndefined):
            # Fallback for deprecated GeometryUndefined - guess dims from shape
            DIMS_GUESS = {0: (), 1: ("x",), 2: ("y", "x"), 3: ("z", "y", "x")}
            spatial_dims = DIMS_GUESS.get(ndim_no_time, ())
        else:
            spatial_dims = self.geometry.dims

        dims.extend(spatial_dims)
        return tuple(dims)

    def fillna(self, value: float = 0.0) -> DataArray:
        """Fill NA/NaN value.

        Parameters
        ----------
        value: float, optional
            Value used to fill missing values. Default is 0.0.

        Examples
        --------
        ```{python}
        import numpy as np
        import mikeio

        da = mikeio.DataArray([np.nan, 1.0])
        da
        ```

        ```{python}
        da.fillna(0.0)
        ```

        """
        da = self.copy()
        x = da.values
        x[np.isnan(x)] = value
        return da

    def astype(self, dtype: Any) -> DataArray:
        """Return a new DataArray with values cast to dtype.

        Parameters
        ----------
        dtype: data-type
            Numpy dtype to cast the data to.

        Returns
        -------
        DataArray

        """
        da = self.copy()
        da.values = da.values.astype(dtype)
        return da

    def dropna(self) -> DataArray:
        """Remove time steps where the entire field is NaN.

        A time step is dropped only when *all* values are NaN; scattered
        NaNs (e.g. land or dry cells) are kept.
        """
        if not self._has_time_axis:
            raise ValueError("Not available if no time axis!")

        x = self.to_numpy()

        # this seems overly complicated...
        axes = tuple(range(1, x.ndim))
        idx = list(np.where(~np.isnan(x).all(axis=axes))[0])
        return self.isel(time=idx)  # type: ignore

    def _flipud(self) -> DataArray:
        """Flip values on the first non-time axis, without warning."""
        first_non_t_axis = 1 if self._has_time_axis else 0
        self.values = np.flip(self.values, axis=first_non_t_axis)
        return self

    def flipud(self) -> DataArray:
        """Flip upside down (on first non-time axis).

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

    def describe(self, percentiles=None, include=None, exclude=None) -> pd.DataFrame:  # type: ignore
        """Generate descriptive statistics by wrapping [](`pandas.DataFrame.describe`).

        Parameters
        ----------
        percentiles : list-like of numbers, optional
            The percentiles to include in the output. All should fall between 0 and 1.
        include : 'all', list-like of dtypes or None (default), optional
            A white list of data types to include in the result.
        exclude : list-like of dtypes or None (default), optional
            A black list of data types to omit from the result.


        Returns
        -------
        pd.DataFrame

        """
        data = {}
        data[self.name] = self.to_numpy().ravel()
        df = pd.DataFrame(data).describe(
            percentiles=percentiles, include=include, exclude=exclude
        )

        return df

    def copy(self) -> DataArray:
        """Make copy of DataArray."""
        return deepcopy(self)

    def squeeze(self) -> DataArray:
        """Remove axes of length 1.

        Deprecated since v3.1: squeeze() will be removed in v4.0,
        use isel() to select specific indices instead.

        Returns
        -------
        DataArray

        """
        warnings.warn(
            "squeeze() is deprecated and will be removed in v4.0. "
            "Use isel() to select specific indices.",
            FutureWarning,
            stacklevel=2,
        )
        data = np.squeeze(self.values)

        # TODO: should geometry stay the same?
        return DataArray(
            data=data,
            time=self.time,
            item=self.item,
            geometry=self.geometry,
            zn=self._zn,
            dt=self._dt,
        )

    # ============= Select/interp ===========
    def __getitem__(self, key: Any) -> DataArray:
        da = self
        dims = self.dims
        key = self._getitem_parse_key(key)
        for j, k in enumerate(key):
            if isinstance(k, Iterable) or k != slice(None):
                if dims[j] == "time":
                    if _is_time_label(k):
                        warnings.warn(
                            "Selecting time steps by value with [] is deprecated "
                            "and will be removed in v4.0. Use .sel(time=...) instead.",
                            FutureWarning,
                            stacklevel=2,
                        )
                    k = _get_time_idx_list(self.time, k)
                    if _n_selected_timesteps(self.time, k) == 0:
                        raise IndexError("No timesteps found!")
                da = da.isel(k, axis=dims[j])
        return da

    def _getitem_parse_key(self, key: Any) -> Any:
        if isinstance(key, str):
            raise TypeError(
                "Indexing with strings is not supported. Use .sel(time=...) or .isel(time=...) instead."
            )
        if isinstance(key, slice):
            if isinstance(key.start, str) or isinstance(key.stop, str):
                raise TypeError(
                    "Indexing with strings is not supported. Use .sel(time=...) or .isel(time=...) instead."
                )
        if isinstance(key, Iterable):
            if any(isinstance(k, str) for k in key):
                raise TypeError(
                    "Indexing with strings is not supported. Use .sel(time=...) or .isel(time=...) instead."
                )

        key = key if isinstance(key, tuple) else (key,)
        if len(key) > len(self.dims):
            raise IndexError(
                f"Key has more dimensions ({len(key)}) than DataArray ({len(self.dims)})!"
            )
        return key

    def __setitem__(self, key: Any, value: np.ndarray) -> None:
        if self._is_boolean_mask(key):
            mask = key if isinstance(key, np.ndarray) else key.values
            return self._set_by_boolean_mask(self._values, mask, value)
        self._values[key] = value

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
        axis: Any = 0,
    ) -> DataArray:
        """Return a new DataArray whose data is given by
        integer indexing along the specified dimension(s).

        Note that the data will be a _view_ of the original data
        if possible (single index or slice), otherwise a copy (fancy indexing)
        following NumPy convention.

        The spatial parameters available depend on the dims
        (i.e. geometry) of the DataArray:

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
        layer: int, optional
            layer index, only used in dfsu 3d
        direction: int, optional
            direction index, only used in sprectra
        frequency: int, optional
            frequencey index, only used in spectra
        node: int, optional
            node index, only used in spectra
        element : int, optional
            Bounding box of coordinates (left lower and right upper)
            to be selected, by default None

        Returns
        -------
        DataArray
            new DataArray with selected data

        See Also
        --------
        dims : Get axis names
        sel : Select data using labels

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/europe_wind_long_lat.dfs2")[0]
        da
        ```

        ```{python}
        da.isel(time=-1)
        ```

        ```{python}
        da.isel(x=slice(10,20), y=slice(40,60))
        ```

        ```{python}
        da = mikeio.read("../data/oresund_sigma_z.dfsu").Temperature
        da.isel(element=range(200))
        ```

        """
        if isinstance(self.geometry, Grid2D) and (x is not None and y is not None):
            return self.isel(x=x).isel(y=y)
        kwargs = {
            k: v
            for k, v in dict(
                time=time,
                x=x,
                y=y,
                z=z,
                element=element,
                node=node,
                layer=layer,
                frequency=frequency,
                direction=direction,
            ).items()
            if v is not None
        }
        for dim in kwargs:
            if dim in self.dims:
                axis = dim
                if idx is not None:
                    raise NotImplementedError(
                        "Selecting on multiple dimensions in the same call, not yet implemented"
                    )
                idx = kwargs[dim]
            else:
                raise ValueError(f"{dim} is not present in {self.dims}")

        parsed_axis = self._parse_axis(axis)

        # isel operates on a single axis; unwrap single-element tuples
        if isinstance(parsed_axis, tuple):
            if len(parsed_axis) != 1:
                raise ValueError(
                    f"isel requires a single axis, got {len(parsed_axis)} axes"
                )
            parsed_axis = parsed_axis[0]

        idx_slice = None
        if isinstance(idx, slice):
            idx_slice = idx
            assert isinstance(parsed_axis, int)
            idx = list(range(*idx.indices(self.shape[parsed_axis])))
        if idx is None or (not np.isscalar(idx) and len(idx) == 0):  # type: ignore
            raise ValueError(
                "Empty index is not allowed"
            )  # TODO other option would be to have a NullDataArray

        idx = np.atleast_1d(idx)
        single_index = len(idx) == 1
        idx = idx[0] if single_index else idx

        if parsed_axis == 0 and self.dims[0] == "time":
            time = self.time[idx]
            geometry = self.geometry
            zn = None if self._zn is None else self._zn[idx]
        else:
            time = self.time
            geometry = GeometryUndefined()
            zn = None
            if hasattr(self.geometry, "isel"):
                assert isinstance(parsed_axis, int)
                spatial_axis = (
                    parsed_axis - 1 if self.dims[0] == "time" else parsed_axis
                )
                geometry = self.geometry.isel(idx, axis=spatial_axis)

            if isinstance(geometry, GeometryFMLayered):
                node_ids, _ = self.geometry._get_nodes_and_table_for_elements(
                    idx, node_layers="all"
                )
                assert isinstance(self._zn, np.ndarray)
                if self._zn.ndim == 2:
                    zn = self._zn[:, node_ids]
                else:
                    zn = self._zn[node_ids]

        if single_index:
            idx = int(idx)
        elif idx_slice is not None:
            idx = idx_slice

        match parsed_axis:
            case 0:
                dat = self.values[idx]
            case 1:
                dat = self.values[:, idx]
            case 2:
                dat = self.values[:, :, idx]
            case 3:
                dat = self.values[:, :, :, idx]
            case _:
                raise ValueError(f"Subsetting with {parsed_axis=} is not supported")

        return DataArray(
            data=dat,
            time=time,
            item=deepcopy(self.item),
            geometry=geometry,
            zn=zn,
            dt=self._dt,
        )

    def sel(
        self,
        *,
        time: str | pd.DatetimeIndex | DataArray | None = None,
        x: float | slice | None = None,
        y: float | slice | None = None,
        z: float | slice | None = None,
        coords: np.ndarray | None = None,
        area: Area | None = None,
        layers: int | str | Sequence[int | str] | None = None,
    ) -> DataArray:
        """Return a new DataArray whose data is given by
        selecting index labels along the specified dimension(s).

        In contrast to DataArray.isel, indexers for this method
        should use labels instead of integers.

        The spatial parameters available depend on the geometry of the DataArray:

        * Grid1D: x
        * Grid2D: x, y, coords, area
        * Grid3D: [not yet implemented! use isel instead]
        * GeometryFM: (x,y), coords, area
        * GeometryFMLayered: (x,y,z), coords, area, layers

        Parameters
        ----------
        time : str, pd.DatetimeIndex, DataArray, optional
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
        DataArray
            new DataArray with selected data

        See Also
        --------
        isel : Select data using integer indexing
        interp : Interp data in time and space

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/random.dfs1")[0]
        da
        ```
        ```{python}
        da.sel(time=slice(None, "2012-1-1 00:02"))
        ```

        ```{python}
        da.sel(x=100)
        ```
        ```{python}
        da = mikeio.read("../data/oresund_sigma_z.dfsu").Temperature
        da
        ```

        ```{python}
        da.sel(time="1997-09-15")
        ```

        ```{python}
        da.sel(x=340000, y=6160000, z=-3)
        ```
        ```{python}
        da.sel(layers="bottom")
        ```

        """
        # time is not part of kwargs
        kwargs = {
            k: v
            for k, v in dict(
                x=x, y=y, z=z, area=area, coords=coords, layers=layers
            ).items()
            if v is not None
        }
        if any([isinstance(v, slice) for v in kwargs.values()]):
            return self._sel_with_slice(kwargs)  # type: ignore

        da = self

        # select in space
        if len(kwargs) > 0:
            idx = self.geometry.find_index(**kwargs)

            # TODO this seems fragile
            if isinstance(idx, tuple):
                # TODO: support for dfs3
                assert len(idx) == 2
                ii, jj = idx
                if jj is not None:
                    da = da.isel(y=jj)
                if ii is not None:
                    da = da.isel(x=ii)
            else:
                da = da.isel(idx, axis="space")

        # select in time
        if time is not None:
            if hasattr(time, "time"):
                if isinstance(time.time, pd.DatetimeIndex):
                    time = time.time

            time = _get_time_idx_list(self.time, time)
            if _n_selected_timesteps(self.time, time) == 0:
                raise IndexError("No timesteps found!")
            da = da.isel(time=time)

        return da

    def _sel_with_slice(self, kwargs: Mapping[str, slice]) -> DataArray:
        for k, v in kwargs.items():
            if isinstance(v, slice):
                idx_start = (
                    self.geometry.find_index(**{k: v.start})
                    if v.start is not None
                    else None
                )
                idx_stop = (
                    self.geometry.find_index(**{k: v.stop})
                    if v.stop is not None
                    else None
                )
                ref = idx_start if idx_start is not None else idx_stop
                if isinstance(ref, tuple):
                    pos = {"x": 0, "y": 1}[k]
                    start = idx_start[pos][0] if idx_start is not None else None
                    stop = idx_stop[pos][0] if idx_stop is not None else None
                else:
                    start = idx_start[0] if idx_start is not None else None
                    stop = idx_stop[0] if idx_stop is not None else None

                idx = slice(start, stop)

                self = self.isel(**{k: idx})

        return self

    def interp(
        # TODO find out optimal syntax to allow interpolation to single point, new time, grid, mesh...
        self,
        # *, # TODO: make this a keyword-only argument in the future
        time: pd.DatetimeIndex | DataArray | Dataset | int | float | None = None,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        **kwargs: Any,
    ) -> DataArray:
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
        time : float, pd.DatetimeIndex or DataArray, optional
            timestep in seconds or discrete time instances given by
            pd.DatetimeIndex (typically from another DataArray
            da2.time), by default None (=don't interp in time)
        x : float, optional
            x-coordinate of point to be interpolated to, by default None
        y : float, optional
            y-coordinate of point to be interpolated to, by default None
        z : float, optional
            z-coordinate of point to be interpolated to, by default None
        n_nearest : int, optional
            When using IDW interpolation, how many nearest points should
            be used.
        interpolant : tuple, optional
            Precomputed interpolant, by default None
        **kwargs: Any
            Additional keyword arguments to be passed to the interpolation

        Returns
        -------
        DataArray
            new DataArray with interped data

        See Also
        --------
        sel : Select data using label indexing
        interp_like : Interp to another time/space of another DataArray
        interp_time : Interp in the time direction only

        Examples
        --------
        ```{python}
        import mikeio

        da = mikeio.read("../data/HD2D.dfsu")["Current speed"]
        da.interp(x=340000, y=6160000)
        ```

        """
        if z is not None:
            raise NotImplementedError()

        geometry: GeometryPoint2D | GeometryUndefined = GeometryUndefined()
        interpolant = kwargs.get("interpolant")

        # interp in space
        if (x is not None) or (y is not None):
            g = self.geometry
            match g:
                case Grid2D():
                    if x is None or y is None:
                        raise ValueError("both x and y must be specified")

                    xr_da = self.to_xarray()
                    dai = xr_da.interp(x=x, y=y).values.astype(self.dtype, copy=False)
                    geometry = GeometryPoint2D(x=x, y=y, projection=g.projection)

                case Grid1D():
                    if interpolant is None:
                        if x is None:
                            raise ValueError("x must be specified for a Grid1D")
                        interpolant = g.get_spatial_interpolant(x)
                    dai = interpolant.interp1d(self.to_numpy()).flatten()
                    geometry = GeometryUndefined()

                case GeometryFM2D():
                    if x is None or y is None:
                        raise ValueError("both x and y must be specified")

                    if interpolant is None:
                        interpolant = g.get_2d_interpolant(
                            xy=[(x, y)],  # type: ignore
                            **kwargs,  # type: ignore
                        )
                    dai = interpolant.interp2d(self.to_numpy()).flatten()
                    geometry = GeometryPoint2D(x=x, y=y, projection=g.projection)

                case _:
                    raise NotImplementedError(
                        f"Interpolation in {g} is not yet implemented"
                    )

            da = DataArray(
                data=dai,
                time=self.time,
                geometry=geometry,
                item=deepcopy(self.item),
                dt=self._dt,
            )
        else:
            da = self.copy()

        # interp in time
        if time is not None:
            da = da.interp_time(time)

        return da

    def __dataarray_read_item_time_func(
        self, item: int, step: int
    ) -> tuple[np.ndarray, float]:
        "Used by _extract_track."
        # Ignore item argument
        data = self.isel(time=step).to_numpy()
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
            x,y coordinates must be in same coordinate system
        method: str, optional
            Spatial interpolation method ('nearest' or 'inverse_distance')
            default='nearest'
        dtype: Any, optional
            Data type of the output data, default=np.float32

        Returns
        -------
        Dataset
            A dataset with data dimension t
            The first two items will be x- and y- coordinates of track

        """
        assert self.timestep is not None

        return _extract_track(
            deletevalue=self.deletevalue,
            start_time=self.start_time,
            end_time=self.end_time,
            timestep=self.timestep,
            geometry=self.geometry,
            n_elements=self.shape[1],  # TODO is there a better way to find out this?
            track=track,
            items=deepcopy([self.item]),
            time_steps=list(range(self.n_timesteps)),
            item_numbers=[0],
            method=method,
            dtype=dtype,
            data_read_func=self.__dataarray_read_item_time_func,
        )

    def interp_time(
        self,
        dt: pd.DatetimeIndex | DataArray | Dataset | int | float,
        *,
        method: str = "linear",
        extrapolate: bool = True,
        fill_value: float = np.nan,
    ) -> DataArray:
        """Temporal interpolation.

        Wrapper of [](`scipy.interpolate.interp1d`)

        Parameters
        ----------
        dt: float or pd.DatetimeIndex or Dataset/DataArray
            output timestep in seconds or new time axis
        method: str or int, optional
            Specifies the kind of interpolation as a string ('linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic', 'previous', 'next', where 'zero', 'slinear', 'quadratic' and 'cubic' refer to a spline interpolation of zeroth, first, second or third order; 'previous' and 'next' simply return the previous or next value of the point) or as an integer specifying the order of the spline interpolator to use. Default is 'linear'.
        extrapolate: bool, optional
            Default True. If False, a ValueError is raised any time interpolation is attempted on a value outside of the range of x (where extrapolation is necessary). If True, out of bounds values are assigned fill_value
        fill_value: float or array-like, optional
            Default NaN. this value will be used to fill in for points outside of the time range.

        Returns
        -------
        DataArray

        """
        from scipy.interpolate import interp1d  # type: ignore

        t_out_index = self._parse_interp_time(self.time, dt)
        t_in = self.time.values.astype(float)
        t_out = t_out_index.values.astype(float)

        data = interp1d(
            t_in,
            self.to_numpy(),
            axis=0,
            kind=method,
            bounds_error=not extrapolate,
            fill_value=fill_value,
        )(t_out).astype(self.dtype, copy=False)

        zn = (
            None
            if self._zn is None
            else interp1d(
                t_in,
                self._zn,
                axis=0,
                kind=method,
                bounds_error=not extrapolate,
                fill_value=fill_value,
            )(t_out).astype(self._zn.dtype, copy=False)
        )

        return DataArray(
            data=data,
            time=t_out_index,
            item=deepcopy(self.item),
            geometry=self.geometry,
            zn=zn,
            dt=self._dt,
        )

    def interp_na(self, axis: str = "time", **kwargs: Any) -> DataArray:
        """Fill in NaNs by interpolating according to different methods.

        Wrapper of [](`xarray.DataArray.interpolate_na`)

        Examples
        --------

        ```{python}
        import numpy as np
        import pandas as pd
        time = pd.date_range("2000", periods=3, freq="D")
        da = mikeio.DataArray(data=np.array([0.0, np.nan, 2.0]), time=time)
        da
        ```

        ```{python}
        da.interp_na()
        ```

        """
        xr_da = self.to_xarray().interpolate_na(dim=axis, **kwargs)
        self.values = xr_da.values
        return self

    def interp_like(
        self,
        other: DataArray | Dataset | Grid2D | GeometryFM2D | pd.DatetimeIndex,
        interpolant: Interpolant | None = None,
        **kwargs: Any,
    ) -> DataArray:
        """Interpolate in space (and in time) to other geometry (and time axis).

        Parameters
        ----------
        other : DataArray, Dataset, Grid2D, GeometryFM2D or pd.DatetimeIndex
            The geometry (and time axis) to interpolate to.
        interpolant : Interpolant, optional
            Precomputed interpolant, by default None
        **kwargs: Any
            Additional keyword arguments to be passed to the interpolation

        Returns
        -------
        DataArray
            New DataArray with interpolated data

        Notes
        -----
        Currently only supports interpolation from dfsu-2d to
              dfs2 or other dfsu-2d DataArrays

        """
        from ._dataset import Dataset

        if not isinstance(self.geometry, GeometryFM2D):
            raise NotImplementedError("Currently only supports 2d flexible mesh data!")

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

        if interpolant is None:
            interpolant = self.geometry.get_2d_interpolant(xy, **kwargs)

        ari = interpolant.interp2d(data=self.to_numpy())
        if isinstance(geom, Grid2D):
            shape = (
                (self.n_timesteps, geom.ny, geom.nx)
                if self.dims[0] == "time"
                else (geom.ny, geom.nx)
            )
            ari = ari.reshape(shape)

        dai = DataArray(
            data=ari,
            time=self.time,
            geometry=geom,
            item=deepcopy(self.item),
            dt=self._dt,
        )

        if time is not None:
            dai = dai.interp_time(time)

        return dai

    @staticmethod
    def concat(
        dataarrays: Sequence[DataArray], keep: Literal["last", "first"] = "last"
    ) -> DataArray:
        """Concatenate DataArrays along the time axis.

        Parameters
        ---------
        dataarrays: list[DataArray]
            DataArrays to concatenate
        keep: 'first' or 'last', optional
            default: last

        Returns
        -------
        DataArray
            The concatenated DataArray

        Examples
        --------
        ```{python}
        da1 = mikeio.read("../data/HD2D.dfsu", time=[0,1])[0]
        da2 = mikeio.read("../data/HD2D.dfsu", time=[2,3])[0]
        da1.time
        ```

        ```{python}
        da3 = mikeio.DataArray.concat([da1,da2])
        da3
        ```

        """
        from ._dataset import Dataset

        datasets = [Dataset([da]) for da in dataarrays]

        ds = Dataset.concat(datasets, keep=keep)
        da = ds[0]
        assert isinstance(da, DataArray)
        return da

    # ============= Aggregation methods ===========

    def max(self, axis: int | str = 0, **kwargs: Any) -> DataArray:
        """Max value along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "z", by default 0.
            axis="z" gives the vertical maximum: over the layers of each
            column of a 3D dfsu (2D result, layers without a value are
            skipped) or along the z axis of a dfs3.
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with max values

        See Also
        --------
            nanmax : Max values with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.max, **kwargs)

    def min(self, axis: int | str = 0, **kwargs: Any) -> DataArray:
        """Min value along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "z", by default 0.
            axis="z" gives the vertical minimum: over the layers of each
            column of a 3D dfsu (2D result, layers without a value are
            skipped) or along the z axis of a dfs3.
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with min values

        See Also
        --------
            nanmin : Min values with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.min, **kwargs)

    def mean(self, axis: int | str | None = 0, **kwargs: Any) -> DataArray:
        """Mean value along an axis.

        The mean is unweighted, except ``mean(axis="z")`` on a 3D dfsu,
        which weights each layer by its thickness.

        Note: on unstructured meshes with variable element sizes,
        ``mean(axis="space")`` treats all elements equally regardless
        of area. For an area-weighted spatial mean, use ``average()``
        with ``weights=geometry.get_element_area()``.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "z", by default 0.
            axis="z" gives the depth average: for a 3D dfsu the mean over
            the layers of each column weighted by layer thickness (2D result,
            layers without a value are skipped); for a dfs3, where all layers
            have the same thickness, the mean along the z axis.
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with mean values

        See Also
        --------
            nanmean : Mean values with NaN values removed
            average : Weighted average along an axis

        """
        return self.aggregate(axis=axis, func=np.mean, **kwargs)

    def _aggregate_layers(self, func: Callable[..., Any], **kwargs: Any) -> DataArray:
        """Aggregate over the layers of a 3D dfsu, giving one value per column.

        This is axis="z" where z is not an array axis: the layers of a dfsu
        are folded into the element axis, so the columns are reduced one by one.
        """
        name = kwargs.pop("name", None)
        if kwargs:
            raise TypeError(
                f"Unexpected keyword arguments for axis='z': {sorted(kwargs)}"
            )
        if func in (np.mean, np.nanmean):
            da = self._mean_z()
        elif func in (np.max, np.nanmax):
            da = self._extremum_z(np.fmax)
        elif func in (np.min, np.nanmin):
            da = self._extremum_z(np.fmin)
        else:
            self._layered_3d_geometry()
            raise ValueError(
                "axis='z' on a 3D dfsu supports mean, max and min, "
                f"not {getattr(func, '__name__', func)}"
            )
        if name is not None:
            da.item.name = name
        return da

    def _layered_3d_geometry(self) -> GeometryFM3D:
        if not isinstance(self.geometry, GeometryFM3D):
            raise ValueError(
                "axis='z' requires a layered 3D geometry (GeometryFM3D) or a Grid3D, "
                f"not {type(self.geometry).__name__}"
            )
        return self.geometry

    def _mean_z(self) -> DataArray:
        """Thickness-weighted vertical mean, collapsing to 2D geometry."""
        geom3d = self._layered_3d_geometry()
        geom2d = geom3d.to_2d_geometry()
        col_starts = geom3d.bottom_elements

        data = self.to_numpy()

        zn = self._zn
        if zn is None:
            dz = geom3d._layering.dz
        else:
            # zn is (n_nodes,) when a single timestep is held
            dz = self._compute_dynamic_dz(np.atleast_2d(zn), geom3d, data.dtype)
            if zn.ndim == 1:
                dz = dz[0]

        # elements of a column are contiguous, so reduceat sums each column;
        # a layer without a value or without a thickness carries no weight
        valid = ~np.isnan(data) & np.isfinite(dz)
        weights = np.where(valid, dz, 0.0)
        weighted_sum = np.add.reduceat(
            np.where(valid, data, 0.0) * weights, col_starts, axis=-1
        )
        total_dz = np.add.reduceat(weights, col_starts, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            result = np.where(total_dz > 0, weighted_sum / total_dz, np.nan).astype(
                data.dtype, copy=False
            )

        item = deepcopy(self.item)

        return DataArray(
            data=result,
            time=self.time,
            item=item,
            geometry=geom2d,
            zn=None,
            dt=self._dt,
        )

    @staticmethod
    def _compute_dynamic_dz(zn: np.ndarray, geom3d: Any, dtype: np.dtype) -> np.ndarray:
        """Compute time-varying layer thickness for all elements.

        Processes in timestep chunks to limit memory usage.
        """
        element_table = geom3d.element_table
        n_elems = geom3d.n_elements
        n_time = zn.shape[0]

        # Group elements by node count (handles mixed prisms/hexahedra)
        elem_sizes = np.array([len(element_table[i]) for i in range(n_elems)])
        unique_sizes = np.unique(elem_sizes)

        groups = []
        for sz in unique_sizes:
            halfn = sz // 2
            idxs = np.where(elem_sizes == sz)[0]
            elem_arr = np.array([element_table[i] for i in idxs], dtype=int)
            groups.append((halfn, idxs, elem_arr[:, :halfn], elem_arr[:, halfn:]))

        dz_all = np.empty((n_time, n_elems), dtype=dtype)
        chunk_size = min(100, n_time)

        for t0 in range(0, n_time, chunk_size):
            t1 = min(t0 + chunk_size, n_time)
            zn_chunk = zn[t0:t1]
            for halfn, idxs, bot_nodes, top_nodes in groups:
                dz_chunk = zn_chunk[:, top_nodes[:, 0]] - zn_chunk[:, bot_nodes[:, 0]]
                for k in range(1, halfn):
                    dz_chunk += (
                        zn_chunk[:, top_nodes[:, k]] - zn_chunk[:, bot_nodes[:, k]]
                    )
                dz_all[t0:t1, idxs] = dz_chunk * (1.0 / halfn)

        return dz_all

    def _extremum_z(self, func: np.ufunc) -> DataArray:
        """Vertical min or max, collapsing to 2D geometry.

        Parameters
        ----------
        func : np.ufunc
            np.fmin (NaN-ignoring min) or np.fmax (NaN-ignoring max)

        """
        geom3d = self._layered_3d_geometry()
        geom2d = geom3d.to_2d_geometry()

        data = self.to_numpy()
        has_time = self._has_time_axis
        col_starts = geom3d.bottom_elements

        if has_time:
            result = func.reduceat(data, col_starts, axis=1)
        else:
            result = func.reduceat(data, col_starts)

        item = deepcopy(self.item)

        return DataArray(
            data=result,
            time=self.time,
            item=item,
            geometry=geom2d,
            zn=None,
            dt=self._dt,
        )

    def std(self, axis: int | str = 0, **kwargs: Any) -> DataArray:
        """Standard deviation values along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with standard deviation values

        See Also
        --------
            nanstd : Standard deviation values with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.std, **kwargs)

    def ptp(self, axis: int | str = 0, **kwargs: Any) -> DataArray:
        """Range (max - min) a.k.a Peak to Peak along an axis.

        Deprecated since v3.6: ptp() will be removed in v4.0. Use
        .max() - .min() instead.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with peak to peak values

        """
        warnings.warn(
            "ptp() is deprecated and will be removed in v4.0. "
            "Use .max() - .min() instead.",
            FutureWarning,
            stacklevel=2,
        )
        return self.aggregate(axis=axis, func=np.ptp, **kwargs)

    def average(
        self, weights: np.ndarray, axis: int | str = 0, **kwargs: Any
    ) -> DataArray:
        """Compute the weighted average along the specified axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time" or "space", by default
        weights: np.ndarray
            weights to apply to the values
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            DataArray with weighted average values

        See Also
        --------
            aggregate : Weighted average

        Examples
        --------
        ```{python}
        import mikeio
        da= mikeio.read("../data/HD2D.dfsu")["Current speed"]
        area = da.geometry.get_element_area()
        da.average(axis="space", weights=area)
        ```

        """

        def func(x, axis, keepdims):  # type: ignore
            if keepdims:
                raise NotImplementedError()

            return np.average(x, weights=weights, axis=axis)

        return self.aggregate(axis=axis, func=func, **kwargs)

    def nanmax(self, axis: int | str = 0, **kwargs: Any) -> DataArray:
        """Max value along an axis (NaN removed).

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with max values

        See Also
        --------
            nanmax : Max values with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.nanmax, **kwargs)

    def nanmin(self, axis: int | str = 0, **kwargs: Any) -> DataArray:
        """Min value along an axis (NaN removed).

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with min values

        See Also
        --------
            nanmin : Min values with NaN values removed

        """
        return self.aggregate(axis=axis, func=np.nanmin, **kwargs)

    def nanmean(self, axis: int | str | None = 0, **kwargs: Any) -> DataArray:
        """Unweighted mean value along an axis (NaN removed).

        Note: on unstructured meshes with variable element sizes,
        ``nanmean(axis="space")`` treats all elements equally regardless
        of area. For an area-weighted spatial mean, use
        ``average()`` with ``weights=geometry.get_element_area()``.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with mean values

        See Also
        --------
            mean : Mean values
            average : Weighted average along an axis

        """
        return self.aggregate(axis=axis, func=np.nanmean, **kwargs)

    def nanstd(self, axis: int | str = 0, **kwargs: Any) -> DataArray:
        """Standard deviation value along an axis (NaN removed).

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            array with standard deviation values

        See Also
        --------
            std : Standard deviation

        """
        return self.aggregate(axis=axis, func=np.nanstd, **kwargs)

    def aggregate(
        self,
        axis: int | str | None = 0,
        func: Callable[..., Any] = np.nanmean,
        **kwargs: Any,
    ) -> DataArray:
        """Aggregate along an axis.

        Parameters
        ----------
        axis: (int, str, None), optional
            axis number or "time", "space" or "z", by default 0
        func: function, optional
            default np.nanmean
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            dataarray with aggregated values

        See Also
        --------
            max : Max values
            nanmax : Max values with NaN values removed

        """
        if axis == "z" and "z" not in self.dims:
            return self._aggregate_layers(func, **kwargs)

        parsed_axis = self._parse_axis(axis)
        time = self._time_by_agg_axis(self.time, parsed_axis)

        if isinstance(parsed_axis, int):
            axes = (parsed_axis,)
        else:
            axes = parsed_axis  # type: ignore

        item = deepcopy(self.item)
        if "name" in kwargs:
            item.name = kwargs.pop("name")

        with (
            warnings.catch_warnings()
        ):  # there might be all-Nan slices, it is ok, so we ignore them!
            warnings.simplefilter("ignore", category=RuntimeWarning)
            data = func(self.to_numpy(), axis=parsed_axis, keepdims=False, **kwargs)

        if parsed_axis == 0 and "time" in self.dims and len(axes) == 1:
            # Time-only aggregation - preserve geometry
            geometry = self.geometry
            zn = None if self._zn is None else self._zn[0]
        else:
            # Spatial aggregation (possibly including time) - reduce geometry
            reduced_axes = tuple(self.dims[i] for i in axes)
            # Filter out "time" - geometry.reduce() only handles spatial axes
            spatial_reduced_axes = tuple(ax for ax in reduced_axes if ax != "time")

            if len(spatial_reduced_axes) == 0:
                # Only time was reduced, keep geometry
                geometry = self.geometry
            else:
                geometry = self.geometry.reduce(spatial_reduced_axes)
            zn = None

        return DataArray(
            data=data,
            time=time,
            item=item,
            geometry=geometry,
            zn=zn,
            dt=self._dt,
        )

    @overload
    def quantile(self, q: float, **kwargs: Any) -> DataArray: ...

    @overload
    def quantile(self, q: Sequence[float], **kwargs: Any) -> Dataset: ...

    def quantile(
        self, q: float | Sequence[float], *, axis: int | str = 0, **kwargs: Any
    ) -> DataArray | Dataset:
        """Compute the q-th quantile of the data along the specified axis.

        Wrapping np.quantile

        Parameters
        ----------
        q: array_like of float
            Quantile or sequence of quantiles to compute,
            which must be between 0 and 1 inclusive.
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            data with quantile values

        Examples
        --------
        >>> da.quantile(q=[0.25,0.75])
        >>> da.quantile(q=0.5)
        >>> da.quantile(q=[0.01,0.5,0.99], axis="space")

        See Also
        --------
        nanquantile : quantile with NaN values ignored

        """
        return self._quantile(q, axis=axis, func=np.quantile, **kwargs)

    @overload
    def nanquantile(self, q: float, **kwargs: Any) -> DataArray: ...

    @overload
    def nanquantile(self, q: Sequence[float], **kwargs: Any) -> Dataset: ...

    def nanquantile(
        self, q: float | Sequence[float], *, axis: int | str = 0, **kwargs: Any
    ) -> DataArray | Dataset:
        """Compute the q-th quantile of the data along the specified axis, while ignoring nan values.

        Wrapping np.nanquantile

        Parameters
        ----------
        q: array_like of float
            Quantile or sequence of quantiles to compute,
            which must be between 0 and 1 inclusive.
        axis: (int, str, None), optional
            axis number or "time" or "space", by default 0
        **kwargs: Any
            Additional keyword arguments

        Returns
        -------
        DataArray
            data with quantile values

        Examples
        --------
        >>> da.nanquantile(q=[0.25,0.75])
        >>> da.nanquantile(q=0.5)
        >>> da.nanquantile(q=[0.01,0.5,0.99], axis="space")

        See Also
        --------
        quantile : Quantile with NaN values

        """
        return self._quantile(q, axis=axis, func=np.nanquantile, **kwargs)

    def _quantile(self, q, *, axis: int | str = 0, func=np.quantile, **kwargs: Any):  # type: ignore
        from ._dataset import Dataset

        parsed_axis = self._parse_axis(axis)
        if isinstance(parsed_axis, tuple):
            if len(parsed_axis) != 1:
                raise ValueError(
                    f"quantile requires a single axis, got {len(parsed_axis)} axes"
                )
            parsed_axis = parsed_axis[0]
        time = self._time_by_agg_axis(self.time, parsed_axis)

        if np.isscalar(q):
            qdat = func(self.values, q=q, axis=parsed_axis, **kwargs)
            if parsed_axis == 0 and "time" in self.dims:
                geometry = self.geometry
                zn = self._zn
            else:
                # Spatial aggregation - reduce geometry
                reduced_axis = self.dims[parsed_axis]
                geometry = self.geometry.reduce(reduced_axis)
                zn = None

            item = deepcopy(self.item)
            return DataArray(
                data=qdat,
                time=time,
                item=item,
                geometry=geometry,
                zn=zn,
                dt=self._dt,
            )
        else:
            res = []
            for quantile in q:
                qd = self._quantile(q=quantile, axis=axis, func=func)
                newname = f"Quantile {quantile}, {self.name}"
                qd.name = newname
                res.append(qd)

            return Dataset(data=res)

    # ============= MATH operations ===========

    # NumPy does not defer to the reflected operations for an ndarray on the left
    # (it broadcasts it over the DataArray as an object array), so the operand
    # here is a DataArray or a scalar.
    def __radd__(self, other: DataArray | float) -> DataArray:
        return self.__add__(other)

    def __add__(self, other: DataArray | np.ndarray | float) -> DataArray:
        return self._apply_math_operation(other, np.add)

    def __rsub__(self, other: DataArray | float) -> DataArray:
        return other + self.__neg__()

    def __sub__(self, other: DataArray | np.ndarray | float) -> DataArray:
        return self._apply_math_operation(other, np.subtract)

    def __rmul__(self, other: DataArray | float) -> DataArray:
        return self.__mul__(other)

    def __mul__(self, other: DataArray | np.ndarray | float) -> DataArray:
        return self._apply_math_operation(other, np.multiply)

    def __pow__(self, other: float) -> DataArray:
        return self._apply_math_operation(other, np.power)

    def __truediv__(self, other: DataArray | np.ndarray | float) -> DataArray:
        return self._apply_math_operation(other, np.divide)

    def __floordiv__(self, other: DataArray | np.ndarray | float) -> DataArray:
        return self._apply_math_operation(other, np.floor_divide)

    def __mod__(self, other: float) -> DataArray:
        return self._apply_math_operation(other, np.mod)

    def __neg__(self) -> DataArray:
        return self._apply_unary_math_operation(np.negative)

    def __pos__(self) -> DataArray:
        return self._apply_unary_math_operation(np.positive)

    def __abs__(self) -> DataArray:
        return self._apply_unary_math_operation(np.abs)

    def _apply_unary_math_operation(self, func: Callable) -> DataArray:
        try:
            data = func(self.values)

        except TypeError:
            raise TypeError("Math operation could not be applied to DataArray")

        new_da = self.copy()
        new_da.values = data
        return new_da

    def _apply_math_operation(
        self,
        other: DataArray | np.ndarray | float,
        func: Callable,
    ) -> DataArray:
        """Apply a binary math operation with a scalar, an array or another DataArray."""
        try:
            other_values = other.values if hasattr(other, "values") else other
            data = func(self.values, other_values)
        except TypeError:
            raise TypeError("Math operation could not be applied to DataArray")

        new_da = self.copy()  # TODO: alternatively: create new dataset (will validate)
        new_da.values = data

        return new_da

    # ============= Logical indexing ===========

    def __lt__(self, other) -> DataArray:  # type: ignore
        bmask = self.values < self._other_to_values(other)
        return self._boolmask_to_new_DataArray(bmask)

    def __gt__(self, other) -> DataArray:  # type: ignore
        bmask = self.values > self._other_to_values(other)
        return self._boolmask_to_new_DataArray(bmask)

    def __le__(self, other) -> DataArray:  # type: ignore
        bmask = self.values <= self._other_to_values(other)
        return self._boolmask_to_new_DataArray(bmask)

    def __ge__(self, other) -> DataArray:  # type: ignore
        bmask = self.values >= self._other_to_values(other)
        return self._boolmask_to_new_DataArray(bmask)

    def __eq__(self, other) -> DataArray:  # type: ignore
        bmask = self.values == self._other_to_values(other)
        return self._boolmask_to_new_DataArray(bmask)

    def __ne__(self, other) -> DataArray:  # type: ignore
        bmask = self.values != self._other_to_values(other)
        return self._boolmask_to_new_DataArray(bmask)

    @staticmethod
    def _other_to_values(
        other: DataArray | np.ndarray,
    ) -> np.ndarray:
        return other.values if isinstance(other, DataArray) else other

    def _boolmask_to_new_DataArray(self, bmask) -> DataArray:  # type: ignore
        return DataArray(
            data=bmask,
            time=self.time,
            item=ItemInfo("Boolean"),
            geometry=self.geometry,
            zn=self._zn,
            dt=self._dt,
        )

    # ============= output methods: to_xxx() ===========
    def to_dataset(self) -> Dataset:
        """Create a Dataset with this DataArray as its only item.

        Returns
        -------
        Dataset

        """
        return self._to_dataset()

    def _to_dataset(self) -> Dataset:
        """Create a single-item dataset."""
        from ._dataset import Dataset

        return Dataset(
            {self.name: self}
        )  # Single-item Dataset (All info is contained in the DataArray, no need for additional info)

    def to_dfs(self, filename: str | Path, **kwargs: Any) -> None:
        """Write data to a new dfs file.

        Parameters
        ----------
        filename: str
            full path to the new dfs file
        **kwargs: Any
            additional arguments passed to the writing function, e.g. dtype for dfs0

        """
        self._to_dataset().to_dfs(filename, **kwargs)

    def to_dataframe(
        self, *, unit_in_name: bool = False, round_time: str | bool = "ms"
    ) -> pd.DataFrame:
        """Convert to DataFrame.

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
        return self._to_dataset().to_dataframe(
            unit_in_name=unit_in_name, round_time=round_time
        )

    def to_pandas(self) -> pd.Series:
        """Convert to Pandas Series.

        Returns
        -------
        pd.Series

        """
        return pd.Series(data=self.to_numpy(), index=self.time, name=self.name)

    def to_xarray(self) -> xarray.DataArray:
        """Export to xarray.DataArray."""
        import xarray as xr

        coords: MutableMapping[str, Any] = {}
        if self._has_time_axis:
            coords["time"] = xr.DataArray(self.time, dims="time")

        g = self.geometry

        match g:
            case Grid1D():
                coords["x"] = xr.DataArray(data=g.x, dims="x")
            case Grid2D():
                coords["y"] = xr.DataArray(data=g.y, dims="y")
                coords["x"] = xr.DataArray(data=g.x, dims="x")
            case Grid3D():
                coords["z"] = xr.DataArray(data=g.z, dims="z")
                coords["y"] = xr.DataArray(data=g.y, dims="y")
                coords["x"] = xr.DataArray(data=g.x, dims="x")
            case GeometryFM2D():
                coords["element"] = xr.DataArray(data=g.element_ids, dims="element")
                ec = g.element_coordinates
                coords["x"] = xr.DataArray(data=ec[:, 0], dims="element")
                coords["y"] = xr.DataArray(data=ec[:, 1], dims="element")
                coords["z"] = xr.DataArray(data=ec[:, 2], dims="element")
            case GeometryPoint2D():
                coords["x"] = g.x
                coords["y"] = g.y
            case GeometryPoint3D():
                coords["x"] = g.x
                coords["y"] = g.y
                coords["z"] = g.z
            case _:
                pass

        xr_da = xr.DataArray(
            data=self.values,
            name=self.name,
            dims=self.dims,
            coords=coords,
            attrs={
                "name": self.name,
                "units": self.unit.name,
                "eumType": self.type,
                "eumUnit": self.unit,
            },
        )
        return xr_da

    # ===============================================

    def __repr__(self) -> str:
        out = ["<mikeio.DataArray>"]
        if self.name is not None:
            out.append(f"name: {self.name}")

        rest = [
            self._dims_txt(),
            self._time_txt(),
            self._geometry_txt(),
            self._values_txt(),
        ]
        out = out + [x for x in rest if x is not None]

        return "\n".join(out)

    def _dims_txt(self) -> str:
        dims = [f"{self.dims[i]}:{self.shape[i]}" for i in range(self.ndim)]
        dimsstr = ", ".join(dims)
        return f"dims: ({dimsstr})"

    def _time_txt(self) -> str:
        noneq_txt = "" if self.is_equidistant else " non-equidistant"
        timetxt = (
            f"time: {str(self.time[0])} (time-invariant)"
            if self.n_timesteps == 1
            else f"time: {str(self.time[0])} - {str(self.time[-1])} ({self.n_timesteps}{noneq_txt} records)"
        )
        return timetxt

    def _geometry_txt(self) -> str:
        return f"geometry: {self.geometry}"

    def _values_txt(self) -> str:
        if self.ndim == 0 or (self.ndim == 1 and len(self.values) == 1):
            return f"values: {self.values}"
        elif self.ndim == 1 and len(self.values) < 5:
            valtxt = ", ".join([f"{v:0.4g}" for v in self.values])
            return f"values: [{valtxt}]"
        elif self.ndim == 1:
            return f"values: [{self.values[0]:0.4g}, {self.values[1]:0.4g}, ..., {self.values[-1]:0.4g}]"
        else:
            return ""  # raise NotImplementedError()

    @staticmethod
    def _parse_interp_time(
        old_time: pd.DatetimeIndex,
        new_time: pd.DatetimeIndex | DataArray | Dataset | int | float,
    ) -> pd.DatetimeIndex:
        if isinstance(new_time, pd.DatetimeIndex):
            t_out_index = new_time
        elif hasattr(new_time, "time"):
            t_out_index = pd.DatetimeIndex(new_time.time)
        else:
            # offset = pd.tseries.offsets.DateOffset(seconds=new_time) # This seems identical, but doesn't work with slicing
            offset = pd.Timedelta(seconds=new_time)
            t_out_index = pd.date_range(
                start=old_time[0], end=old_time[-1], freq=offset
            )

        return t_out_index

    @staticmethod
    def _time_by_agg_axis(
        time: pd.DatetimeIndex, axis: int | Sequence[int]
    ) -> pd.DatetimeIndex:
        """New DatetimeIndex after aggregating over time axis."""
        if axis == 0 or (isinstance(axis, Sequence) and 0 in axis):
            time = pd.DatetimeIndex([time[0]])

        return time

    @staticmethod
    def _is_boolean_mask(x: Any) -> bool:
        if hasattr(x, "dtype"):  # isinstance(x, (np.ndarray, DataArray)):
            return x.dtype == np.dtype("bool")
        return False

    @staticmethod
    def _get_by_boolean_mask(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if data.shape != mask.shape:
            return data[np.broadcast_to(mask, data.shape)]
        return data[mask]

    @staticmethod
    def _set_by_boolean_mask(
        data: np.ndarray, mask: np.ndarray, value: np.ndarray
    ) -> None:
        if data.shape != mask.shape:
            data[np.broadcast_to(mask, data.shape)] = value
        else:
            data[mask] = value

    @staticmethod
    def _parse_time(time: Any) -> pd.DatetimeIndex | pd.TimedeltaIndex:
        if isinstance(time, pd.TimedeltaIndex):
            return time

        if time is None:
            time = [pd.Timestamp(2018, 1, 1)]  # TODO is this the correct epoch?
        if isinstance(time, str) or (not isinstance(time, Iterable)):
            time = [time]

        if not isinstance(time, pd.DatetimeIndex):
            index = pd.DatetimeIndex(time)
        else:
            index = time

        if not index.is_monotonic_increasing:
            raise ValueError(
                "Time must be monotonic increasing (only equal or increasing) instances."
            )
        return index

    def _parse_axis(
        self,
        axis: int | tuple[int, ...] | str | None,
    ) -> int | tuple[int, ...]:
        # TODO change to return tuple always
        dims = self.dims
        data_shape = self.shape
        has_time = self._has_time_axis

        # Handle "space" keyword - delegate to geometry
        if axis == "spatial":
            warnings.warn(
                "axis='spatial' is deprecated, use axis='space' instead.",
                FutureWarning,
                stacklevel=3,
            )
            axis = "space"

        if axis == "space":
            space_axis = self.geometry.get_space_axis()
            if len(space_axis) == 0:
                raise ValueError(f"space axis cannot be selected from dims {dims}")
            if has_time:
                return tuple(ax + 1 for ax in space_axis)
            else:
                return space_axis

        # Handle None (default to all axes)
        if axis is None:
            return 0 if (len(data_shape) == 1) else tuple(range(0, len(data_shape)))

        # Handle string dimension names
        if isinstance(axis, str):
            dim_name = "time" if axis == "t" else axis
            if dim_name in dims:
                return dims.index(dim_name)
            else:
                raise ValueError(
                    f"axis argument '{axis}' not supported! Must be None, int, list of int or 'time' or 'space'"
                )

        # Return numeric axis as-is
        return axis
